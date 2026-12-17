# `StaticArray` resolves the overlap with StaticArrays' `map` methods.
# Mixed scalar and array arguments use Base's iterator fallback and the scalar rules.
const MAP_ARRAY_TYPES = (:AbstractArray, :StaticArray)

#####################
# SkipOptimized map #
#####################

# `@skip` functions and the functions that are skipped by default
const SkippedUnary = Union{SkipOptimize, (typeof(getfield(Base, f)) for f in SKIPPED_UNARY_SCALAR_FUNCS)...}
const SkippedBinary = Union{SkipOptimize, (typeof(getfield(Base, f)) for f in SKIPPED_BINARY_SCALAR_FUNCS)...}

@inline Base.map(f::SkippedUnary, t::TrackedArray) = map(SkipOptimize(f).f, value(t))

@inline Base.map(f::SkippedBinary, x::TrackedArray, y::TrackedArray) = map(SkipOptimize(f).f, value(x), value(y))
for A in MAP_ARRAY_TYPES
    @eval begin
        @inline Base.map(f::SkippedBinary, x::$A, y::TrackedArray) = map(SkipOptimize(f).f, value(x), value(y))
        @inline Base.map(f::SkippedBinary, x::TrackedArray, y::$A) = map(SkipOptimize(f).f, value(x), value(y))
    end
end

########################
# ForwardOptimized map #
########################

# `@forward` functions and the functions with a rule in DiffRules
const ForwardUnary, ForwardBinary = let unary = Type[ForwardOptimize], binary = Type[ForwardOptimize]
    for (M, f, arity) in DiffRules.diffrules(; filter_modules = nothing)
        if !(isdefined(@__MODULE__, M) && isdefined(getfield(@__MODULE__, M), f))
            @warn "$M.$f is not available and hence rule for it can not be defined"
            continue  # Skip rules for methods not defined in the current scope
        end
        (M, f) in SKIPPED_DIFFRULES && continue
        F = typeof(getfield(getfield(@__MODULE__, M), f))
        if arity == 1
            push!(unary, F)
        elseif arity == 2
            push!(binary, F)
        end
    end
    Union{unary...}, Union{binary...}
end

# record #
#--------#

function Base.map(f::F, x::TrackedArray{X, D}) where {F <: ForwardUnary, X, D}
    g = ForwardOptimize(f).f
    T = promote_type(X, D)
    result = DiffResults.DiffResult(zero(T), zero(T))
    df = v -> ForwardDiff.derivative!(result, g, v)
    results = map(df, value(x))
    tp = tape(x)
    out = track(map(DiffResults.value, results), D, tp)
    cache = (results, df, index_bound(x, out), nothing)
    record!(tp, SpecialInstruction, map, x, out, cache)
    return out
end

# An array of `TrackedReal`s is differentiated like a `TrackedArray`.
for A in MAP_ARRAY_TYPES
    @eval function Base.map(f::F, x::TrackedArray{X, D}, y::$A) where {F <: ForwardBinary, X, D}
        g = ForwardOptimize(f).f
        if istracked(y)
            return record_map(g, x, y, D)
        end
        result = DiffResults.GradientResult(SVector(zero(X)))
        df = (vx, vy) -> let vy = vy
            ForwardDiff.gradient!(result, s -> g(s[1], vy), SVector(vx))
        end
        results = map(df, value(x), value(y))
        results = replayable(results, eltype(results))
        tp = tape(x)
        out = track(map(DiffResults.value, results), D, tp)
        cache = (results, df, index_bound(x, out), index_bound(y, out))
        record!(tp, SpecialInstruction, map, (x, y), out, cache)
        return out
    end
    @eval function Base.map(f::F, x::$A, y::TrackedArray{Y, D}) where {F <: ForwardBinary, Y, D}
        g = ForwardOptimize(f).f
        if istracked(x)
            return record_map(g, x, y, D)
        end
        result = DiffResults.GradientResult(SVector(zero(Y)))
        df = (vx, vy) -> let vx = vx
            ForwardDiff.gradient!(result, s -> g(vx, s[1]), SVector(vy))
        end
        results = map(df, value(x), value(y))
        results = replayable(results, eltype(results))
        tp = tape(y)
        out = track(map(DiffResults.value, results), D, tp)
        cache = (results, df, index_bound(x, out), index_bound(y, out))
        record!(tp, SpecialInstruction, map, (x, y), out, cache)
        return out
    end
end

Base.map(f::F, x::TrackedArray{X, D}, y::TrackedArray{Y, D}) where {F <: ForwardBinary, X, Y, D} =
    record_map(ForwardOptimize(f).f, x, y, D)

function record_map(g::G, x, y, ::Type{D}) where {G, D}
    result = DiffResults.GradientResult(SVector(zero(D), zero(D)))
    df = (vx, vy) -> ForwardDiff.gradient!(result, s -> g(s[1], s[2]), SVector(vx, vy))
    results = map(df, value(x), value(y))
    results = replayable(results, eltype(results))
    tp = tape(x, y)
    out = track(map(DiffResults.value, results), D, tp)
    cache = (results, df, index_bound(x, out), index_bound(y, out))
    record!(tp, SpecialInstruction, map, (x, y), out, cache)
    return out
end

################
# forward pass #
################

@noinline function special_forward_exec!(instruction::SpecialInstruction{typeof(map)})
    input, output = instruction.input, instruction.output
    results, df, _, _ = instruction.cache
    if istracked(input)
        map!(df, results, value(input))
    else
        a, b = input
        pull_value!(a)
        pull_value!(b)
        map!(df, results, value(a), value(b))
    end
    output_value = value(output)
    for i in eachindex(output_value)
        output_value[i] = DiffResults.value(results[i])
    end
    return nothing
end

################
# reverse pass #
################

@noinline function special_reverse_exec!(instruction::SpecialInstruction{typeof(map)})
    input = instruction.input
    output = instruction.output
    output_deriv = deriv(output)
    results = first(instruction.cache)
    # a `DiffResult` holds partials ForwardDiff already extracted, so there is no tag to check
    if istracked(input)
        diffresult_increment_deriv!(Nothing, input, output_deriv, results, 1)
    else
        a, b = input
        p = 0
        if istracked(a)
            p += 1
            diffresult_increment_deriv!(Nothing, a, output_deriv, results, p)
        end
        if istracked(b)
            p += 1
            diffresult_increment_deriv!(Nothing, b, output_deriv, results, p)
        end
    end
    unseed!(output)
    return nothing
end
