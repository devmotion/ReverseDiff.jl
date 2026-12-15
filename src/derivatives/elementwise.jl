#####################
# SkipOptimized map #
#####################

# dispatch #
#----------#

for f in SKIPPED_UNARY_SCALAR_FUNCS
    @eval @inline Base.map(f::typeof($f), t::TrackedArray) = map(SkipOptimize(f), t)
end

for f in SKIPPED_BINARY_SCALAR_FUNCS
    @eval begin
        @inline Base.map(f::typeof($f), x::TrackedArray, y::TrackedArray) = map(SkipOptimize(f), x, y)
    end
    for A in ARRAY_TYPES
        @eval begin
            @inline Base.map(f::typeof($f), x::$A, y::TrackedArray) = map(SkipOptimize(f), x, y)
            @inline Base.map(f::typeof($f), x::TrackedArray, y::$A) = map(SkipOptimize(f), x, y)
        end
    end
    for R in REAL_TYPES
        @eval begin
            @inline Base.map(f::typeof($f), x::$R, y::TrackedArray) = map(SkipOptimize(f), x, y)
            @inline Base.map(f::typeof($f), x::TrackedArray, y::$R) = map(SkipOptimize(f), x, y)
        end
    end
end

# record #
#--------#

@inline Base.map(f::SkipOptimize{F}, t::TrackedArray) where {F} = map(f.f, value(t))

@inline Base.map(f::SkipOptimize{F}, x::TrackedArray, y::TrackedArray) where {F} = map(f.f, value(x), value(y))
for A in ARRAY_TYPES
    @eval begin
        @inline Base.map(f::SkipOptimize{F}, x::$A, y::TrackedArray) where {F} = map(f.f, value(x), value(y))
        @inline Base.map(f::SkipOptimize{F}, x::TrackedArray, y::$A) where {F} = map(f.f, value(x), value(y))
    end
end
for R in REAL_TYPES
    @eval begin
        @inline Base.map(f::SkipOptimize{F}, x::$R, y::TrackedArray) where {F} = map(f.f, value(x), value(y))
        @inline Base.map(f::SkipOptimize{F}, x::TrackedArray, y::$R) where {F} = map(f.f, value(x), value(y))
    end
end

########################
# ForwardOptimized map #
########################

# dispatch #
#----------#

for (M, f, arity) in DiffRules.diffrules(; filter_modules = nothing)
    if !(isdefined(@__MODULE__, M) && isdefined(getfield(@__MODULE__, M), f))
        @warn "$M.$f is not available and hence rule for it can not be defined"
        continue  # Skip rules for methods not defined in the current scope
    end
    if arity == 1
        @eval @inline Base.map(f::typeof($M.$f), t::TrackedArray) = map(ForwardOptimize(f), t)
    elseif arity == 2
        (M, f) in SKIPPED_DIFFRULES && continue
        @eval @inline Base.map(f::typeof($M.$f), x::TrackedArray, y::TrackedArray) = map(ForwardOptimize(f), x, y)
        for A in ARRAY_TYPES
            @eval begin
                @inline Base.map(f::typeof($M.$f), x::$A, y::TrackedArray) = map(ForwardOptimize(f), x, y)
                @inline Base.map(f::typeof($M.$f), x::TrackedArray, y::$A) = map(ForwardOptimize(f), x, y)
            end
        end
        for R in REAL_TYPES
            @eval begin
                @inline Base.map(f::typeof($M.$f), x::$R, y::TrackedArray) = map(ForwardOptimize(f), x, y)
                @inline Base.map(f::typeof($M.$f), x::TrackedArray, y::$R) = map(ForwardOptimize(f), x, y)
            end
        end
    end
end

# record #
#--------#

Base.map(f::ForwardOptimize{F}, x::TrackedArray{X, D}) where {F, X, D} = record_map(f, x, D)

# an array of `TrackedReal`s is differentiated like a `TrackedArray`
for A in ARRAY_TYPES
    @eval begin
        Base.map(f::ForwardOptimize{F}, x::TrackedArray{X, D}, y::$A) where {F, X, D} =
            record_map(f, (x, y), D)
        Base.map(f::ForwardOptimize{F}, x::$A, y::TrackedArray{Y, D}) where {F, Y, D} =
            record_map(f, (x, y), D)
    end
end

Base.map(f::ForwardOptimize{F}, x::TrackedArray{X, D}, y::TrackedArray{Y, D}) where {F, X, Y, D} =
    record_map(f, (x, y), D)

# seeded as in `∇broadcast`
function record_map(f::ForwardOptimize{F}, input, ::Type{D}) where {F, D}
    args = scalarargs(input)
    vals = map(value, args)
    slots, _, valP = trackedslots(args)
    tag = ForwardDiff.Tag(SeedTag{F}(), typeof(vals))
    df(x::Vararg{Any, N}) where {N} = f.f(dualize(typeof(tag), slots, valP, x)...)
    results = map(df, vals...)
    tp = tape(args...)
    out = track(map(r -> ForwardDiff.value(typeof(tag), r), results), D, tp)
    record!(tp, SpecialInstruction, map, input, out, (results, df, tag))
    return out
end

################
# forward pass #
################

@noinline function special_forward_exec!(instruction::SpecialInstruction{typeof(map)})
    args = scalarargs(instruction.input)
    results, df, tag = instruction.cache
    foreach(pull_value!, args)
    map!(df, results, map(value, args)...)
    map!(r -> ForwardDiff.value(typeof(tag), r), value(instruction.output), results)
    return nothing
end

################
# reverse pass #
################

@noinline function special_reverse_exec!(instruction::SpecialInstruction{typeof(map)})
    args = scalarargs(instruction.input)
    output = instruction.output
    output_deriv = deriv(output)
    results, _, tag = instruction.cache
    _, positions, valP = trackedslots(args)
    foreach(positions, ntuple(identity, valP)) do p, k
        diffresult_increment_deriv!(typeof(tag), getat(args, p), output_deriv, results, k)
    end
    unseed!(output)
    return nothing
end
