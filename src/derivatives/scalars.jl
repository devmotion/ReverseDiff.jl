###################
# ForwardOptimize #
###################

for (M, f, arity) in DiffRules.diffrules(; filter_modules = nothing)
    if !(isdefined(@__MODULE__, M) && isdefined(getfield(@__MODULE__, M), f))
        @warn "$M.$f is not available and hence rule for it can not be defined"
        continue  # Skip rules for methods not defined in the current scope
    end
    (M, f) in SKIPPED_DIFFRULES && continue
    if arity == 1
        @eval @inline $M.$(f)(t::TrackedReal) = ForwardOptimize($M.$(f))(t)
    elseif arity == 2
        @eval @inline $M.$(f)(a::TrackedReal, b::TrackedReal) = ForwardOptimize($M.$(f))(a, b)
        for R in REAL_TYPES
            @eval begin
                @inline $M.$(f)(a::TrackedReal, b::$R) = ForwardOptimize($M.$(f))(a, b)
                @inline $M.$(f)(a::$R, b::TrackedReal) = ForwardOptimize($M.$(f))(a, b)
            end
        end
    end
end

################
# SkipOptimize #
################

# unary #
#-------#

for f in SKIPPED_UNARY_SCALAR_FUNCS
    @eval @inline Base.$(f)(t::TrackedReal) = SkipOptimize($(f))(t)
end

# binary #
#--------#

for f in SKIPPED_BINARY_SCALAR_FUNCS
    @eval @inline Base.$(f)(a::TrackedReal, b::TrackedReal) = SkipOptimize($(f))(a, b)
    for R in REAL_TYPES
        @eval begin
            @inline Base.$(f)(a::$R, b::TrackedReal) = SkipOptimize($(f))(a, b)
            @inline Base.$(f)(a::TrackedReal, b::$R) = SkipOptimize($(f))(a, b)
        end
    end
end

###########
# reverse #
###########

@noinline function scalar_reverse_exec!(instruction::ScalarInstruction{F, I, O, C}) where {F, I, O, C}
    output = instruction.output
    result, _, tag, targets = instruction.cache
    increment_targets!(typeof(tag), scalarargs(instruction.input), deriv(output), result, targets)
    unseed!(output)
    return nothing
end

###########
# forward #
###########

@noinline function scalar_forward_exec!(instruction::ScalarInstruction{F, I, O, C}) where {F, I, O, C}
    args = scalarargs(instruction.input)
    _, df, tag, targets = instruction.cache
    foreach(pull_value!, args)
    result = df(map(value, args)...)
    value!(instruction.output, ForwardDiff.value(typeof(tag), result))
    instruction.cache = (result, df, tag, targets)
    return nothing
end

# a unary instruction stores its argument unwrapped
scalarargs(input::Tuple) = input
scalarargs(input) = (input,)

# `∇broadcast` for one element: closed-form partials would save no storage here
@inline function ∇scalar(f::F, input) where {F}
    args = scalarargs(input)
    vals = map(value, args)
    inds, targs, untracked = splitargs(args)
    T, df = seeded(f, targs, untracked, inds, vals)
    E = seededtype(T, df, vals)
    result = df(vals...)
    if E === nothing
        return result
    end
    D = mapreduce(getouttype, promote_type, targs)
    tp = tape(targs...)
    out = track(ForwardDiff.value(T, result), D, tp)
    cache = (convert(E, result), df, T(), seedtargets(targs, out))
    record!(tp, ScalarInstruction, f, input, out, cache)
    return out
end

Base.prevfloat(r::TrackedReal) = r - eps(value(r))
Base.nextfloat(r::TrackedReal) = r + eps(value(r))
