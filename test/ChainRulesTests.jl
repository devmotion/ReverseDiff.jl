module ChainRulesTest

using LinearAlgebra
using ChainRulesCore
using DiffResults
using FillArrays
using ReverseDiff
using Test

struct MyStruct end
f(::MyStruct, x) = sum(4x .+ 1)
f(x, y::MyStruct) = sum(4x .+ 1)
f(x) = sum(4x .+ 1)

function ChainRulesCore.rrule(::typeof(f), x)
    r = f(x)
    function back(d)
        #=
        The proper derivative of `f` is 4, but in order to
        check if `ChainRulesCore.rrule` had taken over the compuation,
        we define a rrule that returns 3 as `f`'s derivative.

        After importing this rrule into ReverseDiff, if we get 3
        rather than 4 when we compute the derivative of `f`, it means
        the importing mechanism works.
        =#
        return NoTangent(), fill(3 * d, size(x))
    end
    return r, back
end
function ChainRulesCore.rrule(::typeof(f), ::MyStruct, x)
    r = f(MyStruct(), x)
    function back(d)
        return NoTangent(), NoTangent(), fill(3 * d, size(x))
    end
    return r, back
end
function ChainRulesCore.rrule(::typeof(f), x, ::MyStruct)
    r = f(x, MyStruct())
    function back(d)
        return NoTangent(), fill(3 * d, size(x)), NoTangent()
    end
    return r, back
end

ReverseDiff.@grad_from_chainrules f(x::ReverseDiff.TrackedArray)
# test arg type hygiene
ReverseDiff.@grad_from_chainrules f(::MyStruct, x::ReverseDiff.TrackedArray)
ReverseDiff.@grad_from_chainrules f(x::ReverseDiff.TrackedArray, y::MyStruct)

g(x, y) = sum(4x .+ 4y)

function ChainRulesCore.rrule(::typeof(g), x, y)
    r = g(x, y)
    function back(d)
        # same as above, use 3 and 5 as the derivatives
        return NoTangent(), fill(3 * d, size(x)), fill(5 * d, size(x))
    end
    return r, back
end

ReverseDiff.@grad_from_chainrules g(x::ReverseDiff.TrackedArray, y)
ReverseDiff.@grad_from_chainrules g(x, y::ReverseDiff.TrackedArray)
ReverseDiff.@grad_from_chainrules g(x::ReverseDiff.TrackedArray, y::ReverseDiff.TrackedArray)

@testset "rrule in ChainRules and ReverseDiff" begin
    ## ChainRules
    # function f
    input = rand(3, 3)
    output, back = ChainRulesCore.rrule(f, input)
    _, d = back(1)
    @test output == f(input)
    @test d == fill(3, size(input))
    # function g
    inputs = rand(3, 3), rand(3, 3)
    output, back = ChainRulesCore.rrule(g, inputs...)
    _, d1, d2 = back(1)
    @test output == g(inputs...)
    @test d1 == fill(3, size(inputs[1]))
    @test d2 == fill(5, size(inputs[2]))


    ## ReverseDiff
    #function f
    inputs = (rand(3, 3),)

    results = (similar(inputs[1]),)
    f_tape = ReverseDiff.GradientTape(x -> f(x) + 2, (rand(3, 3),))
    ReverseDiff.gradient!(results, f_tape, inputs)

    @test results[1] == fill(3, size(inputs[1]))

    results = (similar(inputs[1]),)
    compiled_tape = ReverseDiff.CompiledTape(f_tape)
    ReverseDiff.gradient!(results, compiled_tape, inputs)
    @test results[1] == fill(3, size(inputs[1]))

    # function g
    inputs = rand(3, 3), rand(3, 3)

    results = (similar(inputs[1]), similar(inputs[2]))
    f_tape = ReverseDiff.GradientTape((x, y) -> g(x, y) + 2, (rand(3, 3), rand(3, 3)))
    ReverseDiff.gradient!(results, f_tape, inputs)

    @test results[1] == fill(3, size(inputs[1]))
    @test results[2] == fill(5, size(inputs[2]))

    results = (similar(inputs[1]), similar(inputs[2]))
    compiled_tape = ReverseDiff.CompiledTape(f_tape)
    ReverseDiff.gradient!(results, compiled_tape, inputs)
    @test results[1] == fill(3, size(inputs[1]))
    @test results[2] == fill(5, size(inputs[2]))

end

@testset "custom struct input" begin
    input = rand(3, 3)
    output, back = ChainRulesCore.rrule(f, MyStruct(), input)
    _, _, d = back(1)
    @test output == f(MyStruct(), input)
    @test d == fill(3, size(input))

    output, back = ChainRulesCore.rrule(f, input, MyStruct())
    _, d, _ = back(1)
    @test output == f(input, MyStruct())
    @test d == fill(3, size(input))
end

### Tape test
@testset "Tape test: Ensure ordinary call is not tracked" begin
    tp = ReverseDiff.InstructionTape()

    f(x) = sum(2x .+ g([1, 2], [3, 4]))
    x = rand(3, 3)
    xt = ReverseDiff.track(copy(x), tp)
    # record
    yt = f(xt)
    ReverseDiff.finish!(tp)
    @test length(tp) == 3 # sum, broadcast+, broadcast*, but not `g`
end

### Functions with varargs and kwargs
# Varargs
f_vararg(x, args...) = sum(4x .+ sum(args))

function ChainRulesCore.rrule(::typeof(f_vararg), x, args...)
    r = f_vararg(x, args...)
    function back(d)
        return NoTangent(), fill(3 * d, size(x))
    end
    return r, back
end

ReverseDiff.@grad_from_chainrules f_vararg(x::ReverseDiff.TrackedArray, args...)

@testset "Function with Varargs" begin
    inputs = (rand(3, 3),)

    results = (similar(inputs[1]),)
    f_tape = ReverseDiff.GradientTape(x -> f_vararg(x, 1, 2, 3) + 2, (rand(3, 3),))
    ReverseDiff.gradient!(results, f_tape, inputs)

    @test results[1] == fill(3, size(inputs[1]))
end


# Vargs and kwargs
f_kw(x, args...; k = 1, kwargs...) = sum(4x .+ sum(args) .+ (k + kwargs[:j]))

function ChainRulesCore.rrule(::typeof(f_kw), x, args...; k = 1, kwargs...)
    r = f_kw(x, args...; k = k, kwargs...)
    function back(d)
        return NoTangent(), fill(3 * d, size(x))
    end
    return r, back
end

ReverseDiff.@grad_from_chainrules f_kw(x::ReverseDiff.TrackedArray, args...; k = 1, kwargs...)

@testset "Function with Varargs and kwargs" begin
    inputs = (rand(3, 3),)

    results = (similar(inputs[1]),)
    f_tape = ReverseDiff.GradientTape(x -> f_kw(x, 1, 2, 3; k = 2, j = 3) + 2, (rand(3, 3),))
    ReverseDiff.gradient!(results, f_tape, inputs)

    @test results[1] == fill(3, size(inputs[1]))
end

### Mix @grad and @grad_from_chainrules

h(x) = 10x
h(x::ReverseDiff.TrackedArray) = ReverseDiff.track(h, x)
ReverseDiff.@grad function h(x)
    xv = ReverseDiff.value(x)
    return h(xv), Δ -> (Δ * 7,) # use 7 asits derivatives
end

@testset "ReverseDiff and ChainRules Mixed" begin
    t(x) = g(x, h(x))
    inputs = (rand(3, 3),)
    results = (similar(inputs[1]),)

    g_tape = ReverseDiff.GradientTape(t, (rand(3, 3),))
    ReverseDiff.gradient!(results, g_tape, inputs)
    @test results[1] == fill(38, size(inputs[1])) # 38 = 3 + 5 * 7
end

### Thunked tangents
# Lazy tangents have to be unthunked: `increment_deriv!` only accepts arrays and reals.

f_thunk(x) = sum(4x .+ 1)
function ChainRulesCore.rrule(::typeof(f_thunk), x)
    # `InplaceableThunk` is what ChainRules' matrix rules hand back
    pb_f_thunk(Δ) = (NoTangent(), InplaceableThunk(ȳ -> ȳ .+= 3Δ, @thunk(fill(3Δ, size(x)))))
    return f_thunk(x), pb_f_thunk
end
ReverseDiff.@grad_from_chainrules f_thunk(x::ReverseDiff.TrackedArray)

f_thunk(x::Real) = 4x + 1
function ChainRulesCore.rrule(::typeof(f_thunk), x::Real)
    pb_f_thunk_scalar(Δ) = (NoTangent(), @thunk(3Δ))
    return f_thunk(x), pb_f_thunk_scalar
end
ReverseDiff.@grad_from_chainrules f_thunk(x::ReverseDiff.TrackedReal)

# `@grad_from_chainrules` dispatches on `TrackedArray`, so only `@grad` reaches an array
# that merely *holds* tracked elements
g_thunk(a, b) = sum(a) + sum(b)
function g_thunk(a::AbstractVector, b::AbstractVector)
    if ReverseDiff.istracked(a) || ReverseDiff.istracked(b)
        return ReverseDiff.track(g_thunk, a, b)
    else
        return sum(a) + sum(b)
    end
end
ReverseDiff.@grad function g_thunk(a, b)
    av, bv = ReverseDiff.value(a), ReverseDiff.value(b)
    pb_g_thunk(Δ) = (@thunk(fill(3Δ, size(av))), @thunk(fill(5Δ, size(bv))))
    return sum(av) + sum(bv), pb_g_thunk
end

@testset "thunked tangents" begin
    x = rand(3, 3)
    @test ReverseDiff.gradient(f_thunk, x) == fill(3, size(x))
    @test ReverseDiff.gradient(u -> f_thunk(u[1]), [2.0]) == [3.0]

    # the thunk for the untracked argument is dropped rather than forced
    @test ReverseDiff.gradient(u -> g_thunk(Real[u[1], u[2]], [1.0, 2.0]), [1.0, 2.0]) == [3.0, 3.0]
    @test ReverseDiff.gradient(u -> g_thunk([1.0, 2.0], Real[u[1], u[1]]), [1.0, 2.0]) == [10.0, 0.0]
end

### Rule path
# Rules defined with `@grad` and `@grad_from_chainrules` are recorded and replayed alike.

# records a tape at `x0` and checks the gradient at `x1`, uncompiled and compiled
function test_replay(f, x0, x1, expected)
    tape = ReverseDiff.GradientTape(f, x0)
    @test ReverseDiff.gradient!(tape, x1) ≈ expected
    @test ReverseDiff.gradient!(ReverseDiff.compile(tape), x1) ≈ expected
    return nothing
end

# zero tangents (#314)
f_zero(x, y) = sum(x)
ChainRulesCore.rrule(::typeof(f_zero), x, y) = f_zero(x, y), Δ -> (NoTangent(), fill(Δ, size(x)), ZeroTangent())
ReverseDiff.@grad_from_chainrules f_zero(x::ReverseDiff.TrackedArray, y::ReverseDiff.TrackedArray)

h_zero(x, y) = x
ChainRulesCore.rrule(::typeof(h_zero), x, y) = h_zero(x, y), Δ -> (NoTangent(), Δ, NoTangent())
ReverseDiff.@grad_from_chainrules h_zero(x::ReverseDiff.TrackedReal, y::ReverseDiff.TrackedReal)

g_zero(x, y) = sum(x)
g_zero(x::ReverseDiff.TrackedArray, y::ReverseDiff.TrackedArray) = ReverseDiff.track(g_zero, x, y)
ReverseDiff.@grad function g_zero(x, y)
    return sum(ReverseDiff.value(x)), Δ -> (fill(Δ, size(x)), nothing)
end

@testset "zero tangents" begin
    @test ReverseDiff.gradient(f_zero, ([1.0, 2.0], [3.0, 4.0])) == ([1.0, 1.0], [0.0, 0.0])
    @test ReverseDiff.gradient(z -> h_zero(z[1], z[2]), [1.0, 2.0]) == [1.0, 0.0]
    @test ReverseDiff.gradient(g_zero, ([1.0, 2.0], [3.0, 4.0])) == ([1.0, 1.0], [0.0, 0.0])
end

# too few tangents (#315)
f_few(x, y) = sum(x) + 10 * sum(y)
ChainRulesCore.rrule(::typeof(f_few), x, y) = f_few(x, y), Δ -> (NoTangent(), fill(Δ, size(x)))
ReverseDiff.@grad_from_chainrules f_few(x::ReverseDiff.TrackedArray, y::ReverseDiff.TrackedArray)

g_few(x, y) = sum(x) + 10 * sum(y)
g_few(x::ReverseDiff.TrackedArray, y::ReverseDiff.TrackedArray) = ReverseDiff.track(g_few, x, y)
ReverseDiff.@grad function g_few(x, y)
    return g_few(ReverseDiff.value(x), ReverseDiff.value(y)), Δ -> (fill(Δ, size(x)),)
end

@testset "wrong number of tangents" begin
    @test_throws ArgumentError ReverseDiff.gradient(f_few, ([1.0, 2.0], [3.0, 4.0]))
    @test_throws ArgumentError ReverseDiff.gradient(g_few, ([1.0, 2.0], [3.0, 4.0]))
end

# rules for functions with built-in instructions (#316)
import LinearAlgebra: dot

struct MyMat <: AbstractMatrix{Float64}
    A::Matrix{Float64}
end
Base.size(M::MyMat) = size(M.A)
Base.getindex(M::MyMat, i::Int, j::Int) = M.A[i, j]
# rules are called with copies of untracked array arguments, which must keep their type
Base.copy(M::MyMat) = MyMat(copy(M.A))

dot(M::MyMat, x::ReverseDiff.TrackedArray) = ReverseDiff.track(dot, M, x)
ReverseDiff.@grad function dot(M::MyMat, x::AbstractArray)
    return dot(M.A, ReverseDiff.value(x)), Δ -> (nothing, Δ .* M.A)
end

ChainRulesCore.rrule(::typeof(dot), x::AbstractArray, M::MyMat) = dot(x, M.A), Δ -> (NoTangent(), Δ .* M.A, NoTangent())
ReverseDiff.@grad_from_chainrules dot(x::ReverseDiff.TrackedArray, M::MyMat)

@testset "rules for functions with built-in instructions" begin
    M = MyMat([1.0 2.0; 3.0 4.0])
    @test ReverseDiff.gradient(x -> dot(M, x), ones(2, 2)) == M.A
    @test ReverseDiff.gradient(x -> dot(x, M), ones(2, 2)) == M.A
    # the built-in instruction is unaffected
    @test ReverseDiff.gradient(x -> dot(x, x), [1.0, 2.0]) == [2.0, 4.0]
end

@testset "arguments whose copy changes type" begin
    X, Y = rand(3, 3), rand(3, 3)
    @test_throws ArgumentError ReverseDiff.gradient(x -> g(x, view(Y, :, :)), X)
    @test_throws ArgumentError ReverseDiff.gradient(x -> g(x, Y'), X)
    @test ReverseDiff.gradient(x -> g(x, collect(Y')), X) == fill(3, size(X))
end

# replay at new inputs (#187)
f_replay(x) = sin(x) + cos(x)
ChainRulesCore.rrule(::typeof(f_replay), x::Real) = f_replay(x), Δ -> (NoTangent(), Δ * (cos(x) - sin(x)))
ReverseDiff.@grad_from_chainrules f_replay(x::ReverseDiff.TrackedReal)

g_replay(x) = sin(x) + cos(x)
g_replay(x::ReverseDiff.TrackedReal) = ReverseDiff.track(g_replay, x)
ReverseDiff.@grad function g_replay(x::Real)
    xv = ReverseDiff.value(x)
    return g_replay(xv), Δ -> (Δ * (cos(xv) - sin(xv)),)
end

f_replay_array(x) = sum(abs2, x)
ChainRulesCore.rrule(::typeof(f_replay_array), x::AbstractArray) = f_replay_array(x), Δ -> (NoTangent(), 2Δ .* x)
ReverseDiff.@grad_from_chainrules f_replay_array(x::ReverseDiff.TrackedArray)

g_replay_array(x) = sum(abs2, x)
g_replay_array(x::ReverseDiff.TrackedArray) = ReverseDiff.track(g_replay_array, x)
ReverseDiff.@grad function g_replay_array(x::AbstractArray)
    xv = ReverseDiff.value(x)
    return g_replay_array(xv), Δ -> (2Δ .* xv,)
end

@testset "replay at new inputs" begin
    x0, x1 = [0.5], [1.5]
    test_replay(x -> f_replay(x[1]), x0, x1, [cos(x1[1]) - sin(x1[1])])
    test_replay(x -> g_replay(x[1]), x0, x1, [cos(x1[1]) - sin(x1[1])])

    x0, x1 = [1.0, 2.0], [3.0, -4.0]
    test_replay(f_replay_array, x0, x1, 2x1)
    test_replay(g_replay_array, x0, x1, 2x1)
end

# outputs without linear indexing (#321)
f_diagonal(x) = Diagonal(x)
ChainRulesCore.rrule(::typeof(f_diagonal), x) = f_diagonal(x), Δ -> (NoTangent(), diag(unthunk(Δ)))
ReverseDiff.@grad_from_chainrules f_diagonal(x::ReverseDiff.TrackedArray)

g_triu(x) = UpperTriangular(x)
g_triu(x::ReverseDiff.TrackedArray) = ReverseDiff.track(g_triu, x)
ReverseDiff.@grad function g_triu(x)
    return UpperTriangular(ReverseDiff.value(x)), Δ -> (triu(Δ),)
end

@testset "outputs without linear indexing" begin
    @test ReverseDiff.gradient(x -> sum(f_diagonal(x)), [1.0, 2.0]) == [1.0, 1.0]
    @test ReverseDiff.gradient(x -> sum(g_triu(x)), [1.0 2.0; 3.0 4.0]) == [1.0 1.0; 0.0 1.0]

    test_replay(x -> sum(abs2.(f_diagonal(x))), [1.0, 2.0], [3.0, -4.0], [6.0, -8.0])
    X0, X1 = [1.0 2.0; 3.0 4.0], [-1.0 5.0; 6.0 7.0]
    test_replay(x -> sum(abs2.(g_triu(x))), X0, X1, 2 .* triu(X1))
end

# structured and malformed tangents
f_diagonal_tangent(x) = tr(x)
ChainRulesCore.rrule(::typeof(f_diagonal_tangent), x) = f_diagonal_tangent(x), Δ -> (NoTangent(), Diagonal(fill(Δ, size(x, 1))))
ReverseDiff.@grad_from_chainrules f_diagonal_tangent(x::ReverseDiff.TrackedArray)

f_fill_tangent(x) = sum(x)
ChainRulesCore.rrule(::typeof(f_fill_tangent), x) = f_fill_tangent(x), Δ -> (NoTangent(), Fill(Δ, size(x)))
ReverseDiff.@grad_from_chainrules f_fill_tangent(x::ReverseDiff.TrackedArray)

# `add!` must add in place
f_not_inplace(x) = sum(x)
function ChainRulesCore.rrule(::typeof(f_not_inplace), x)
    pb_f_not_inplace(Δ) = (NoTangent(), InplaceableThunk(ȳ -> ȳ .+ Δ, @thunk(fill(Δ, size(x)))))
    return f_not_inplace(x), pb_f_not_inplace
end
ReverseDiff.@grad_from_chainrules f_not_inplace(x::ReverseDiff.TrackedArray)

f_wrong_size(x) = sum(x)
ChainRulesCore.rrule(::typeof(f_wrong_size), x) = f_wrong_size(x), Δ -> (NoTangent(), fill(Δ, length(x)))
ReverseDiff.@grad_from_chainrules f_wrong_size(x::ReverseDiff.TrackedArray)

f_scalar_tangent(x) = sum(x)
ChainRulesCore.rrule(::typeof(f_scalar_tangent), x) = f_scalar_tangent(x), Δ -> (NoTangent(), Δ)
ReverseDiff.@grad_from_chainrules f_scalar_tangent(x::ReverseDiff.TrackedArray)

f_no_rrule(x) = sum(x)
ReverseDiff.@grad_from_chainrules f_no_rrule(x::ReverseDiff.TrackedArray)

@testset "structured and malformed tangents" begin
    X = [1.0 2.0; 3.0 4.0]
    @test ReverseDiff.gradient(f_diagonal_tangent, X) == [1.0 0.0; 0.0 1.0]
    @test ReverseDiff.gradient(f_fill_tangent, X) == ones(2, 2)

    @test_throws ArgumentError ReverseDiff.gradient(f_not_inplace, X)
    @test_throws DimensionMismatch ReverseDiff.gradient(f_wrong_size, X)
    @test_throws ArgumentError ReverseDiff.gradient(f_scalar_tangent, X)
    @test_throws ArgumentError ReverseDiff.gradient(f_no_rrule, X)
end

# replaying requires the type of the pullback to be fixed
f_unstable(x) = abs(x)
function ChainRulesCore.rrule(::typeof(f_unstable), x::Real)
    if x > 0
        return f_unstable(x), Δ -> (NoTangent(), Δ)
    else
        return f_unstable(x), Δ -> (NoTangent(), -Δ)
    end
end
ReverseDiff.@grad_from_chainrules f_unstable(x::ReverseDiff.TrackedReal)

@testset "pullback type changes on replay" begin
    tape = ReverseDiff.GradientTape(x -> f_unstable(x[1]), [1.0])
    @test_throws ArgumentError ReverseDiff.gradient!(tape, [-1.0])
    @test_throws ArgumentError ReverseDiff.gradient!(ReverseDiff.compile(tape), [-1.0])
end

### Isolated Scope
module IsolatedModuleForTestingScoping
    using ChainRulesCore
    using ReverseDiff: ReverseDiff, @grad_from_chainrules

    f(x) = sum(4x .+ 1)

    function ChainRulesCore.rrule(::typeof(f), x)
        r = f(x)
        function back(d)
            # return a distinguishable but improper grad
            return NoTangent(), fill(3 * d, size(x))
        end
        return r, back
    end

    @grad_from_chainrules f(x::ReverseDiff.TrackedArray)

    module SubModule
        using Test
        using ReverseDiff: TrackedArray, GradientTape, gradient!
        using ..IsolatedModuleForTestingScoping: f
        @testset "rrule in Isolated Scope" begin
            inputs = (rand(3, 3),)

            results = (similar(inputs[1]),)
            f_tape = GradientTape(x -> f(x) + 2, (rand(3, 3),))
            gradient!(results, f_tape, inputs)

            @test results[1] == fill(3, size(inputs[1]))
        end

    end # end of SubModule
end # end of IsolatedModuleForTestingScoping

end
