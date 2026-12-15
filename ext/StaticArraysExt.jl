module StaticArraysExt

using ReverseDiff: ReverseDiff, TrackedArray, TrackedVector, record_minus, record_mul, record_plus
using StaticArrays: SArray, StaticArray, StaticMatrix, similar_type

ReverseDiff.writable(x::SArray) = copyto!(similar(x), x)

function ReverseDiff.staticelements(t::TrackedArray{<:Any, <:Any, <:Any, VA}) where {VA <: StaticArray}
    return similar_type(VA, eltype(t))(ntuple(i -> t[i], Val(length(VA))))
end

ReverseDiff.replayable(results::StaticArray, ::Type{E}) where {E} = copyto!(similar(results, E), results)

# avoid ambiguities with StaticArrays
@inline Base.:+(x::TrackedArray{V, D}, y::StaticArray) where {V, D} = record_plus(x, y, D)
@inline Base.:+(x::StaticArray, y::TrackedArray{V, D}) where {V, D} = record_plus(x, y, D)
@inline Base.:-(x::TrackedArray{V, D}, y::StaticArray) where {V, D} = record_minus(x, y, D)
@inline Base.:-(x::StaticArray, y::TrackedArray{V, D}) where {V, D} = record_minus(x, y, D)
Base.:*(x::StaticMatrix, y::TrackedVector{V, D}) where {V, D} = record_mul(x, y, D)

end
