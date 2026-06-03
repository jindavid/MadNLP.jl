# Low-level helpers for the batched solver.
# Ported from MadIPM.jl `src/batch/utils.jl`.

# Wrap one column of a packed `(len, batch)` matrix as a length-`n` vector of type `VT`
# WITHOUT copying, so a per-instance linear solver can alias the batch storage.
# `shift` is the 1-based linear index of the column's first element.
function _madnlp_unsafe_column_wrap(mat::MT, n, shift, ::Type{VT}) where {T, MT<:AbstractMatrix{T}, VT<:AbstractVector{T}}
    return unsafe_wrap(VT, pointer(mat, shift), n)
end

# Build a CSC matrix that shares `A`'s sparsity (colptr/rowval) but swaps in `nzval`.
function _csc_with_nzval(A::SparseArrays.SparseMatrixCSC, nzval, n)
    return SparseArrays.SparseMatrixCSC(n, n, SparseArrays.getcolptr(A), SparseArrays.rowvals(A), nzval)
end
