# MadNLP.jl
# Created by Sungho Shin (sungho.shin@wisc.edu)

abstract type AbstractSparseMatrixCOO{Tv,Ti<:Integer} <: AbstractSparseMatrix{Tv,Ti} end

mutable struct SparseMatrixCOO{Tv,Ti,VTv<:AbstractVector{Tv},VTi<:AbstractVector{Ti}} <: AbstractSparseMatrixCOO{Tv,Ti}
    m::Int
    n::Int
    I::VTi
    J::VTi
    V::VTv
end
size(A::SparseMatrixCOO) = (A.m,A.n)
getindex(A::SparseMatrixCOO{Tv,Ti},i::Int,j::Int) where {Tv, Ti <: Integer} = sum(A.V[(A.I.==i) .* (A.J.==j)])
nnz(A::SparseMatrixCOO) = length(A.I)

function findIJ(S::SparseMatrixCSC{Tv,Ti}) where {Tv,Ti}
    numnz = nnz(S)
    I = Vector{Ti}(undef,numnz)
    J = Vector{Ti}(undef,numnz)

    cnt = 1
    @inbounds for col = 1 : size(S, 2), k = getcolptr(S)[col] : (getcolptr(S)[col+1]-1)
        I[cnt] = rowvals(S)[k]
        J[cnt] = col
        cnt += 1
    end

    return I,J
end

get_mapping(dest::Matrix{Tv}, src::SparseMatrixCOO{Tv,Ti}) where {Tv,Ti} = nothing

function diag!(dest::AbstractVector{T}, src::AbstractMatrix{T}) where T
    @assert length(dest) == size(src, 1)
    @inbounds for i in eachindex(dest)
        dest[i] = src[i, i]
    end
end
get_tril_to_full(csc::AbstractSparseMatrix{Tv, Ti}) where {Tv, Ti} = get_tril_to_full(Tv, csc)
function get_tril_to_full(T, csc::AbstractSparseMatrix{Tv, Ti}) where {Tv, Ti <: Integer}
    m, n = size(csc)
    cscind = SparseMatrixCSC{Int,Ti}(Symmetric(
            SparseMatrixCSC{Int, Ti}(m, n, host_array(getcolptr(csc)), host_array(rowvals(csc)), collect(1:nnz(csc))), :L
        )
    )
    full = _get_sparse_csc(
        (m, n),
        device_array(csc, cscind.colptr),
        device_array(csc, cscind.rowval),
        similar(nonzeros(csc), T, nnz(cscind)),
    )
    return full, view(nonzeros(csc), device_array(csc, cscind.nzval))
end

# Host and device copies of the index arrays of a sparse matrix. The GPU sparse
# matrices (`GPUArrays.AbstractGPUSparseMatrixCSC`) go through the generic methods.
host_array(v::Vector) = v
host_array(v::AbstractVector) = Array(v)
device_array(::SparseMatrixCSC, v::Vector) = v
device_array(A::AbstractSparseMatrix, v::Vector) = copyto!(similar(nonzeros(A), eltype(v), length(v)), v)
function tril_to_full!(dense::Matrix{T}) where T
    for i=1:size(dense,1)
        Threads.@threads for j=i:size(dense,2)
            @inbounds dense[i,j]=dense[j,i]
        end
    end
end

"""
    coo_to_csc(coo::SparseMatrixCOO, create = n -> similar(coo.V, n))

Return the CSC matrix with the sparsity pattern of `coo`, and the map from the entries of `coo`
to its nonzeros (see [`coo_to_csc_values!`](@ref)). The nonzeros are stored in `create(n)`, a
vector of length `n`: a KKT system passes `n -> create_array(cb, n)`, so that the model
decides where they are stored.
"""
function coo_to_csc(coo::SparseMatrixCOO, create = n -> similar(coo.V, n))
    cscind = sparse(
        coo.I,
        coo.J,
        fill!(similar(coo.I,nnz(coo)), 1),
        coo.m,
        coo.n
    )
    nzval = create(nnz(cscind))
    fill!(nzval, 0)

    csc = SparseMatrixCSC(
        coo.m,coo.n,cscind.colptr,cscind.rowval,nzval,
    )
    map = get_mapping(csc, coo)

    return csc, map
end

function _get_coo_to_csc(I,J,cscind,map)
    for i=1:length(I)
        @inbounds map[i] = cscind[I[i],J[i]]
    end
end
"""
    coo_to_csc_values!(nzval, V, map)

Set the nonzeros `nzval` of a CSC matrix from the COO values `V`, with the map returned by
[`coo_to_csc`](@ref): `nzval` is zeroed, then `V[i]` is added to `nzval[map[i]]`, so
duplicate COO entries are summed.
"""
function coo_to_csc_values!(vec1, vec2, map)
    T = eltype(vec1)
    fill!(vec1, zero(T))
    for i=1:length(map)
        @inbounds vec1[map[i]] += vec2[i]
    end
end

function transfer!(dest::AbstractSparseMatrix, src::SparseMatrixCOO, map)
    coo_to_csc_values!(nonzeros(dest), src.V, map)
    return dest
end

# Sparse kernels for the instances of a batch: one sparsity pattern, and matrices with the values
# of each instance in their columns. Each has a method for `Array`s here, which follows the
# order of the operations of its single-instance twin, and one kernel for GPU arrays in the GPU
# extension. `mask` holds one `Bool` per instance: the columns of the instances whose entry is
# `false` are left as they are.

"""
    batch_coo_to_csc_values!(nzval::AbstractMatrix, V::AbstractMatrix, map, mask)

[`coo_to_csc_values!`](@ref) for the instances of a batch: for each instance `b` with `mask[b]`,
set column `b` of the nonzeros `nzval` of the CSC matrices from column `b` of the COO values
`V`, with the map of their common sparsity pattern.
"""
function batch_coo_to_csc_values!(nzval::AbstractMatrix{T}, V::AbstractMatrix, map, mask) where {T}
    @inbounds for b in axes(nzval, 2)
        mask[b] || continue
        for i in axes(nzval, 1)
            nzval[i, b] = zero(T)
        end
        for i in 1:length(map)
            nzval[map[i], b] += V[i, b]
        end
    end
    return nzval
end

"""
    SparseRows(ptr, ind, nz)

The sparsity pattern of a matrix by rows: the entries of row `i` are `ptr[i]:(ptr[i + 1] - 1)`,
entry `p` is in column `ind[p]`, and its value is at position `nz[p]` of the nonzeros of the
matrix. [`batch_mul!`](@ref) multiplies by the matrices of a batch that have this pattern.
"""
struct SparseRows{VI <: AbstractVector{<:Integer}}
    ptr::VI
    ind::VI
    nz::VI
end

# The index vectors of the patterns are built on the host, then stored like the values `like`.
_like(like::AbstractArray, v::Vector) = copyto!(similar(like, eltype(v), length(v)), v)

"""
    sparse_rows(A::AbstractSparseMatrix, like = nonzeros(A))
    sparse_rows(A'::Adjoint, like)

The [`SparseRows`](@ref) of the CSC matrix `A`, with the entries of each row by increasing
column, or of its adjoint, whose rows are the columns of `A`: the orders in which the products
`A * x` and `A' * x` add up each entry of their result. Only the pattern of `A` is read. The
index vectors are stored in arrays like `like`.
"""
function sparse_rows(A::AbstractSparseMatrix, like = nonzeros(A))
    colptr, rowval = host_array(getcolptr(A)), host_array(rowvals(A))
    ptr = zeros(Int32, size(A, 1) + 1)
    for i in rowval
        ptr[i + 1] += 1
    end
    ptr[1] = 1
    for i in 2:length(ptr)
        ptr[i] += ptr[i - 1]
    end
    ind, nz, next = zeros(Int32, length(rowval)), zeros(Int32, length(rowval)), copy(ptr)
    for col in 1:size(A, 2), j in colptr[col]:(colptr[col + 1] - 1)
        p = next[rowval[j]]
        ind[p], nz[p] = col, j
        next[rowval[j]] = p + 1
    end
    return SparseRows(_like(like, ptr), _like(like, ind), _like(like, nz))
end
function sparse_rows(At::Adjoint{<:Any, <:AbstractSparseMatrix}, like = nonzeros(parent(At)))
    A = parent(At)
    return SparseRows(
        _like(like, Int32.(host_array(getcolptr(A)))), _like(like, Int32.(host_array(rowvals(A)))),
        _like(like, collect(Int32, 1:nnz(A))),
    )
end

"""
    batch_mul!(Y::AbstractMatrix, rows::SparseRows, V::AbstractMatrix, X::AbstractMatrix, mask)

The products of the matrices of a batch that have the pattern `rows`, with the nonzeros of
instance `b` in column `b` of `V`: for each instance `b` with `mask[b]`, set the first rows of
column `b` of `Y`, one per row of the pattern, to the product with column `b` of `X`. The
entries of a row are added in their order in `rows`.
"""
function batch_mul!(Y::AbstractMatrix{T}, rows::SparseRows, V::AbstractMatrix, X::AbstractMatrix, mask) where {T}
    (; ptr, ind, nz) = rows
    @inbounds for b in axes(Y, 2)
        mask[b] || continue
        for i in 1:(length(ptr) - 1)
            acc = zero(T)
            for p in ptr[i]:(ptr[i + 1] - 1)
                acc += V[nz[p], b] * X[ind[p], b]
            end
            Y[i, b] = acc
        end
    end
    return Y
end

function get_mapping(dest::SparseMatrixCSC{Tv1,Ti1}, src::SparseMatrixCOO{Tv2,Ti2}) where {Tv1,Tv2,Ti1,Ti2}
    map = similar(src.V, Int, nnz(src))
    dest.nzval .= 1:nnz(dest)
    _get_coo_to_csc(src.I, src.J, dest, map)
    return map
end

function Matrix{Tv}(coo::SparseMatrixCOO{Tv,Ti}) where {Tv,Ti<:Integer}
    return Matrix{Tv}(undef,coo.m,coo.n)
end

Base.copyto!(dense::Matrix,coo::SparseMatrixCOO) = _copyto!(dense,coo.I,coo.J,coo.V)
function _copyto!(dense::Matrix{Tv},I,J,V) where Tv
    fill!(dense, zero(Tv))
    for i=1:length(I)
        @inbounds dense[I[i], J[i]] += V[i]
    end
    return dense
end

function force_lower_triangular!(I,J)
    @simd for i=1:length(I)
        @inbounds if J[i] > I[i]
            tmp=J[i]
            J[i]=I[i]
            I[i]=tmp
        end
    end
end

