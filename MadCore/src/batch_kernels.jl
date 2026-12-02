# Sparse kernels for the linear algebra of the instances of a batch: the products with the
# matrices of the KKT systems, the condensation, and the scaling sweep of the scaled
# factorization. As the kernels of matrixtools.jl: one sparsity pattern, matrices with the values
# of each instance in their columns, and a mask with one `Bool` per instance (the columns of the
# instances whose entry is `false` are left as they are). The methods here are for `Array`s: each
# follows the order of the operations of the function for one instance that it names, so that
# it gives its results bit for bit. The kernels for GPU arrays are in the GPU extension.

# `y` scaled by `beta`, as `mul!` scales its destination before it adds the product
@inline _scaled(y, beta) = isone(beta) ? y : (iszero(beta) ? zero(y) : y * beta)

"""
    batch_mul!(Y, rows::SparseRows, V, X, mask, alpha, beta)

`mul!(y, A, x, alpha, beta)` for the matrices of a batch with the pattern
`rows = sparse_rows(A)` of a CSC matrix `A`, with the nonzeros of instance `b` in column `b` of
`V`: for each instance `b` with `mask[b]`, column `b` of `Y` becomes
`beta * Y[:, b] + alpha * A_b * X[:, b]`.
"""
function batch_mul!(
        Y::AbstractMatrix, rows::SparseRows, V::AbstractMatrix, X::AbstractMatrix, mask, alpha::Number, beta::Number,
    )
    (; ptr, ind, nz) = rows
    @inbounds for b in axes(Y, 2)
        mask[b] || continue
        for i in 1:(length(ptr) - 1)
            acc = _scaled(Y[i, b], beta)
            for p in ptr[i]:(ptr[i + 1] - 1)
                acc += V[nz[p], b] * (X[ind[p], b] * alpha)
            end
            Y[i, b] = acc
        end
    end
    return Y
end

"""
    batch_adjoint_mul!(Y, rows::SparseRows, V, X, mask, alpha, beta)

`mul!(y, A', x, alpha, beta)` for the matrices of a batch with the pattern
`rows = sparse_rows(A')` of the adjoint of a CSC matrix `A`: as [`batch_mul!`](@ref), with the
rounding of the product with an adjoint, which adds up the entries of a row before it scales
their sum by `alpha`.
"""
function batch_adjoint_mul!(
        Y::AbstractMatrix{T}, rows::SparseRows, V::AbstractMatrix, X::AbstractMatrix, mask, alpha::Number, beta::Number,
    ) where {T}
    (; ptr, ind, nz) = rows
    @inbounds for b in axes(Y, 2)
        mask[b] || continue
        for i in 1:(length(ptr) - 1)
            acc = zero(T)
            for p in ptr[i]:(ptr[i + 1] - 1)
                acc += V[nz[p], b] * X[ind[p], b]
            end
            Y[i, b] = _scaled(Y[i, b], beta) + acc * alpha
        end
    end
    return Y
end

"""
    SymmetricRows(ptr, ind, nz, lo, hi, row)

The pattern of a symmetric matrix stored as the lower triangle of a CSC matrix, row by row, for
[`batch_symmetric_mul!`](@ref): the entries of row `i` to the left of the diagonal are
`ptr[i]:(ptr[i + 1] - 1)`, entry `p` in column `ind[p]` with its value at position `nz[p]` of
the nonzeros; the entries of column `i` from the diagonal down are the nonzeros `lo[i]:hi[i]`,
nonzero `j` in row `row[j]`.
"""
struct SymmetricRows{VI <: AbstractVector{<:Integer}}
    ptr::VI
    ind::VI
    nz::VI
    lo::VI
    hi::VI
    row::VI
end

"""
    symmetric_rows(A::AbstractSparseMatrix, like = nonzeros(A))

The [`SymmetricRows`](@ref) of `Symmetric(A, :L)` for the square CSC matrix `A`, whose entries
above the diagonal are not read. The index vectors are stored in arrays like `like`.
"""
function symmetric_rows(A::AbstractSparseMatrix, like = nonzeros(A))
    colptr, rowval = host_array(getcolptr(A)), host_array(rowvals(A))
    n = size(A, 2)
    # the entries of each column from the diagonal down, as the product with `Symmetric(A, :L)`
    # finds them: the rows of a column are sorted
    lo, hi = zeros(Int32, n), zeros(Int32, n)
    ptr = zeros(Int32, n + 1)
    for col in 1:n
        first_nz, last_nz = colptr[col], colptr[col + 1] - 1
        while first_nz <= last_nz && rowval[first_nz] < col
            first_nz += 1
        end
        lo[col], hi[col] = first_nz, last_nz
        for j in first_nz:last_nz
            rowval[j] == col || (ptr[rowval[j] + 1] += 1)
        end
    end
    ptr[1] = 1
    for i in 2:length(ptr)
        ptr[i] += ptr[i - 1]
    end
    count = ptr[end] - 1
    ind, nz, next = zeros(Int32, count), zeros(Int32, count), copy(ptr)
    for col in 1:n, j in lo[col]:hi[col]
        rowval[j] == col && continue
        p = next[rowval[j]]
        ind[p], nz[p] = col, j
        next[rowval[j]] = p + 1
    end
    return SymmetricRows(
        _like(like, ptr), _like(like, ind), _like(like, nz), _like(like, lo), _like(like, hi), _like(like, Int32.(rowval)),
    )
end

"""
    batch_symmetric_mul!(Y, rows::SymmetricRows, V, X, mask, alpha, beta)

`mul!(y, Symmetric(A, :L), x, alpha, beta)` for the matrices of a batch with the pattern
`rows = symmetric_rows(A)`: as [`batch_mul!`](@ref), for the symmetric matrices whose lower
triangles are stored. `Y` and `X` must not share memory.
"""
function batch_symmetric_mul!(
        Y::AbstractMatrix{T}, rows::SymmetricRows, V::AbstractMatrix, X::AbstractMatrix, mask, alpha::Number, beta::Number,
    ) where {T}
    (; ptr, ind, nz, lo, hi, row) = rows
    @inbounds for b in axes(Y, 2)
        mask[b] || continue
        for i in 1:(length(ptr) - 1)
            # the columns to the left of the diagonal add their entry of this row, then the
            # column of the diagonal adds the sum of its products
            acc = _scaled(Y[i, b], beta)
            for p in ptr[i]:(ptr[i + 1] - 1)
                acc += V[nz[p], b] * (X[ind[p], b] * alpha)
            end
            column = zero(T)
            for j in lo[i]:hi[i]
                column += V[j, b] * X[row[j], b]
            end
            Y[i, b] = acc + alpha * column
        end
    end
    return Y
end

"""
    CondensedMap(hess, diag, ptr, weight, left, right)

The terms of each nonzero of the condensed matrix `H + Σx + Jt * D * Jt'`, for
[`batch_condense!`](@ref): nonzero `i` is the sum of nonzero `hess[i]` of the Hessian and of
entry `diag[i]` of the primal diagonal (where they are not 0) and of the products
`ptr[i]:(ptr[i + 1] - 1)`, product `p` being `D[weight[p]] * Jt[left[p]] * Jt[right[p]]` on the
nonzeros of the transposed Jacobian.
"""
struct CondensedMap{VI <: AbstractVector{<:Integer}}
    hess::VI
    diag::VI
    ptr::VI
    weight::VI
    left::VI
    right::VI
end

"""
    condensed_map(n, dptr, hptr, jptr, like)

The [`CondensedMap`](@ref) of a condensed matrix with `n` nonzeros, from the maps of
[`build_condensed_aug_symbolic`](@ref). The terms of a nonzero are in the order in which
[`build_condensed_aug_coord!`](@ref) adds them. The index vectors are stored in arrays like
`like`.
"""
function condensed_map(n::Integer, dptr, hptr, jptr, like)
    dptr, hptr, jptr = host_array(dptr), host_array(hptr), host_array(jptr)
    hess, diag, ptr = zeros(Int32, n), zeros(Int32, n), zeros(Int32, n + 1)
    for (i, j) in hptr
        hess[i] == 0 || throw(ArgumentError("two entries of the Hessian for one nonzero of the condensed matrix"))
        hess[i] = j
    end
    for (i, j) in dptr
        diag[i] == 0 || throw(ArgumentError("two entries of the diagonal for one nonzero of the condensed matrix"))
        diag[i] = j
    end
    for (i, _) in jptr
        ptr[i + 1] += 1
    end
    ptr[1] = 1
    for i in 2:length(ptr)
        ptr[i] += ptr[i - 1]
    end
    weight, left, right = zeros(Int32, length(jptr)), zeros(Int32, length(jptr)), zeros(Int32, length(jptr))
    next = copy(ptr)
    for (i, (j, k, l)) in jptr
        p = next[i]
        weight[p], left[p], right[p] = j, k, l
        next[i] = p + 1
    end
    return CondensedMap(
        _like(like, hess), _like(like, diag), _like(like, ptr), _like(like, weight), _like(like, left), _like(like, right),
    )
end

"""
    batch_condense!(aug, map::CondensedMap, hess, pr_diag, jt, D, mask)

[`build_condensed_aug_coord!`](@ref) for the instances of a batch: for each instance `b` with
`mask[b]`, set column `b` of the nonzeros `aug` of the condensed matrices from column `b` of the
nonzeros `hess` of the Hessians, of the primal diagonals `pr_diag`, of the nonzeros `jt` of the
transposed Jacobians and of the weights `D` of the rows.
"""
function batch_condense!(
        aug::AbstractMatrix{T}, map::CondensedMap, hess::AbstractMatrix, pr_diag::AbstractMatrix, jt::AbstractMatrix,
        D::AbstractMatrix, mask,
    ) where {T}
    @inbounds for b in axes(aug, 2)
        mask[b] || continue
        for i in axes(aug, 1)
            acc = zero(T)
            h, d = map.hess[i], map.diag[i]
            h == 0 || (acc += hess[h, b])
            d == 0 || (acc += pr_diag[d, b])
            for p in map.ptr[i]:(map.ptr[i + 1] - 1)
                acc += D[map.weight[p], b] * jt[map.left[p], b] * jt[map.right[p], b]
            end
            aug[i, b] = acc
        end
    end
    return aug
end

"""
    batch_scaling_sweep!(dnew, d, colptr, rowval, absnz, mask)

`scaling_sweep!` of the scaled factorization for the instances of a batch: one sweep of
symmetric infinity-norm scaling of the matrices whose pattern with both triangles is
`colptr`, `rowval`, with the absolute values of the nonzeros of instance `b` in column `b` of
`absnz`, from the scalings `d` to `dnew`.
"""
function batch_scaling_sweep!(dnew::AbstractMatrix, d::AbstractMatrix, colptr, rowval, absnz::AbstractMatrix, mask)
    @inbounds for b in axes(dnew, 2)
        mask[b] || continue
        for j in axes(dnew, 1)
            r = zero(eltype(d))
            for k in colptr[j]:(colptr[j + 1] - 1)
                r = max(r, absnz[k, b] * d[rowval[k], b])
            end
            r *= d[j, b]
            dnew[j, b] = r > 0 ? d[j, b] / sqrt(r) : d[j, b]
        end
    end
    return dnew
end
