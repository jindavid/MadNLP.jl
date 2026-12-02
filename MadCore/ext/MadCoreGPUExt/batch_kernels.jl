# The kernels of MadCore's batch_kernels.jl for GPU arrays: the linear algebra of the instances
# of a batch. One kernel for all instances, without synchronization: each work item computes one
# row (or one nonzero) of one instance whose mask is set, with the operations of the method for
# `Array`s in their order. The matrices may be views of some rows of an array of the storage of
# a batch. The functions with an underscore take any arrays that have a KernelAbstractions
# backend, `Array`s included.

MadCore.batch_mul!(
    Y::AnyGPUMatrix, rows::MadCore.SparseRows, V::AbstractMatrix, X::AbstractMatrix, mask, alpha::Number, beta::Number,
) = _batch_mul_scaled!(Y, rows, V, X, mask, alpha, beta)

function _batch_mul_scaled!(Y, rows, V, X, mask, alpha, beta)
    T = eltype(Y)
    if length(rows.ptr) > 1 && size(Y, 2) > 0
        _batch_mul_scaled_kernel!(get_backend(Y))(
            Y, rows.ptr, rows.ind, rows.nz, V, X, mask, T(alpha), T(beta); ndrange = (length(rows.ptr) - 1, size(Y, 2)),
        )
    end
    return Y
end

@kernel function _batch_mul_scaled_kernel!(
        y, @Const(ptr), @Const(ind), @Const(nz), @Const(v), @Const(x), @Const(mask), @Const(alpha), @Const(beta),
    )
    i, b = @index(Global, NTuple)
    @inbounds if mask[b]
        acc = MadCore._scaled(y[i, b], beta)
        for p in ptr[i]:(ptr[i + 1] - 1)
            acc += v[nz[p], b] * (x[ind[p], b] * alpha)
        end
        y[i, b] = acc
    end
end

MadCore.batch_adjoint_mul!(
    Y::AnyGPUMatrix, rows::MadCore.SparseRows, V::AbstractMatrix, X::AbstractMatrix, mask, alpha::Number, beta::Number,
) = _batch_adjoint_mul!(Y, rows, V, X, mask, alpha, beta)

function _batch_adjoint_mul!(Y, rows, V, X, mask, alpha, beta)
    T = eltype(Y)
    if length(rows.ptr) > 1 && size(Y, 2) > 0
        _batch_adjoint_mul_kernel!(get_backend(Y))(
            Y, rows.ptr, rows.ind, rows.nz, V, X, mask, T(alpha), T(beta); ndrange = (length(rows.ptr) - 1, size(Y, 2)),
        )
    end
    return Y
end

@kernel function _batch_adjoint_mul_kernel!(
        y, @Const(ptr), @Const(ind), @Const(nz), @Const(v), @Const(x), @Const(mask), @Const(alpha), @Const(beta),
    )
    i, b = @index(Global, NTuple)
    @inbounds if mask[b]
        acc = zero(eltype(y))
        for p in ptr[i]:(ptr[i + 1] - 1)
            acc += v[nz[p], b] * x[ind[p], b]
        end
        y[i, b] = MadCore._scaled(y[i, b], beta) + acc * alpha
    end
end

MadCore.batch_symmetric_mul!(
    Y::AnyGPUMatrix, rows::MadCore.SymmetricRows, V::AbstractMatrix, X::AbstractMatrix, mask, alpha::Number, beta::Number,
) = _batch_symmetric_mul!(Y, rows, V, X, mask, alpha, beta)

function _batch_symmetric_mul!(Y, rows, V, X, mask, alpha, beta)
    T = eltype(Y)
    if length(rows.ptr) > 1 && size(Y, 2) > 0
        _batch_symmetric_mul_kernel!(get_backend(Y))(
            Y, rows.ptr, rows.ind, rows.nz, rows.lo, rows.hi, rows.row, V, X, mask, T(alpha), T(beta);
            ndrange = (length(rows.ptr) - 1, size(Y, 2)),
        )
    end
    return Y
end

@kernel function _batch_symmetric_mul_kernel!(
        y, @Const(ptr), @Const(ind), @Const(nz), @Const(lo), @Const(hi), @Const(row), @Const(v), @Const(x), @Const(mask),
        @Const(alpha), @Const(beta),
    )
    i, b = @index(Global, NTuple)
    @inbounds if mask[b]
        acc = MadCore._scaled(y[i, b], beta)
        for p in ptr[i]:(ptr[i + 1] - 1)
            acc += v[nz[p], b] * (x[ind[p], b] * alpha)
        end
        column = zero(eltype(y))
        for j in lo[i]:hi[i]
            column += v[j, b] * x[row[j], b]
        end
        y[i, b] = acc + alpha * column
    end
end

MadCore.batch_condense!(
    aug::AnyGPUMatrix, map::MadCore.CondensedMap, hess::AbstractMatrix, pr_diag::AbstractMatrix, jt::AbstractMatrix,
    D::AbstractMatrix, mask,
) = _batch_condense!(aug, map, hess, pr_diag, jt, D, mask)

function _batch_condense!(aug, map, hess, pr_diag, jt, D, mask)
    if size(aug, 1) > 0 && size(aug, 2) > 0
        _batch_condense_kernel!(get_backend(aug))(
            aug, map.hess, map.diag, map.ptr, map.weight, map.left, map.right, hess, pr_diag, jt, D, mask; ndrange = size(aug),
        )
    end
    return aug
end

# One work item per nonzero of the condensed matrix and instance: the sum of its terms.
@kernel function _batch_condense_kernel!(
        aug, @Const(map_hess), @Const(map_diag), @Const(ptr), @Const(weight), @Const(left), @Const(right), @Const(hess),
        @Const(pr_diag), @Const(jt), @Const(D), @Const(mask),
    )
    i, b = @index(Global, NTuple)
    @inbounds if mask[b]
        acc = zero(eltype(aug))
        h = map_hess[i]
        d = map_diag[i]
        if h != 0
            acc += hess[h, b]
        end
        if d != 0
            acc += pr_diag[d, b]
        end
        for p in ptr[i]:(ptr[i + 1] - 1)
            acc += D[weight[p], b] * jt[left[p], b] * jt[right[p], b]
        end
        aug[i, b] = acc
    end
end

MadCore.batch_scaling_sweep!(dnew::AnyGPUMatrix, d::AbstractMatrix, colptr, rowval, absnz::AbstractMatrix, mask) =
    _batch_scaling_sweep!(dnew, d, colptr, rowval, absnz, mask)

function _batch_scaling_sweep!(dnew, d, colptr, rowval, absnz, mask)
    if size(dnew, 1) > 0 && size(dnew, 2) > 0
        _batch_scaling_sweep_kernel!(get_backend(dnew))(dnew, d, colptr, rowval, absnz, mask; ndrange = size(dnew))
    end
    return dnew
end

# One work item per column of the pattern and instance. Unlike the sweep of one matrix, a column
# is not shared between work items: a long column holds up its work item only.
@kernel function _batch_scaling_sweep_kernel!(dnew, @Const(d), @Const(colptr), @Const(rowval), @Const(absnz), @Const(mask))
    j, b = @index(Global, NTuple)
    @inbounds if mask[b]
        r = zero(eltype(d))
        for k in colptr[j]:(colptr[j + 1] - 1)
            r = max(r, absnz[k, b] * d[rowval[k], b])
        end
        dj = d[j, b]
        r *= dj
        dnew[j, b] = r > 0 ? dj / sqrt(r) : dj
    end
end
