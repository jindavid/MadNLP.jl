######################################################
##### GPU wrappers for SparseCondensedKKTSystem  #####
######################################################

const GPUCondensedKKT{T} = MadCore.SparseCondensedKKTSystem{T, <:GPUValues{T}}

# GPU sparse functions dispatching on AbstractGPUVector / AbstractGPUArray. The
# sparse helpers of MadCore (transfer!, nzval, get_tril_to_full, _sym_length) are
# generic over the GPU sparse matrices; the backends only build their sparse
# matrix type (`_get_sparse_csc`).

#=
    MadCore.transfer! (COO to CSC): the accumulation into the CSC nonzeros
=#

# Scatter COO values into CSC nonzeros, accumulating duplicates (as the CPU `coo_to_csc_values!`:
# `nzval[map[k]] += V[k]`). The COO of the augmented KKT system has duplicate (i, i) entries
# (primal-dual diagonal and Hessian diagonal) that must be summed, so a non-accumulating
# scatter (`copyto!` into a view) would drop all but one of each group.
#
# Atomic-free and deterministic: the COO sources are grouped by destination CSC slot once
# (sort + getptr) and one thread sums each group with `_transfer_to_csc_kernel!`. Every slot has a
# source, since the pattern of the CSC is that of the COO.
# SparseKKTSystem has no `ext` to hold the grouping, so it is memoized for the lifetime of the
# CSC map.
#
# The cache must not keep the map alive: it is keyed by `objectid(cscmap)` (a GPU array cannot
# be a hash key, hashing it reads its elements, and an IdDict key is held strongly), so the dict
# references no array and the map's finalizer evicts the entry. A finalizer must not block on
# the lock, so when the lock is taken it re-registers itself and retries later.
const _TRANSFER_GROUPING = Dict{UInt, Any}()
const _TRANSFER_GROUPING_LOCK = ReentrantLock()

function _evict_grouping(m)
    if trylock(_TRANSFER_GROUPING_LOCK)
        try
            delete!(_TRANSFER_GROUPING, objectid(m))
        finally
            unlock(_TRANSFER_GROUPING_LOCK)
        end
    else
        finalizer(_evict_grouping, m)
    end
    return
end

function _csc_grouping(cscmap::AbstractVector)
    key = objectid(cscmap)
    lock(_TRANSFER_GROUPING_LOCK)
    try
        cached = get(_TRANSFER_GROUPING, key, nothing)
        cached === nothing || return cached
    finally
        unlock(_TRANSFER_GROUPING_LOCK)
    end
    zvals = similar(cscmap, Int, length(cscmap))
    copyto!(zvals, collect(1:length(cscmap)))
    ptr = map((s, k) -> (Int(s), k), cscmap, zvals)   # (destination CSC slot, COO source)
    length(ptr) > 0 && MadCore._sort_tuples!(ptr)     # group by destination slot
    ptrptr = MadCore.getptr(ptr; by = (a, b) -> a[1] != b[1])
    grouping = (ptr, ptrptr)
    lock(_TRANSFER_GROUPING_LOCK)
    try
        _TRANSFER_GROUPING[key] = grouping
    finally
        unlock(_TRANSFER_GROUPING_LOCK)
    end
    finalizer(_evict_grouping, cscmap)
    return grouping
end

MadCore.coo_to_csc_values!(nzval::AbstractGPUVector, V, cscmap) = _transfer_to_csc!(nzval, V, _csc_grouping(cscmap)...)
@noinline function _transfer_to_csc!(nzval, V, ptr, ptrptr, M = Base.OneTo(1))
    (isempty(M) || length(ptrptr) <= 1) && return nzval
    ndrange = (length(ptrptr) - 1, length(M))
    _transfer_to_csc_kernel!(get_backend(nzval))(nzval, ptr, ptrptr, V, device_columns(M, nzval); ndrange)
    return nzval
end

#=
    The operations of the KKT systems on their bounds, for one instance and for a batch: one kernel
    each, over the primal rows or over all rows. A primal row finds its lower and its upper bound by
    their positions `lb` and `ub` in `ind_lb` and `ind_ub`, or 0.
=#

const GPUSparseKKT{T} = Union{MadCore.SparseKKTSystem{T, <:GPUValues{T}}, MadCore.SparseCondensedKKTSystem{T, <:GPUValues{T}}}
const GPUKKTVector{T} = MadCore.AbstractKKTVector{T, <:GPUValues{T}}

struct _BoundRows{VI}
    lb::VI
    ub::VI
end
Adapt.adapt_structure(to, r::_BoundRows) = _BoundRows(adapt(to, r.lb), adapt(to, r.ub))
function _bound_rows(n, ind_lb, ind_ub)
    function positions(ind)
        p = fill!(similar(ind, Int32, n), 0)
        p[ind] .= 1:length(ind)
        return p
    end
    return _BoundRows(positions(ind_lb), positions(ind_ub))
end
MadCore.kernel_rows(like::AbstractGPUVector, ind_lb, ind_ub, hess, jac) = (; bounds = _bound_rows(length(like), ind_lb, ind_ub))

# the numbers of rows of the blocks of a KKT vector: primal, dual, lower bounds, upper bounds
_block_sizes(w) = (size(MadCore.primal(w), 1), size(MadCore.dual(w), 1), size(MadCore.dual_lb(w), 1), size(MadCore.dual_ub(w), 1))

# pr_diag = reg - l_lower / l_diag - u_lower / u_diag on the bound rows
function MadCore.set_aug_diagonal!(kkt::GPUSparseKKT, M::Union{MadCore.Mask, Base.OneTo} = Base.OneTo(1))
    isempty(M) && return
    P = _data_of(kkt.pr_diag)
    _set_aug_diagonal_kernel!(get_backend(P))(
        P, map(_data_of, (kkt.reg, kkt.l_lower, kkt.u_lower, kkt.l_diag, kkt.u_diag))..., kkt.rows.bounds, device_columns(M, P);
        ndrange = (size(P, 1), length(M)),
    )
    return
end
@kernel function _set_aug_diagonal_kernel!(P, @Const(reg), @Const(l_lower), @Const(u_lower), @Const(l_diag), @Const(u_diag), rows, @Const(columns))
    i, c = @index(Global, NTuple)
    @inbounds let b = columns[c]
        v = reg[i, b]
        j, k = rows.lb[i], rows.ub[i]
        j > 0 && (v = v - l_lower[j, b] / l_diag[j, b])
        k > 0 && (v = v - u_lower[k, b] / u_diag[k, b])
        P[i, b] = v
    end
end

# from the iterate: a primal row sets its regularization, the entries of its bounds, then its diagonal;
# a dual row its regularization
function MadCore.set_aug_diagonal!(
        kkt::GPUSparseKKT{T}, reg, du, x_lr, xl_r, x_ur, xu_r, zl_r, zu_r, M::Union{MadCore.Mask, Base.OneTo} = Base.OneTo(1),
    ) where {T}
    isempty(M) && return
    P = _data_of(kkt.pr_diag)
    n, m = size(P, 1), size(kkt.du_diag, 1)
    _aug_diagonal_kernel!(get_backend(P))(
        P, map(_data_of, (kkt.reg, kkt.du_diag, kkt.l_diag, kkt.u_diag, kkt.l_lower, kkt.u_lower, x_lr, xl_r, x_ur, xu_r, zl_r, zu_r))...,
        T(reg), T(du), kkt.rows.bounds, n, m, device_columns(M, P); ndrange = (max(n, m), length(M)),
    )
    return
end
@kernel function _aug_diagonal_kernel!(
        P, reg, du_diag, l_diag, u_diag, l_lower, u_lower, @Const(x_lr), @Const(xl_r), @Const(x_ur), @Const(xu_r), @Const(zl_r), @Const(zu_r),
        r, d, rows, n, m, @Const(columns),
    )
    i, c = @index(Global, NTuple)
    @inbounds let b = columns[c]
        if i <= n
            reg[i, b] = r
            v = r
            j, k = rows.lb[i], rows.ub[i]
            if j > 0
                ld, ll = xl_r[j, b] - x_lr[j, b], zl_r[j, b]
                l_diag[j, b], l_lower[j, b] = ld, ll
                v = v - ll / ld
            end
            if k > 0
                ud, ul = x_ur[k, b] - xu_r[k, b], zu_r[k, b]
                u_diag[k, b], u_lower[k, b] = ud, ul
                v = v - ul / ud
            end
            P[i, b] = v
        end
        i <= m && (du_diag[i, b] = d)
    end
end

function MadCore.reduce_rhs!(kkt::GPUSparseKKT, w::GPUKKTVector, M = Base.OneTo(1))
    isempty(M) && return
    W = _data_of(MadCore.full(w))
    n, m, nlb, _ = _block_sizes(w)
    _reduce_rhs_kernel!(get_backend(W))(
        W, _data_of(kkt.l_diag), _data_of(kkt.u_diag), kkt.rows.bounds, n, m, nlb, device_columns(M, W); ndrange = (n, length(M)),
    )
    return
end
@kernel function _reduce_rhs_kernel!(W, @Const(l_diag), @Const(u_diag), rows, n, m, nlb, @Const(columns))
    i, c = @index(Global, NTuple)
    @inbounds let b = columns[c]
        v = W[i, b]
        j, k = rows.lb[i], rows.ub[i]
        j > 0 && (v = v - W[n + m + j, b] / l_diag[j, b])
        k > 0 && (v = v - W[n + m + nlb + k, b] / u_diag[k, b])
        W[i, b] = v
    end
end

# on the rows of the multipliers of the bounds
function MadCore.finish_aug_solve!(kkt::GPUSparseKKT, w::GPUKKTVector, M = Base.OneTo(1))
    isempty(M) && return
    W = _data_of(MadCore.full(w))
    n, m, nlb, nub = _block_sizes(w)
    nlb + nub == 0 && return
    _finish_aug_solve_kernel!(get_backend(W))(
        W, map(_data_of, (kkt.l_lower, kkt.u_lower, kkt.l_diag, kkt.u_diag))..., kkt.ind_lb, kkt.ind_ub, n, m, nlb, device_columns(M, W);
        ndrange = (nlb + nub, length(M)),
    )
    return
end
@kernel function _finish_aug_solve_kernel!(W, @Const(l_lower), @Const(u_lower), @Const(l_diag), @Const(u_diag), @Const(ind_lb), @Const(ind_ub), n, m, nlb, @Const(columns))
    r, c = @index(Global, NTuple)
    @inbounds let b = columns[c]
        if r <= nlb
            i = n + m + r
            W[i, b] = (-W[i, b] + l_lower[r, b] * W[ind_lb[r], b]) / l_diag[r, b]
        else
            k = r - nlb
            i = n + m + nlb + k
            W[i, b] = (W[i, b] - u_lower[k, b] * W[ind_ub[k], b]) / u_diag[k, b]
        end
    end
end

# kktmul! for the KKT system `kkt`: its primal rows, with the terms of their bounds, its dual rows, and
# the rows of the multipliers of the bounds
function _kktmul!(w::GPUKKTVector{T}, kkt, x, alpha, beta, M = Base.OneTo(1)) where {T}
    isempty(M) && return w
    W, X = _data_of(MadCore.full(w)), _data_of(MadCore.full(x))
    n, m, nlb, _ = _block_sizes(w)
    _kktmul_kernel!(get_backend(W))(
        W, X, map(_data_of, (kkt.reg, kkt.du_diag, kkt.l_lower, kkt.u_lower, kkt.l_diag, kkt.u_diag))...,
        kkt.ind_lb, kkt.ind_ub, kkt.rows.bounds, n, m, nlb, T(alpha), T(beta), device_columns(M, W); ndrange = (size(W, 1), length(M)),
    )
    return w
end
@kernel function _kktmul_kernel!(
        W, @Const(X), @Const(reg), @Const(du), @Const(l_lower), @Const(u_lower), @Const(l_diag), @Const(u_diag),
        @Const(ind_lb), @Const(ind_ub), rows, n, m, nlb, alpha, beta, @Const(columns),
    )
    i, c = @index(Global, NTuple)
    @inbounds let b = columns[c]
        if i <= n
            v = W[i, b] + alpha * reg[i, b] * X[i, b]
            j, k = rows.lb[i], rows.ub[i]
            j > 0 && (v = v - alpha * X[n + m + j, b])
            k > 0 && (v = v + alpha * X[n + m + nlb + k, b])
            W[i, b] = v
        elseif i <= n + m
            W[i, b] = W[i, b] + alpha * du[i - n, b] * X[i, b]
        elseif i <= n + m + nlb
            j = i - n - m
            W[i, b] = beta * W[i, b] + alpha * (X[ind_lb[j], b] * l_lower[j, b] - X[i, b] * l_diag[j, b])
        else
            k = i - n - m - nlb
            W[i, b] = beta * W[i, b] + alpha * (X[ind_ub[k], b] * u_lower[k, b] + X[i, b] * u_diag[k, b])
        end
    end
end

#=
    MadCore.mul! with SparseCondensedKKTSystem + GPU
=#

function MadCore.mul!(
        w::MadCore.AbstractKKTVector{T, VT},
        kkt::MadCore.SparseCondensedKKTSystem,
        x::MadCore.AbstractKKTVector,
        alpha = one(T),
        beta = zero(T),
    ) where {T, VT <: AbstractGPUVector{T}}
    n = size(kkt.hess_com, 1)
    m = size(kkt.jt_csc, 2)
    ns = length(kkt.ind_ineq)

    # Decompose results
    xx = view(MadCore.full(x), 1:n)
    xs = view(MadCore.full(x), (n + 1):(n + ns))
    xz = view(MadCore.full(x), (n + ns + 1):(n + ns + m))

    # Decompose buffers
    wx = view(MadCore.full(w), 1:n)
    ws = view(MadCore.full(w), (n + 1):(n + ns))
    wz = view(MadCore.full(w), (n + ns + 1):(n + ns + m))

    MadCore.mul!(wx, MadCore.hess_op(kkt), xx, alpha, beta)
    MadCore.mul!(wx, MadCore.hess_op(kkt, 'T'), xx, alpha, one(T))
    MadCore.mul!(wx, MadCore.jac_op(kkt, 'T'), xz, alpha, one(T))
    if !isempty(kkt.ext.diag_map_to)
        backend = get_backend(MadCore.full(w))
        _diag_operation_kernel!(backend)(
            wx,
            kkt.hess_com.nzVal,
            xx,
            alpha,
            kkt.ext.diag_map_to,
            kkt.ext.diag_map_fr;
            ndrange = length(kkt.ext.diag_map_to),
        )
    end

    MadCore.mul!(wz, MadCore.jac_op(kkt), xx, alpha, beta)
    ws .= beta .* ws .- alpha .* @inbounds(view(xz, kkt.ind_ineq))
    @inbounds(view(wz, kkt.ind_ineq)) .-= alpha .* xs
    return _kktmul!(w, kkt, x, alpha, beta)
end

#=
    MadCore.mul! with SparseKKTSystem + GPU

    The core method applies Symmetric(hess_com, :L), which cuSPARSE does not
    support (CUSPARSE_STATUS_NOT_SUPPORTED). Do the symmetric product as
    L*x + Lᵀ*x minus the double-counted diagonal, as in the condensed path.
=#
function MadCore.mul!(
        w::MadCore.AbstractKKTVector{T, VT},
        kkt::MadCore.SparseKKTSystem{T, VT, MT, QN},
        x::MadCore.AbstractKKTVector,
        alpha = one(T),
        beta = zero(T),
    ) where {T, VT <: AbstractGPUVector{T}, MT, QN <: MadCore.ExactHessian}
    n = size(kkt.hess_com, 1)
    wx = MadCore.primal(w)
    xx = MadCore.primal(x)
    wz = MadCore.dual(w)
    xz = MadCore.dual(x)

    # symmetric Hessian block: Symmetric(hess_com, :L) * xx
    MadCore.mul!(wx, MadCore.hess_op(kkt), xx, alpha, beta)
    MadCore.mul!(wx, MadCore.hess_op(kkt, 'T'), xx, alpha, one(T))
    backend = get_backend(wx)
    _sub_tril_diag_kernel!(backend)(
        wx,
        kkt.hess_com.colPtr,
        kkt.hess_com.rowVal,
        kkt.hess_com.nzVal,
        xx,
        alpha;
        ndrange = n,
    )

    # Jacobian coupling
    MadCore.mul!(wx, kkt.jac_com', xz, alpha, one(T))
    MadCore.mul!(wz, kkt.jac_com, xx, alpha, beta)

    return _kktmul!(w, kkt, x, alpha, beta)
end

function MadCore.mul_hess_blk!(
        wx::VT,
        kkt::MadCore.SparseCondensedKKTSystem,
        t,
    ) where {T, VT <: AbstractGPUVector{T}}
    n = size(kkt.hess_com, 1)
    wxx = @view(wx[1:n])
    tx = @view(t[1:n])

    MadCore.mul!(wxx, kkt.hess_com, tx, one(T), zero(T))
    MadCore.mul!(wxx, kkt.hess_com', tx, one(T), one(T))
    if !isempty(kkt.ext.diag_map_to)
        backend = get_backend(wx)
        _diag_operation_kernel!(backend)(
            wxx,
            kkt.hess_com.nzVal,
            tx,
            one(T),
            kkt.ext.diag_map_to,
            kkt.ext.diag_map_fr;
            ndrange = length(kkt.ext.diag_map_to),
        )
    end

    fill!(@view(wx[(n + 1):end]), 0)
    wx .+= t .* kkt.pr_diag
    return
end

# SparseKKTSystem has no `ext`; subtract the double-counted diagonal directly
# from the tril CSC (see the GPU mul! above).
function MadCore.mul_hess_blk!(
        wx::VT,
        kkt::MadCore.SparseKKTSystem,
        t,
    ) where {T, VT <: AbstractGPUVector{T}}
    n = size(kkt.hess_com, 1)
    wxx = @view(wx[1:n])
    tx = @view(t[1:n])

    MadCore.mul!(wxx, kkt.hess_com, tx, one(T), zero(T))
    MadCore.mul!(wxx, kkt.hess_com', tx, one(T), one(T))
    backend = get_backend(wx)
    _sub_tril_diag_kernel!(backend)(
        wxx,
        kkt.hess_com.colPtr,
        kkt.hess_com.rowVal,
        kkt.hess_com.nzVal,
        tx,
        one(T);
        ndrange = n,
    )

    fill!(@view(wx[(n + 1):end]), 0)
    wx .+= t .* kkt.pr_diag
    return
end

#=
    get_sparse_condensed_ext
=#

function MadCore.get_sparse_condensed_ext(
        ::Type{VT},
        hess_com,
        jptr,
        jt_map,
        hess_map,
    ) where {T, VT <: AbstractGPUVector{T}}
    zvals = adapt(get_backend(hess_map), collect(1:length(hess_map)))
    hess_com_ptr = map((i, j) -> (i, j), hess_map, zvals)
    if length(hess_com_ptr) > 0 # otherwise error is thrown
        MadCore._sort_tuples!(hess_com_ptr)
    end

    jvals = adapt(get_backend(jt_map), collect(1:length(jt_map)))
    jt_csc_ptr = map((i, j) -> (i, j), jt_map, jvals)
    if length(jt_csc_ptr) > 0 # otherwise error is thrown
        MadCore._sort_tuples!(jt_csc_ptr)
    end

    by = (i, j) -> i[1] != j[1]
    jptrptr = MadCore.getptr(jptr, by = by)
    hess_com_ptrptr = MadCore.getptr(hess_com_ptr, by = by)
    jt_csc_ptrptr = MadCore.getptr(jt_csc_ptr, by = by)

    diag_map_to, diag_map_fr = get_diagonal_mapping(getcolptr(hess_com), rowvals(hess_com))

    return (
        jptrptr = jptrptr,
        hess_com_ptr = hess_com_ptr,
        hess_com_ptrptr = hess_com_ptrptr,
        jt_csc_ptr = jt_csc_ptr,
        jt_csc_ptrptr = jt_csc_ptrptr,
        diag_map_to = diag_map_to,
        diag_map_fr = diag_map_fr,
    )
end

#=
    get_diagonal_mapping
=#

function get_diagonal_mapping(colptr, rowval)
    nnz = length(rowval)
    if nnz == 0
        return similar(colptr, 0), similar(colptr, 0)
    end
    # `similar` + `map!` keeps the mask concretely typed: `map` over the two views is only
    # inferred as an abstract GPU array, and code compiled for abstract arrays here is
    # invalidated whenever a package adds a `getindex` method.
    mask = similar(colptr, Bool, length(colptr) - 1)
    map!(
        (x, y) -> ((x <= nnz) && (x != y)),
        mask,
        @view(colptr[1:(end - 1)]),
        @view(colptr[2:end])
    )
    # `findall` is not inferred to a concrete array type either; assert the vector type
    # it returns.
    IV = typeof(similar(colptr, Int, 0))
    inds1 = findall(mask)::IV
    if length(inds1) == 0
        return similar(rowval, 0), similar(colptr, 0)
    end
    ptrs = colptr[inds1]
    rows = rowval[ptrs]
    inds2 = findall(inds1 .== rows)::IV
    if length(inds2) == 0
        return similar(rows, 0), similar(ptrs, 0)
    end

    return rows[inds2], ptrs[inds2]
end

#=
    MadCore._first_and_last_col
=#

function MadCore._first_and_last_col(sym2::AbstractGPUVector, ptr2)
    @allowscalar begin
        first = sym2[1][2]
        last = sym2[ptr2[end]][2]
    end
    return (first, last)
end

#=
    MadCore._set_colptr!
=#

function MadCore._set_colptr!(colptr::AbstractGPUVector, ptr2, sym2, guide)
    if length(ptr2) > 1 # otherwise error is thrown
        backend = get_backend(colptr)
        _set_colptr_kernel!(backend)(
            colptr,
            sym2,
            ptr2,
            guide;
            ndrange = length(ptr2) - 1,
        )
    end
    return
end

#=
    MadCore.tril_to_full! (dense GPU matrix version)
=#

function MadCore.tril_to_full!(dense::AbstractGPUMatrix{T}) where {T}
    backend = get_backend(dense)
    _tril_to_full_kernel!(backend)(dense; ndrange = size(dense))
    return
end

#=
    MadCore.force_lower_triangular!
=#

function MadCore.force_lower_triangular!(I::AbstractGPUVector{T}, J) where {T}
    if !isempty(I)
        backend = get_backend(I)
        _force_lower_triangular_kernel!(backend)(I, J; ndrange = length(I))
    end
    return
end

#=
    MadCore.update_con_scale_sparse!
=#

MadCore.update_con_scale_sparse!(con_scale::AbstractGPUVector, jac_I, jac_buffer) =
    _update_con_scale_sparse!(con_scale, jac_I, jac_buffer, Base.OneTo(1))
foreach_column(::typeof(MadCore.update_con_scale_sparse!), M, con_scale::GPUBatch, jac_I, jac_buffer) =
    _update_con_scale_sparse!(con_scale.data, jac_I, _data_of(jac_buffer), M)
function _update_con_scale_sparse!(con_scale, jac_I, jac_buffer, M)
    ind_jac = adapt(get_backend(jac_I), collect(1:length(jac_I)))
    inds = map((i, j) -> (i, j), jac_I, ind_jac)
    !isempty(inds) && MadCore._sort_tuples!(inds)
    ptr = MadCore.getptr(inds; by = ((x1, x2), (y1, y2)) -> x1 != y1)
    if length(ptr) > 1
        backend = get_backend(con_scale)
        _set_con_scale_sparse_kernel!(backend)(
            con_scale,
            ptr,
            inds,
            jac_buffer,
            device_columns(M, con_scale);
            ndrange = (length(ptr) - 1, length(M)),
        )
    end
    return
end

#=
    MadCore.coo_to_csc
=#

function MadCore.coo_to_csc(
        coo::MadCore.SparseMatrixCOO{T, I, VT, VI},
    ) where {T, I, VT <: AbstractGPUArray, VI <: AbstractGPUArray}
    zvals = adapt(get_backend(coo.I), collect(1:length(coo.I)))
    coord = map((i, j, k) -> ((i, j), k), coo.I, coo.J, zvals)
    if length(coord) > 0
        MadCore._sort_tuples!(coord, lt = (((i, j), k), ((n, m), l)) -> (j, i) < (m, n))
    end

    mapptr = MadCore.getptr(coord; by = ((x1, x2), (y1, y2)) -> x1 != y1)

    colptr = similar(coo.I, size(coo, 2) + 1)

    coord_csc = coord[@view(mapptr[1:(end - 1)])]

    backend = get_backend(coo.I)
    if length(coord_csc) > 0
        _set_coo_to_colptr_kernel!(backend)(
            colptr,
            coord_csc,
            ndrange = length(coord_csc),
        )
    else
        fill!(colptr, one(Int))
    end

    rowval = map(x -> x[1][1], coord_csc)
    nzval = similar(rowval, T)

    csc = MadCore._get_sparse_csc(size(coo), colptr, rowval, nzval)

    cscmap = similar(coo.I, Int)
    if length(mapptr) > 1
        _set_coo_to_csc_map_kernel!(backend)(
            cscmap,
            mapptr,
            coord,
            ndrange = length(mapptr) - 1,
        )
    end

    return csc, cscmap
end

#=
    MadCore.build_condensed_aug_coord!
=#

# the condensed block into `aug` from the Jacobian columns `Jt` and the diagonal `D`
MadCore.build_condensed_aug_coord!(kkt::GPUCondensedKKT, M) =
    MadCore.build_condensed_aug_coord!(kkt, kkt.aug_com, kkt.jt_csc, kkt.diag_buffer, M)
function MadCore.build_condensed_aug_coord!(
        kkt::MadCore.AbstractCondensedKKTSystem{T, VT}, aug, Jt, D, M = Base.OneTo(1),
    ) where {T, VT <: GPUValues{T}}
    isempty(M) && return
    nzval = nonzeros(aug)
    @masked M nzval .= zero(T)
    backend, columns = get_backend(nzval), device_columns(M, nzval)
    if length(kkt.hptr) > 0
        _transfer_hessian_kernel!(backend)(
            nzval,
            kkt.hptr,
            nonzeros(kkt.hess_com),
            columns;
            ndrange = (length(kkt.hptr), length(M)),
        )
    end
    if length(kkt.dptr) > 0
        _transfer_hessian_kernel!(backend)(
            nzval,
            kkt.dptr,
            _data_of(kkt.pr_diag),
            columns;
            ndrange = (length(kkt.dptr), length(M)),
        )
    end
    if length(kkt.ext.jptrptr) > 1 # otherwise error is thrown
        _transfer_jtsj_kernel!(backend)(
            nzval,
            kkt.jptr,
            kkt.ext.jptrptr,
            nonzeros(Jt),
            _data_of(D),
            columns;
            ndrange = (length(kkt.ext.jptrptr) - 1, length(M)),
        )
    end
    return
end

#=
    MadCore.compress_hessian!
=#

function MadCore.compress_hessian!(kkt::GPUCondensedKKT, M = Base.OneTo(1))
    _transfer_to_csc!(nonzeros(kkt.hess_com), _data_of(kkt.hess_raw.V), kkt.ext.hess_com_ptr, kkt.ext.hess_com_ptrptr, M)
    return
end

#=
    MadCore.compress_jacobian!
=#

function MadCore.compress_jacobian!(kkt::GPUCondensedKKT, M = Base.OneTo(1))
    _transfer_to_csc!(nonzeros(kkt.jt_csc), _data_of(kkt.jt_coo.V), kkt.ext.jt_csc_ptr, kkt.ext.jt_csc_ptrptr, M)
    return
end

#=
    MadCore._build_condensed_aug_symbolic_hess
=#

function MadCore._build_condensed_aug_symbolic_hess(
        H,
        sym,
        sym2::AbstractGPUVector,
    )
    if size(H, 2) > 0
        backend = get_backend(sym2)
        _build_condensed_aug_symbolic_hess_kernel!(backend)(
            sym,
            sym2,
            H.colPtr,
            H.rowVal;
            ndrange = size(H, 2),
        )
    end
    return
end

#=
    MadCore._build_condensed_aug_symbolic_jt
=#

function MadCore._build_condensed_aug_symbolic_jt(
        Jt,
        sym,
        sym2::AbstractGPUVector,
    )
    if size(Jt, 2) > 0
        _offsets = map(
            (i, j) -> div((j - i)^2 + (j - i), 2),
            @view(Jt.colPtr[1:(end - 1)]),
            @view(Jt.colPtr[2:end])
        )
        offsets = cumsum(_offsets)
        backend = get_backend(sym2)
        _build_condensed_aug_symbolic_jt_kernel!(backend)(
            sym,
            sym2,
            Jt.colPtr,
            Jt.rowVal,
            offsets;
            ndrange = size(Jt, 2),
        )
    end
    return
end

#=
    MadCore._build_scale_augmented_system_coo!
=#

function MadCore._build_scale_augmented_system_coo!(dest, src, scaling::AbstractGPUArray, n, m)
    backend = get_backend(scaling)
    _scale_augmented_system_coo_kernel!(backend)(
        dest.V,
        src.I,
        src.J,
        src.V,
        scaling,
        n,
        m;
        ndrange = nnz(src),
    )
    return
end

#=
    Batches of sparse KKT systems

The products of the KKT systems of several instances, each in one kernel on the matrices of their
values. A product with a sparse matrix runs by rows of its pattern (`_SparseRows`), one work item per
row and instance. One instance takes the products of the sparse library of the backend (`hess_op` and
`jac_op`), which divides long rows: with a dense row of 10^4 entries, these kernels take 25 to 40 times
as long (H200).
=#
const GPUBatchKKTVector{T} = MadCore.AbstractKKTVector{T, <:GPUBatch{T}}
const GPUBatchSparseKKT{T} = MadCore.SparseKKTSystem{T, <:GPUBatch{T}}
const GPUBatchCondensedKKT{T} = MadCore.SparseCondensedKKTSystem{T, <:GPUBatch{T}}

_transfer!(dest::MadCore.BatchCSC, src, map, M) = _transfer_to_csc!(nonzeros(dest), src.V.data, _csc_grouping(map)..., M)

MadCore.build_kkt!(kkt::GPUBatchSparseKKT, M) = _transfer!(kkt.aug_com, kkt.aug_raw, kkt.aug_csc_map, M)
function MadCore.compress_jacobian!(kkt::GPUBatchSparseKKT{T}, M) where {T}
    ns, nj = length(kkt.ind_ineq), size(kkt.jac, 1)
    @masked M MadCore._rows(kkt.jac, (nj - ns + 1):nj) .= -one(T)
    return _transfer!(kkt.jac_com, kkt.jac_raw, kkt.jac_csc_map, M)
end
MadCore.compress_hessian!(kkt::GPUBatchSparseKKT, M) = _transfer!(kkt.hess_com, kkt.hess_raw, kkt.hess_csc_map, M)

# The pattern of a sparse matrix by rows: the entries of row `i` are `ptr[i]:(ptr[i + 1] - 1)`,
# entry `p` in column `ind[p]` with its value at position `nz[p]` of the nonzeros. For a
# symmetric matrix stored as its lower triangle, `ptr`, `ind`, `nz` are the entries left of the
# diagonal of each row, and `lo[i]:hi[i]` the nonzeros of column `i` from the diagonal down,
# nonzero `j` in row `row[j]`.
struct _SparseRows{VI}
    ptr::VI
    ind::VI
    nz::VI
    lo::VI
    hi::VI
    row::VI
end
Adapt.adapt_structure(to, r::_SparseRows) =
    _SparseRows(adapt(to, r.ptr), adapt(to, r.ind), adapt(to, r.nz), adapt(to, r.lo), adapt(to, r.hi), adapt(to, r.row))

# The rows of the CSC matrix `A` (`which = :rows`), of its transpose (`:transpose`), or of the symmetric
# matrix of its lower triangle (`:symmetric`)
function _sparse_rows(A, which::Symbol)
    colptr, rowval = Vector{Int32}(Array(getcolptr(A))), Vector{Int32}(Array(rowvals(A)))
    m, n = size(A)
    like(v) = copyto!(similar(getcolptr(A), Int32, length(v)), v)
    none = Int32[]
    if which === :transpose
        return _SparseRows(like(colptr), like(rowval), like(collect(Int32, 1:length(rowval))), like(none), like(none), like(none))
    end
    lo, hi = zeros(Int32, which === :symmetric ? n : 0), zeros(Int32, which === :symmetric ? n : 0)
    ptr = zeros(Int32, m + 1)
    for col in 1:n, j in colptr[col]:(colptr[col + 1] - 1)
        (which === :symmetric && rowval[j] <= col) || (ptr[rowval[j] + 1] += 1)
    end
    if which === :symmetric
        for col in 1:n
            first_nz = colptr[col]
            while first_nz < colptr[col + 1] && rowval[first_nz] < col
                first_nz += 1
            end
            lo[col], hi[col] = first_nz, colptr[col + 1] - 1
        end
    end
    ptr[1] = 1
    for i in 2:length(ptr)
        ptr[i] += ptr[i - 1]
    end
    ind, nz, next = zeros(Int32, ptr[end] - 1), zeros(Int32, ptr[end] - 1), copy(ptr)
    for col in 1:n, j in colptr[col]:(colptr[col + 1] - 1)
        which === :symmetric && rowval[j] <= col && continue
        p = next[rowval[j]]
        ind[p], nz[p] = col, j
        next[rowval[j]] = p + 1
    end
    return _SparseRows(like(ptr), like(ind), like(nz), like(lo), like(hi), like(rowval))
end

# The maps of a batch: the bounds of the primal rows, and the rows of the Hessian, of the matrix `jac`
# (the Jacobian, or its transpose in the condensed system) and of its transpose
MadCore.kernel_rows(like::GPUBatch, ind_lb, ind_ub, hess, jac) = (;
    bounds = _bound_rows(size(like, 1), ind_lb, ind_ub),
    hess = _sparse_rows(hess, :symmetric), jac = _sparse_rows(jac, :rows), jac_t = _sparse_rows(jac, :transpose),
)

# `y` scaled by `beta`, as `mul!` scales its destination before it adds the product
@inline _scaled(y, beta) = isone(beta) ? y : (iszero(beta) ? zero(y) : y * beta)

# Y = beta Y + alpha A X for the columns of the mask `M`, the matrices `A` of the instances with
# the pattern `rows` and their values in the columns of `V`
@noinline function _batch_mul!(Y, rows::_SparseRows, V, X, M, alpha, beta)
    T = eltype(Y)
    (isempty(Y) || isempty(M)) && return Y
    _batch_mul_kernel!(get_backend(Y))(
        Y, rows.ptr, rows.ind, rows.nz, rows.lo, rows.hi, rows.row, V, X, device_columns(M, Y), T(alpha), T(beta); ndrange = (size(Y, 1), length(M)),
    )
    return Y
end
@kernel function _batch_mul_kernel!(
        y, @Const(ptr), @Const(ind), @Const(nz), @Const(lo), @Const(hi), @Const(row), @Const(v), @Const(x), @Const(columns), alpha, beta,
    )
    i, c = @index(Global, NTuple)
    @inbounds let b = columns[c]
        acc = zero(eltype(y))
        for p in ptr[i]:(ptr[i + 1] - 1)
            acc += v[nz[p], b] * x[ind[p], b]
        end
        # the column of a symmetric matrix from the diagonal down
        if i <= length(lo)
            for j in lo[i]:hi[i]
                acc += v[j, b] * x[row[j], b]
            end
        end
        y[i, b] = _scaled(y[i, b], beta) + alpha * acc
    end
end

function MadCore.mul!(w::GPUBatchKKTVector{T}, kkt::GPUBatchSparseKKT{T}, x::GPUBatchKKTVector{T}, alpha, beta, M) where {T}
    hv, jv = nonzeros(kkt.hess_com), nonzeros(kkt.jac_com)
    wx, xx, wz, xz = MadCore.primal(w).data, MadCore.primal(x).data, MadCore.dual(w).data, MadCore.dual(x).data
    _batch_mul!(wx, kkt.rows.hess, hv, xx, M, alpha, beta)
    _batch_mul!(wx, kkt.rows.jac_t, jv, xz, M, alpha, one(T))
    _batch_mul!(wz, kkt.rows.jac, jv, xx, M, alpha, beta)
    return _kktmul!(w, kkt, x, alpha, beta, M)
end

function MadCore.mul!(w::GPUBatchKKTVector{T}, kkt::GPUBatchCondensedKKT{T}, x::GPUBatchKKTVector{T}, alpha, beta, M) where {T}
    n, m, ns = size(kkt.hess_com, 1), size(kkt.jt_csc, 2), length(kkt.ind_ineq)
    X, W = MadCore.full(x).data, MadCore.full(w).data
    xx, xs, xz = MadCore._rows(X, 1:n), MadCore._rows(X, (n + 1):(n + ns)), MadCore._rows(X, (n + ns + 1):(n + ns + m))
    wx, ws, wz = MadCore._rows(W, 1:n), MadCore._rows(W, (n + 1):(n + ns)), MadCore._rows(W, (n + ns + 1):(n + ns + m))
    hv, jv = nonzeros(kkt.hess_com), nonzeros(kkt.jt_csc)
    _batch_mul!(wx, kkt.rows.hess, hv, xx, M, alpha, beta)
    _batch_mul!(wx, kkt.rows.jac, jv, xz, M, alpha, one(T))
    _batch_mul!(wz, kkt.rows.jac_t, jv, xx, M, alpha, beta)
    @masked M begin
        ws .= beta .* ws .- alpha .* MadCore._rows(xz, kkt.ind_ineq)
        MadCore._rows(wz, kkt.ind_ineq) .-= alpha .* xs
    end
    return _kktmul!(w, kkt, x, alpha, beta, M)
end

function MadCore.jtprod!(y::GPUBatch{T}, kkt::GPUBatchSparseKKT{T}, x::GPUBatch{T}, M) where {T}
    jv = nonzeros(kkt.jac_com)
    _batch_mul!(y.data, kkt.rows.jac_t, jv, x.data, M, one(T), zero(T))
    return y
end
function MadCore.jtprod!(y::GPUBatch{T}, kkt::GPUBatchCondensedKKT{T}, x::GPUBatch{T}, M) where {T}
    n = size(kkt.hess_com, 1)
    jv = nonzeros(kkt.jt_csc)
    _batch_mul!(MadCore._rows(y.data, 1:n), kkt.rows.jac, jv, x.data, M, one(T), zero(T))
    @masked M MadCore._rows(y, (n + 1):size(y, 1)) .= .- MadCore._rows(x, kkt.ind_ineq)
    return y
end

function MadCore.mul_hess_blk!(wx::GPUBatch{T}, kkt::GPUSparseKKT{T}, t::GPUBatch{T}, M) where {T}
    n = size(kkt.hess_com, 1)
    W, X = wx.data, t.data
    hv = nonzeros(kkt.hess_com)
    _batch_mul!(MadCore._rows(W, 1:n), kkt.rows.hess, hv, MadCore._rows(X, 1:n), M, one(T), zero(T))
    @masked M begin
        MadCore._rows(W, (n + 1):size(W, 1)) .= zero(T)
        W .+= X .* kkt.pr_diag
    end
    return
end

function MadCore._add_jtprod!(w, kkt::GPUBatchCondensedKKT{T}, r, M) where {T}
    jv = nonzeros(kkt.jt_csc)
    wx = MadCore._rows(MadCore.full(w), 1:size(kkt.hess_com, 1))
    _batch_mul!(wx, kkt.rows.jac, jv, r.data, M, one(T), one(T))
    return
end
function MadCore._jprod!(y, kkt::GPUBatchCondensedKKT{T}, w, M) where {T}
    jv = nonzeros(kkt.jt_csc)
    wx = MadCore._rows(MadCore.full(w), 1:size(kkt.hess_com, 1))
    _batch_mul!(y.data, kkt.rows.jac_t, jv, wx, M, one(T), zero(T))
    return
end
