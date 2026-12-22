######################################################
##### GPU wrappers for SparseCondensedKKTSystem  #####
######################################################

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
# (sort + getptr) and one thread sums each group with `_transfer_to_csc_kernel!`.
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

function MadCore.coo_to_csc_values!(nzval::AbstractGPUVector, V, cscmap)
    ptr, ptrptr = _csc_grouping(cscmap)
    fill!(nzval, zero(eltype(nzval)))
    if length(ptrptr) > 1
        backend = get_backend(nzval)
        _transfer_to_csc_kernel!(backend)(nzval, ptr, ptrptr, V; ndrange = length(ptrptr) - 1)
        synchronize(backend)
    end
    return nzval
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

    MadCore.mul!(wx, kkt.hess_com, xx, alpha, beta)
    MadCore.mul!(wx, kkt.hess_com', xx, alpha, one(T))
    MadCore.mul!(wx, kkt.jt_csc, xz, alpha, one(T))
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

    MadCore.mul!(wz, kkt.jt_csc', xx, alpha, beta)
    ws .= beta .* ws .- alpha .* view(xz, kkt.ind_ineq)
    view(wz, kkt.ind_ineq) .-= alpha .* xs
    return MadCore.kktmul!(
        w,
        x,
        kkt.reg,
        kkt.du_diag,
        kkt.l_lower,
        kkt.u_lower,
        kkt.l_diag,
        kkt.u_diag,
        alpha,
        beta,
    )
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
    MadCore.mul!(wx, kkt.hess_com, xx, alpha, beta)
    MadCore.mul!(wx, kkt.hess_com', xx, alpha, one(T))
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

    return MadCore.kktmul!(
        w,
        x,
        kkt.reg,
        kkt.du_diag,
        kkt.l_lower,
        kkt.u_lower,
        kkt.l_diag,
        kkt.u_diag,
        alpha,
        beta,
    )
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

    diag_map_to, diag_map_fr = get_diagonal_mapping(hess_com.colPtr, hess_com.rowVal)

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

function MadCore.update_con_scale_sparse!(
        con_scale::VT,
        jac_I,
        jac_buffer,
    ) where {T, VT <: AbstractGPUVector{T}}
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
            jac_I,
            jac_buffer;
            ndrange = length(ptr) - 1,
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
function MadCore.build_condensed_aug_coord!(
        kkt::MadCore.AbstractCondensedKKTSystem{T, VT}, aug, Jt, D,
    ) where {T, VT <: AbstractGPUVector{T}}
    fill!(nonzeros(aug), zero(T))
    backend = get_backend(kkt.pr_diag)
    if length(kkt.hptr) > 0
        _transfer_hessian_kernel!(backend)(
            nonzeros(aug),
            kkt.hptr,
            nonzeros(kkt.hess_com);
            ndrange = length(kkt.hptr),
        )
    end
    if length(kkt.dptr) > 0
        _transfer_hessian_kernel!(backend)(
            nonzeros(aug),
            kkt.dptr,
            kkt.pr_diag;
            ndrange = length(kkt.dptr),
        )
    end
    if length(kkt.ext.jptrptr) > 1 # otherwise error is thrown
        _transfer_jtsj_kernel!(backend)(
            nonzeros(aug),
            kkt.jptr,
            kkt.ext.jptrptr,
            nonzeros(Jt),
            D;
            ndrange = length(kkt.ext.jptrptr) - 1,
        )
    end
    return
end

#=
    MadCore.compress_hessian!
=#

function MadCore.compress_hessian!(
        kkt::MadCore.SparseCondensedKKTSystem{T, VT},
    ) where {T, VT <: AbstractGPUVector{T}}
    fill!(nonzeros(kkt.hess_com), zero(T))
    backend = get_backend(kkt.pr_diag)
    if length(kkt.ext.hess_com_ptrptr) > 1
        _transfer_to_csc_kernel!(backend)(
            nonzeros(kkt.hess_com),
            kkt.ext.hess_com_ptr,
            kkt.ext.hess_com_ptrptr,
            kkt.hess_raw.V;
            ndrange = length(kkt.ext.hess_com_ptrptr) - 1,
        )
    end
    return
end

#=
    MadCore.compress_jacobian!
=#

function MadCore.compress_jacobian!(
        kkt::MadCore.SparseCondensedKKTSystem{T, VT},
    ) where {T, VT <: AbstractGPUVector{T}}
    fill!(nonzeros(kkt.jt_csc), zero(T))
    backend = get_backend(kkt.pr_diag)
    if length(kkt.ext.jt_csc_ptrptr) > 1 # otherwise error is thrown
        _transfer_to_csc_kernel!(backend)(
            nonzeros(kkt.jt_csc),
            kkt.ext.jt_csc_ptr,
            kkt.ext.jt_csc_ptrptr,
            kkt.jt_coo.V;
            ndrange = length(kkt.ext.jt_csc_ptrptr) - 1,
        )
    end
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

The operations of the KKT systems of the instances of a mask, for a batch of several instances
on a GPU: one kernel each on the matrices of values of the batch (`MadCore.batch_values`),
instead of the operation of each instance. A product with a sparse matrix of the instances runs
by rows of its pattern (`_SparseRows`), one work item per row and instance.
=#
const GPUBatchKKTVector{T} = MadCore.AbstractKKTVector{T, <:GPUColumns{T}}
const GPUBatchSparseKKT{T} = MadCore.SparseKKTSystem{T, VT, MT, QN, LS, VI, VI32, <:GPUColumns{T}} where {VT, MT, QN, LS, VI, VI32}
const GPUBatchCondensedKKT{T} =
    MadCore.SparseCondensedKKTSystem{T, VT, MT, QN, LS, VI, VI32, VTu1, VTu2, EXT, <:GPUColumns{T}} where {VT, MT, QN, LS, VI, VI32, VTu1, VTu2, EXT}

_flags(M, A) = device_flags_or_all(M, A, size(A, 2))
_rows(A::MadCore.BatchMatrix, rows) = MadCore._rows(A.data, rows)

# The nonzeros of CSC slots from COO values grouped by slot (`ptr`, `ptrptr`), as
# `_transfer_to_csc_kernel!` sums them for one instance
@noinline function _batch_transfer!(Y, X, ptr, ptrptr, M)
    length(ptrptr) > 1 && size(Y, 2) > 0 &&
        _batch_transfer_kernel!(get_backend(Y))(Y, ptr, ptrptr, X, _flags(M, Y); ndrange = (length(ptrptr) - 1, size(Y, 2)))
    return
end
@kernel function _batch_transfer_kernel!(y, @Const(ptr), @Const(ptrptr), @Const(x), @Const(flags))
    g, b = @index(Global, NTuple)
    @inbounds if flags[b]
        acc = zero(eltype(y))
        slot = 0
        for k in ptrptr[g]:(ptrptr[g + 1] - 1)
            slot, j = ptr[k]
            acc += x[j, b]
        end
        y[slot, b] = acc
    end
end
function _batch_transfer!(kkt, dest, src::MadCore.SparseMatrixCOO, map, M)
    ptr, ptrptr = _csc_grouping(map)
    return _batch_transfer!(MadCore.batch_values(kkt, nonzeros(dest)), MadCore.batch_values(kkt, src.V), ptr, ptrptr, M)
end

MadCore.build_kkt!(kkt::GPUBatchSparseKKT, M) = _batch_transfer!(kkt, kkt.aug_com, kkt.aug_raw, kkt.aug_csc_map, M)
function MadCore.compress_jacobian!(kkt::GPUBatchSparseKKT{T}, M) where {T}
    ns, nj = length(kkt.ind_ineq), size(kkt.jac, 1)
    _assign_columns!(M, _rows(kkt.jac, (nj - ns + 1):nj), Base.Broadcast.broadcasted(identity, -one(T)))
    return _batch_transfer!(kkt, kkt.jac_com, kkt.jac_raw, kkt.jac_csc_map, M)
end
MadCore.compress_hessian!(kkt::GPUBatchSparseKKT, M) = _batch_transfer!(kkt, kkt.hess_com, kkt.hess_raw, kkt.hess_csc_map, M)

MadCore.compress_jacobian!(kkt::GPUBatchCondensedKKT, M) = _batch_transfer!(
    MadCore.batch_values(kkt, nonzeros(kkt.jt_csc)), MadCore.batch_values(kkt, kkt.jt_coo.V), kkt.ext.jt_csc_ptr, kkt.ext.jt_csc_ptrptr, M,
)
MadCore.compress_hessian!(kkt::GPUBatchCondensedKKT, M) = _batch_transfer!(
    MadCore.batch_values(kkt, nonzeros(kkt.hess_com)), MadCore.batch_values(kkt, kkt.hess_raw.V), kkt.ext.hess_com_ptr, kkt.ext.hess_com_ptrptr, M,
)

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

# The rows of the CSC matrix `A` (`transpose = false`), of its transpose, or of the symmetric
# matrix of its lower triangle
function _sparse_rows(A, which::Symbol)
    colptr, rowval = Vector{Int32}(Array(getcolptr(A))), Vector{Int32}(Array(rowvals(A)))
    m, n = size(A)
    like(v) = copyto!(similar(colptr_device(A), Int32, length(v)), v)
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
colptr_device(A) = getcolptr(A)

# The rows of the sparse matrices of the batch `kkt`, kept with it (`kkt.cols.cache`): `name` the
# matrix `A` of instance 1 by rows (`which`)
_cached_rows(kkt, name::Symbol, A, which::Symbol) = _cached_rows(kkt, name, A, which, similar(getcolptr(A), Int32, 0))
_cached_rows(kkt, name::Symbol, A, which::Symbol, ::VI) where {VI} = get!(() -> _sparse_rows(A, which), kkt.cols.cache, name)::_SparseRows{VI}

# `y` scaled by `beta`, as `mul!` scales its destination before it adds the product
@inline _scaled(y, beta) = isone(beta) ? y : (iszero(beta) ? zero(y) : y * beta)

# Y = beta Y + alpha A X for the columns of the mask `M`, the matrices `A` of the instances with
# the pattern `rows` and their values in the columns of `V`
@noinline function _batch_mul!(Y, rows::_SparseRows, V, X, M, alpha, beta)
    T = eltype(Y)
    (size(Y, 1) == 0 || size(Y, 2) == 0) && return Y
    _batch_mul_kernel!(get_backend(Y))(
        Y, rows.ptr, rows.ind, rows.nz, rows.lo, rows.hi, rows.row, V, X, _flags(M, Y), T(alpha), T(beta); ndrange = size(Y),
    )
    return Y
end
@kernel function _batch_mul_kernel!(
        y, @Const(ptr), @Const(ind), @Const(nz), @Const(lo), @Const(hi), @Const(row), @Const(v), @Const(x), @Const(flags), alpha, beta,
    )
    i, b = @index(Global, NTuple)
    @inbounds if flags[b]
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

#=
    The operations of a KKT system on its bound rows, each in one kernel over the rows of the
    vectors of all instances, with the arithmetic of the operations of one instance in their order:
    a primal row reads the entries of its lower and upper bounds through `_bound_rows` (the position
    of the row in `ind_lb` and in `ind_ub`, or 0).
=#
struct _BoundRows{VI}
    lb::VI
    ub::VI
end
Adapt.adapt_structure(to, r::_BoundRows) = _BoundRows(adapt(to, r.lb), adapt(to, r.ub))
function _bound_rows(kkt)
    ind_lb, ind_ub = kkt.ind_lb, kkt.ind_ub
    return get!(kkt.cols.cache, :bound_rows) do
        n = size(kkt.pr_diag, 1)
        lb, ub = zeros(Int32, n), zeros(Int32, n)
        for (j, i) in enumerate(Array(ind_lb))
            lb[i] = j
        end
        for (k, i) in enumerate(Array(ind_ub))
            ub[i] = k
        end
        _BoundRows(copyto!(similar(ind_lb, Int32, n), lb), copyto!(similar(ind_ub, Int32, n), ub))
    end::_BoundRows{typeof(similar(ind_lb, Int32, 0))}
end

# The position in `ind_ineq` of each constraint of the condensed systems, or 0, kept with the batch
_ineq_rows(kkt) = get!(kkt.cols.cache, :ineq_rows) do
    ineq = zeros(Int32, size(kkt.jt_csc, 2))
    for (k, i) in enumerate(Array(kkt.ind_ineq))
        ineq[i] = k
    end
    copyto!(similar(kkt.ind_ineq, Int32, length(ineq)), ineq)
end::typeof(similar(kkt.ind_ineq, Int32, 0))

# kktmul! on the columns of the mask `M`: the rows of `full(w)` are its primal rows (with the
# terms of their bounds), its dual rows, and the rows of the multipliers of the bounds. For the
# condensed systems, the products of the slack rows go first: of the slack rows (after the `nvar`
# variables) with the dual rows of their constraints (`ind_ineq`), and of the dual rows of the
# inequality constraints (`ineq`) with their slack rows.
function _batch_kktmul!(M, kkt, w, x, alpha, beta, nvar = size(MadCore.primal(w), 1), ind_ineq = kkt.ind_ineq, ineq = ind_ineq)
    W, X = MadCore.full(w).data, MadCore.full(x).data
    n, m, nlb = size(MadCore.primal(w), 1), size(MadCore.dual(w), 1), size(MadCore.dual_lb(w), 1)
    T = eltype(W)
    _kktmul_kernel!(get_backend(W))(
        W, X, kkt.reg.data, kkt.du_diag.data, kkt.l_lower.data, kkt.u_lower.data, kkt.l_diag.data, kkt.u_diag.data,
        kkt.ind_lb, kkt.ind_ub, _bound_rows(kkt), n, m, nlb, T(alpha), T(beta), _flags(M, W), nvar, ind_ineq, ineq;
        ndrange = (size(W, 1), size(W, 2)),
    )
    return w
end
@kernel function _kktmul_kernel!(
        W, @Const(X), @Const(reg), @Const(du), @Const(l_lower), @Const(u_lower), @Const(l_diag), @Const(u_diag),
        @Const(ind_lb), @Const(ind_ub), rows, n, m, nlb, alpha, beta, @Const(flags), nvar, @Const(ind_ineq), @Const(ineq),
    )
    i, b = @index(Global, NTuple)
    @inbounds if flags[b]
        if i <= n
            v = W[i, b]
            i > nvar && (v = beta * v - alpha * X[n + ind_ineq[i - nvar], b])
            v = v + alpha * reg[i, b] * X[i, b]
            j, k = rows.lb[i], rows.ub[i]
            j > 0 && (v = v - alpha * X[n + m + j, b])
            k > 0 && (v = v + alpha * X[n + m + nlb + k, b])
            W[i, b] = v
        elseif i <= n + m
            v = W[i, b]
            if nvar < n
                k = ineq[i - n]
                k > 0 && (v = v - alpha * X[nvar + k, b])
            end
            W[i, b] = v + alpha * du[i - n, b] * X[i, b]
        elseif i <= n + m + nlb
            j = i - n - m
            W[i, b] = beta * W[i, b] + alpha * (X[ind_lb[j], b] * l_lower[j, b] - X[i, b] * l_diag[j, b])
        else
            k = i - n - m - nlb
            W[i, b] = beta * W[i, b] + alpha * (X[ind_ub[k], b] * u_lower[k, b] + X[i, b] * u_diag[k, b])
        end
    end
end

function MadCore.mul!(w::GPUBatchKKTVector{T}, kkt::GPUBatchSparseKKT{T}, x::GPUBatchKKTVector{T}, alpha, beta, M) where {T}
    hv, jv = MadCore.batch_values(kkt, nonzeros(kkt.hess_com)), MadCore.batch_values(kkt, nonzeros(kkt.jac_com))
    wx, xx, wz, xz = MadCore.primal(w).data, MadCore.primal(x).data, MadCore.dual(w).data, MadCore.dual(x).data
    _batch_mul!(wx, _cached_rows(kkt, :hess, kkt.hess_com, :symmetric), hv, xx, M, alpha, beta)
    _batch_mul!(wx, _cached_rows(kkt, :jac_t, kkt.jac_com, :transpose), jv, xz, M, alpha, one(T))
    _batch_mul!(wz, _cached_rows(kkt, :jac, kkt.jac_com, :rows), jv, xx, M, alpha, beta)
    return _batch_kktmul!(M, kkt, w, x, alpha, beta)
end

function MadCore.mul!(w::GPUBatchKKTVector{T}, kkt::GPUBatchCondensedKKT{T}, x::GPUBatchKKTVector{T}, alpha, beta, M) where {T}
    n, m, ns = size(kkt.hess_com, 1), size(kkt.jt_csc, 2), length(kkt.ind_ineq)
    X, W = MadCore.full(x).data, MadCore.full(w).data
    xx, xs, xz = MadCore._rows(X, 1:n), MadCore._rows(X, (n + 1):(n + ns)), MadCore._rows(X, (n + ns + 1):(n + ns + m))
    wx, ws, wz = MadCore._rows(W, 1:n), MadCore._rows(W, (n + 1):(n + ns)), MadCore._rows(W, (n + ns + 1):(n + ns + m))
    hv, jv = MadCore.batch_values(kkt, nonzeros(kkt.hess_com)), MadCore.batch_values(kkt, nonzeros(kkt.jt_csc))
    _batch_mul!(wx, _cached_rows(kkt, :hess, kkt.hess_com, :symmetric), hv, xx, M, alpha, beta)
    _batch_mul!(wx, _cached_rows(kkt, :jt, kkt.jt_csc, :rows), jv, xz, M, alpha, one(T))
    _batch_mul!(wz, _cached_rows(kkt, :jt_t, kkt.jt_csc, :transpose), jv, xx, M, alpha, beta)
    return _batch_kktmul!(M, kkt, w, x, alpha, beta, n, kkt.ind_ineq, _ineq_rows(kkt))
end

function MadCore.jtprod!(y::GPUColumns{T}, kkt::GPUBatchSparseKKT{T}, x::GPUColumns{T}, M) where {T}
    jv = MadCore.batch_values(kkt, nonzeros(kkt.jac_com))
    _batch_mul!(y.data, _cached_rows(kkt, :jac_t, kkt.jac_com, :transpose), jv, x.data, M, one(T), zero(T))
    return y
end
function MadCore.jtprod!(y::GPUColumns{T}, kkt::GPUBatchCondensedKKT{T}, x::GPUColumns{T}, M) where {T}
    n = size(kkt.hess_com, 1)
    jv = MadCore.batch_values(kkt, nonzeros(kkt.jt_csc))
    _batch_mul!(MadCore._rows(y.data, 1:n), _cached_rows(kkt, :jt, kkt.jt_csc, :rows), jv, x.data, M, one(T), zero(T))
    ys = MadCore._rows(y.data, (n + 1):size(y, 1))
    _assign_columns!(M, ys, _bc(-, MadCore._rows(x.data, kkt.ind_ineq)))
    return y
end

# pr_diag = reg - l_lower / l_diag - u_lower / u_diag on the bound rows
function MadCore.foreach_column(::typeof(MadCore.set_aug_diagonal!), M, kkt::Union{GPUBatchSparseKKT, GPUBatchCondensedKKT})
    P = kkt.pr_diag.data
    _set_aug_diagonal_kernel!(get_backend(P))(
        P, kkt.reg.data, kkt.l_lower.data, kkt.u_lower.data, kkt.l_diag.data, kkt.u_diag.data, _bound_rows(kkt), _flags(M, P); ndrange = size(P),
    )
    return
end
@kernel function _set_aug_diagonal_kernel!(P, @Const(reg), @Const(l_lower), @Const(u_lower), @Const(l_diag), @Const(u_diag), rows, @Const(flags))
    i, b = @index(Global, NTuple)
    @inbounds if flags[b]
        v = reg[i, b]
        j, k = rows.lb[i], rows.ub[i]
        j > 0 && (v = v - l_lower[j, b] / l_diag[j, b])
        k > 0 && (v = v - u_lower[k, b] / u_diag[k, b])
        P[i, b] = v
    end
end

# set_aug_diagonal! of the step setup of the instances of the mask `M` in one kernel: a primal row
# sets its regularization and the entries of its bounds (from the iterate, the bounds and the
# bound multipliers on the bound rows), then its diagonal; a dual row its regularization
function MadCore.foreach_column(
        ::typeof(MadCore.set_aug_diagonal!), M, kkt::Union{GPUBatchSparseKKT{T}, GPUBatchCondensedKKT{T}}, reg, du,
        x_lr::GPUColumns{T}, xl_r, x_ur, xu_r, zl_r, zu_r,
    ) where {T}
    P = kkt.pr_diag.data
    n, m = size(P, 1), size(kkt.du_diag, 1)
    _aug_diagonal_kernel!(get_backend(P))(
        P, kkt.reg.data, kkt.du_diag.data, kkt.l_diag.data, kkt.u_diag.data, kkt.l_lower.data, kkt.u_lower.data,
        x_lr.data, xl_r.data, x_ur.data, xu_r.data, zl_r.data, zu_r.data, T(reg), T(du), _bound_rows(kkt), n, m, _flags(M, P);
        ndrange = (max(n, m), size(P, 2)),
    )
    return
end
@kernel function _aug_diagonal_kernel!(
        P, reg, du_diag, l_diag, u_diag, l_lower, u_lower, @Const(x_lr), @Const(xl_r), @Const(x_ur), @Const(xu_r), @Const(zl_r), @Const(zu_r),
        r, d, rows, n, m, @Const(flags),
    )
    i, b = @index(Global, NTuple)
    @inbounds if flags[b]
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

# initialize! (_initialize_sparse!) of the instances of the mask `M`
function MadCore.foreach_column(::typeof(MadCore.initialize!), M, kkt::Union{GPUBatchSparseKKT{T}, GPUBatchCondensedKKT{T}}) where {T}
    _assign_columns!(M, kkt.reg, _bc(identity, one(T)))
    _assign_columns!(M, kkt.pr_diag, _bc(identity, one(T)))
    _assign_columns!(M, kkt.du_diag, _bc(identity, zero(T)))
    _assign_columns!(M, kkt.hess, _bc(identity, zero(T)))
    _assign_columns!(M, kkt.l_lower, _bc(identity, zero(T)))
    _assign_columns!(M, kkt.u_lower, _bc(identity, zero(T)))
    _assign_columns!(M, kkt.l_diag, _bc(identity, one(T)))
    _assign_columns!(M, kkt.u_diag, _bc(identity, one(T)))
    _assign_columns!(M, MadCore.batch_values(kkt, nonzeros(kkt.hess_com)), _bc(identity, zero(T)))
    return
end

# mul_hess_blk! of the instances of the mask `M`
function MadCore.foreach_column(::typeof(MadCore.mul_hess_blk!), M, wx::GPUColumns{T}, kkt::Union{GPUBatchSparseKKT{T}, GPUBatchCondensedKKT{T}}, t::GPUColumns{T}) where {T}
    n = size(kkt.hess_com, 1)
    W, X = wx.data, t.data
    hv = MadCore.batch_values(kkt, nonzeros(kkt.hess_com))
    _batch_mul!(MadCore._rows(W, 1:n), _cached_rows(kkt, :hess, kkt.hess_com, :symmetric), hv, MadCore._rows(X, 1:n), M, one(T), zero(T))
    _assign_columns!(M, MadCore._rows(W, (n + 1):size(W, 1)), _bc(identity, zero(T)))
    _assign_columns!(M, W, _bc((w, t, p) -> w + t * p, W, X, kkt.pr_diag))
    return
end

# regularize_diagonal! of the instances of the mask `M`, with the values `primal[b]`, `dual[b]`
function MadCore.foreach_column(::typeof(MadCore.regularize_diagonal!), M, kkt::Union{GPUBatchSparseKKT, GPUBatchCondensedKKT}, primal, dual)
    _assign_columns!(M, kkt.reg, _bc(+, kkt.reg, primal))
    _assign_columns!(M, kkt.pr_diag, _bc(+, kkt.pr_diag, primal))
    _assign_columns!(M, kkt.du_diag, _bc(-, kkt.du_diag, dual))
    return
end

# reduce_rhs! and finish_aug_solve! on the columns of the mask `M`: the primal rows, and the rows
# of the multipliers of the bounds
function _batch_reduce_rhs!(M, kkt, w)
    W = MadCore.full(w).data
    n, m, nlb = size(MadCore.primal(w), 1), size(MadCore.dual(w), 1), size(MadCore.dual_lb(w), 1)
    _reduce_rhs_kernel!(get_backend(W))(W, kkt.l_diag.data, kkt.u_diag.data, _bound_rows(kkt), n, m, nlb, _flags(M, W); ndrange = (n, size(W, 2)))
    return
end
@kernel function _reduce_rhs_kernel!(W, @Const(l_diag), @Const(u_diag), rows, n, m, nlb, @Const(flags))
    i, b = @index(Global, NTuple)
    @inbounds if flags[b]
        v = W[i, b]
        j, k = rows.lb[i], rows.ub[i]
        j > 0 && (v = v - W[n + m + j, b] / l_diag[j, b])
        k > 0 && (v = v - W[n + m + nlb + k, b] / u_diag[k, b])
        W[i, b] = v
    end
end
function _batch_finish_aug_solve!(M, kkt, w)
    W = MadCore.full(w).data
    n, m, nlb, nub = size(MadCore.primal(w), 1), size(MadCore.dual(w), 1), size(MadCore.dual_lb(w), 1), size(MadCore.dual_ub(w), 1)
    nlb + nub == 0 && return
    _finish_aug_solve_kernel!(get_backend(W))(
        W, kkt.l_lower.data, kkt.u_lower.data, kkt.l_diag.data, kkt.u_diag.data, kkt.ind_lb, kkt.ind_ub, n, m, nlb, _flags(M, W);
        ndrange = (nlb + nub, size(W, 2)),
    )
    return
end
@kernel function _finish_aug_solve_kernel!(W, @Const(l_lower), @Const(u_lower), @Const(l_diag), @Const(u_diag), @Const(ind_lb), @Const(ind_ub), n, m, nlb, @Const(flags))
    r, b = @index(Global, NTuple)
    @inbounds if flags[b]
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

function MadCore.solve_kkt_together!(kkt::GPUBatchSparseKKT, w::GPUBatchKKTVector, M)
    _batch_reduce_rhs!(M, kkt, w)
    MadCore.solve!(kkt.linear_solver, MadCore._rows(MadCore.full(w).data, 1:size(MadCore.primal_dual(w), 1)), M)
    _batch_finish_aug_solve!(M, kkt, w)
    return w
end

function MadCore.solve_kkt_together!(kkt::GPUBatchCondensedKKT{T}, w::GPUBatchKKTVector{T}, M) where {T}
    n, m, ns = size(kkt.hess_com, 1), size(kkt.jt_csc, 2), length(kkt.ind_ineq)
    W = MadCore.full(w).data
    wx, ws, wz = MadCore._rows(W, 1:n), MadCore._rows(W, (n + 1):(n + ns)), MadCore._rows(W, (n + ns + 1):(n + ns + m))
    Σs = MadCore._rows(kkt.pr_diag.data, (n + 1):(n + ns))
    buffer, buffer2, buffer3, D = kkt.buffer.data, kkt.buffer2.data, kkt.buffer3.data, kkt.diag_buffer.data
    jv = MadCore.batch_values(kkt, nonzeros(kkt.jt_csc))
    Jt, JtT = _cached_rows(kkt, :jt, kkt.jt_csc, :rows), _cached_rows(kkt, :jt_t, kkt.jt_csc, :transpose)
    nlb = size(MadCore.dual_lb(w), 1)
    flags, rows, ineq, backend = _flags(M, W), _bound_rows(kkt), _ineq_rows(kkt), get_backend(W)
    # reduce_rhs! and condense_rhs!
    _condense_kernel!(backend)(
        W, buffer, buffer3, kkt.l_diag.data, kkt.u_diag.data, D, Σs, rows, ineq, n, ns, m, nlb, ns == m, flags; ndrange = (max(n, m), size(W, 2)),
    )
    _batch_mul!(wx, Jt, jv, ns == m ? buffer : buffer3, M, one(T), one(T))
    MadCore.solve!(kkt.linear_solver, wx, M)
    # expand_solution!
    _batch_mul!(buffer2, JtT, jv, wx, M, one(T), zero(T))
    _expand_kernel!(backend)(W, buffer, buffer2, D, Σs, ineq, n, ns, ns == m, flags; ndrange = (m, size(W, 2)))
    _batch_finish_aug_solve!(M, kkt, w)
    return w
end

# The entry of the primal row `i` of `W` reduced by its bounds, as reduce_rhs! (`r` the primal rows)
@inline function _reduced_entry(W, l_diag, u_diag, rows, r, m, nlb, i, b)
    @inbounds begin
        v = W[i, b]
        j, k = rows.lb[i], rows.ub[i]
        j > 0 && (v = v - W[r + m + j, b] / l_diag[j, b])
        k > 0 && (v = v - W[r + m + nlb + k, b] / u_diag[k, b])
    end
    return v
end
# reduce_rhs! and condense_rhs! of the condensed systems, in one kernel: a variable row reduces its
# entry; the dual row of a constraint reduces the entry of its slack row, if it has one, and gives
# the right-hand side of the condensed rows (`buffer`, and `buffer3` = D `buffer` if not all
# constraints are inequalities), with the arithmetic of the operations of one instance
@kernel function _condense_kernel!(W, buffer, buffer3, @Const(l_diag), @Const(u_diag), @Const(D), @Const(Σs), rows, @Const(ineq), n, ns, m, nlb, all_ineq, @Const(flags))
    i, b = @index(Global, NTuple)
    @inbounds if flags[b]
        r = n + ns
        i <= n && (W[i, b] = _reduced_entry(W, l_diag, u_diag, rows, r, m, nlb, i, b))
        if i <= m
            z = W[r + i, b]
            k = ineq[i]
            s = zero(z)
            if k > 0
                s = _reduced_entry(W, l_diag, u_diag, rows, r, m, nlb, n + k, b)
                W[n + k, b] = s
            end
            if all_ineq
                buffer[i, b] = D[i, b] * (z + s / Σs[i, b])
            else
                v = k > 0 ? z + s / Σs[k, b] : z
                buffer[i, b] = v
                buffer3[i, b] = D[i, b] * v
            end
        end
    end
end
# expand_solution! of the condensed systems, in one kernel: the dual row of a constraint and the
# slack row of an inequality constraint, from the products `buffer2` (and `buffer`)
@kernel function _expand_kernel!(W, @Const(buffer), @Const(buffer2), @Const(D), @Const(Σs), @Const(ineq), n, ns, all_ineq, @Const(flags))
    i, b = @index(Global, NTuple)
    @inbounds if flags[b]
        z = all_ineq ? -buffer[i, b] + D[i, b] * buffer2[i, b] : D[i, b] * (buffer2[i, b] - buffer[i, b])
        W[n + ns + i, b] = z
        k = ineq[i]
        k > 0 && (W[n + k, b] = (W[n + k, b] + z) / Σs[k, b])
    end
end

# build_kkt! of the condensed systems of the instances of the mask `M`: the diagonal D of the
# condensed rows (with the equality shift of each instance), then the condensed matrices, with
# the additions of `build_condensed_aug_coord!` in its order.
function MadCore.build_kkt!(kkt::GPUBatchCondensedKKT{T}, M) where {T}
    n, ns = size(kkt.hess_com, 1), length(kkt.ind_ineq)
    Σs = MadCore._rows(kkt.pr_diag.data, (n + 1):(n + ns))
    Σd, D = kkt.du_diag.data, kkt.diag_buffer.data
    if isempty(kkt.ind_eq)
        _assign_columns!(M, D, _bc((s, d) -> s / (1 - d * s), Σs, Σd))
    else
        _assign_columns!(M, D, _bc(identity, zero(T)))
        D_ineq = MadCore._rows(D, kkt.ind_ineq)
        _assign_columns!(M, D_ineq, _bc((s, d) -> s / (1 - d * s), Σs, MadCore._rows(Σd, kkt.ind_ineq)))
        # the shift of each instance, as _set_eq_weights!
        δ = _eq_shifts!(kkt, M)
        D_eq = MadCore._rows(D, kkt.ind_eq)
        _assign_columns!(M, D_eq, _bc((δ, d) -> one(T) / (δ - d), δ, MadCore._rows(Σd, kkt.ind_eq)))
    end
    aug, hv, jv = MadCore.batch_values(kkt, nonzeros(kkt.aug_com)), MadCore.batch_values(kkt, nonzeros(kkt.hess_com)), MadCore.batch_values(kkt, nonzeros(kkt.jt_csc))
    backend, flags, B = get_backend(aug), _flags(M, aug), size(aug, 2)
    _assign_columns!(M, aug, _bc(identity, zero(T)))
    length(kkt.hptr) > 0 && _batch_add_map_kernel!(backend)(aug, kkt.hptr, hv, flags; ndrange = (length(kkt.hptr), B))
    length(kkt.dptr) > 0 && _batch_add_map_kernel!(backend)(aug, kkt.dptr, kkt.pr_diag.data, flags; ndrange = (length(kkt.dptr), B))
    length(kkt.ext.jptrptr) > 1 &&
        _batch_jtsj_kernel!(backend)(aug, kkt.jptr, kkt.ext.jptrptr, jv, D, flags; ndrange = (length(kkt.ext.jptrptr) - 1, B))
    return
end

# The equality shift of each instance of the mask `M` for its factorization, as _set_eq_weights!:
# a row on the device
function _eq_shifts!(kkt, M)
    T = eltype(kkt.du_diag)
    δ = get!(() -> MadCore.BatchVector{T}(MadCore.nbatch(kkt)), kkt.cols.cache, :eq_shift)::MadCore.BatchVector{T}
    for b in M
        e = MadCore.column(kkt, b).eq_shift
        δ[b] = e.override > 0 ? e.override : e.base
        e.override = zero(e.override)
        e.current = δ[b]
    end
    return device_row(δ, kkt.du_diag.data)
end

@kernel function _batch_add_map_kernel!(y, @Const(ptr), @Const(x), @Const(flags))
    k, b = @index(Global, NTuple)
    @inbounds if flags[b]
        i, j = ptr[k]
        y[i, b] += x[j, b]
    end
end
@kernel function _batch_jtsj_kernel!(y, @Const(ptr), @Const(ptrptr), @Const(x), @Const(s), @Const(flags))
    g, b = @index(Global, NTuple)
    @inbounds if flags[b]
        for k in ptrptr[g]:(ptrptr[g + 1] - 1)
            i, (j, l, r) = ptr[k]
            y[i, b] += s[j, b] * x[l, b] * x[r, b]
        end
    end
end
