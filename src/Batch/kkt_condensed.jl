# Batched sparse CONDENSED KKT system (the uniform-batch analogue of single MadNLP's
# `SparseCondensedKKTSystem`). The slacks + inequality duals are algebraically eliminated,
# giving an n×n condensed matrix per instance:
#
#     K_cond = H + diag(Σx) + Jᵀ diag(Σs/(1 - Σd·Σs)) J            (per column)
#
# Inequality-only (n_slack == m), exactly as single. The condensed sparsity pattern and the
# dptr/hptr/jptr index maps are SHARED across the batch (built once on the host via single's
# `build_condensed_aug_symbolic`); only the nonzero VALUES live in `(nnz × batch_size)`
# matrices, so one factorization / triangular solve services the whole (active) batch.
#
# Milestone 1 (this commit): struct + create + assemble + build_kkt! (the condensed numeric
# assembly), validated column-by-column against a dense reference. solve_kkt! + solver
# integration follow.

struct SparseCondensedUniformBatchKKTSystem{T, LS, MT, VI, VI32, BVS} <: AbstractBatchKKTSystem{T}
    # per-column raw COO values (shared structure from the callback)
    hess_vals::MT           # (n_hess × bs)  Hessian-of-Lagrangian (lower triangle)
    jac_vals::MT            # (n_jac × bs)   Jacobian
    # Jᵀ in CSC (shared pattern) + per-column values + COO→CSC map
    jt_csc::SparseMatrixCSC{T, Int32}
    jt_csc_map::VI
    jt_nzvals::MT           # (nnz(jt_csc) × bs)
    # H in CSC (shared pattern) + per-column values + COO→CSC map
    hess_com::SparseMatrixCSC{T, Int32}
    hess_csc_map::VI
    hess_nzvals::MT         # (nnz(hess_com) × bs)
    # condensed augmented matrix: shared CSC pattern + per-column values + index maps
    aug_com::SparseMatrixCSC{T, Int32}
    aug_nzvals::MT          # (nnz(aug_com) × bs)
    dptr::Vector{Tuple{Int32,Int32}}
    hptr::Vector{Tuple{Int32,Int32}}
    jptr::Vector{Tuple{Int32,Tuple{Int32,Int32,Int32}}}

    batch_solver::LS
    batch_views::BVS
    compact_buffer::MT

    bs::Int; n::Int; m::Int; n_tot::Int; n_slack::Int
    nnzh::Int; nnzj::Int

    # diagonals / scratch, per column
    reg::MT                 # (n_tot × bs)
    pr_diag::MT             # (n_tot × bs)
    du_diag::MT             # (m × bs)
    l_diag::MT; u_diag::MT; l_lower::MT; u_lower::MT
    diag_buffer::MT         # (m × bs)  Σs/(1-Σd·Σs)
    buffer::MT; buffer2::MT # (m × bs)  solve scratch

    ind_ineq::VI; ind_lb::VI; ind_ub::VI
end

# convenience views (per the n_tot layout: variables 1:n, slacks n+1:n+m)
pr_diag(bkkt::SparseCondensedUniformBatchKKTSystem) = bkkt.pr_diag
du_diag(bkkt::SparseCondensedUniformBatchKKTSystem) = bkkt.du_diag
jac_coo_values(bkkt::SparseCondensedUniformBatchKKTSystem) = bkkt.jac_vals
# inertia target: the factorized matrix is the n×n condensed system (all positive when correct)
num_pos_target(bkkt::SparseCondensedUniformBatchKKTSystem) = bkkt.n

function create_kkt_system(
    ::Type{SparseCondensedKKTSystem},
    bcb::UniformBatchCallback{T, VT, MT, VI},
    uniformbatch_linear_solver = LoopedBatchLinearSolver;
    opt_linear_solver = default_options(uniformbatch_linear_solver),
    batch_views,
) where {T, VT, MT, VI}
    bs = bcb.batch_size
    n = bcb.nvar; m = bcb.ncon
    ind_ineq = bcb.ind_ineq
    n_slack = length(ind_ineq)
    n_slack == m || error("SparseCondensedKKTSystem (batched) requires all constraints to be inequalities (n_slack == m).")
    n_tot = n + n_slack

    # shared sparsity (host)
    jac_I = Vector{Int32}(undef, bcb.nnzj); jac_J = Vector{Int32}(undef, bcb.nnzj)
    _jac_sparsity_wrapper!(bcb, jac_I, jac_J)
    hess_I, hess_J = build_hessian_structure(bcb, ExactHessian)
    force_lower_triangular!(hess_I, hess_J)
    n_jac = length(jac_I); n_hess = length(hess_I)

    # H (n×n) and Jᵀ (n×m) in CSC, host-built; per-column value buffers
    hess_vals = fill!(similar(bcb.con_buffer, n_hess, bs), zero(T))
    jac_vals  = fill!(similar(bcb.con_buffer, n_jac, bs), zero(T))
    hess_raw = SparseMatrixCOO(n, n, Vector{Int32}(hess_I), Vector{Int32}(hess_J), zeros(T, n_hess))
    jt_coo   = SparseMatrixCOO(n, m, Vector{Int32}(jac_J), Vector{Int32}(jac_I), zeros(T, n_jac))
    hess_com, hess_csc_map = coo_to_csc(hess_raw)
    jt_csc,  jt_csc_map    = coo_to_csc(jt_coo)

    # condensed symbolic (single's builder, on the host CSC)
    aug_com, dptr, hptr, jptr = build_condensed_aug_symbolic(hess_com, jt_csc)
    dptr = Vector{Tuple{Int32,Int32}}(dptr)
    hptr = Vector{Tuple{Int32,Int32}}(hptr)
    jptr = Vector{Tuple{Int32,Tuple{Int32,Int32,Int32}}}(jptr)

    nnz_cond = SparseArrays.nnz(aug_com)
    aug_nzvals = fill!(similar(bcb.con_buffer, nnz_cond, bs), zero(T))
    jt_nzvals  = fill!(similar(bcb.con_buffer, SparseArrays.nnz(jt_csc), bs), zero(T))
    hess_nzvals = fill!(similar(bcb.con_buffer, SparseArrays.nnz(hess_com), bs), zero(T))

    # seed a non-singular condensed matrix so the symbolic+numeric factorization is valid
    aug_com.nzval .= zero(T)
    for i in 1:n   # put 1 on the diagonal of aug_com (it has a full diagonal from the dptr term)
        for k in aug_com.colptr[i]:aug_com.colptr[i+1]-1
            aug_com.rowval[k] == i && (aug_com.nzval[k] = one(T))
        end
    end
    aug_nzvals .= aug_com.nzval

    batch_ls = uniformbatch_linear_solver(aug_com, aug_nzvals, n; opt=opt_linear_solver)
    compact_buffer = similar(aug_nzvals, max(nnz_cond, n), bs)

    nlb = length(bcb.ind_lb); nub = length(bcb.ind_ub)
    z2(a,b) = fill!(similar(bcb.con_buffer, a, b), zero(T))
    return SparseCondensedUniformBatchKKTSystem{T, typeof(batch_ls), MT, typeof(jt_csc_map), Vector{Int32}, typeof(batch_views)}(
        hess_vals, jac_vals,
        jt_csc, jt_csc_map, jt_nzvals,
        hess_com, hess_csc_map, hess_nzvals,
        aug_com, aug_nzvals, dptr, hptr, jptr,
        batch_ls, batch_views, compact_buffer,
        bs, n, m, n_tot, n_slack, n_hess, n_jac,
        z2(n_tot,bs), z2(n_tot,bs), z2(m,bs),
        z2(nlb,bs), z2(nub,bs), z2(nlb,bs), z2(nub,bs),
        z2(m,bs), z2(m,bs), z2(m,bs),
        collect(Int32, ind_ineq), collect(Int32, bcb.ind_lb), collect(Int32, bcb.ind_ub),
    )
end

function initialize!(bkkt::SparseCondensedUniformBatchKKTSystem{T}) where T
    fill!(bkkt.reg, one(T)); fill!(bkkt.pr_diag, one(T)); fill!(bkkt.du_diag, zero(T))
    fill!(bkkt.hess_vals, zero(T)); fill!(bkkt.jac_vals, zero(T))
    fill!(bkkt.l_diag, one(T)); fill!(bkkt.u_diag, one(T))
    fill!(bkkt.l_lower, zero(T)); fill!(bkkt.u_lower, zero(T))
    fill!(bkkt.aug_nzvals, zero(T))
    return bkkt
end

# assemble per-column Hessian + Jacobian values (then transfer into the CSC value buffers).
function assemble_kkt!(
    bkkt::SparseCondensedUniformBatchKKTSystem, bcb::UniformBatchCallback,
    X_full::AbstractMatrix, Y::AbstractMatrix, obj_weight::AbstractVector, bv::AbstractMatrix,
)
    if bkkt.nnzh > 0
        _eval_lag_hess_wrapper!(bcb, X_full, Y, bv, bkkt.hess_vals; obj_weight=obj_weight)
    end
    if bkkt.nnzj > 0
        jac_free = _eval_jac_wrapper!(bcb, X_full, bcb.jac_buffer)
        copyto!(bkkt.jac_vals, jac_free)
    end
    # transfer COO values → CSC value buffers, per column (shared maps)
    @inbounds for c in 1:bkkt.bs
        _transfer!(view(bkkt.hess_nzvals, :, c), view(bkkt.hess_vals, :, c), bkkt.hess_csc_map)
        _transfer!(view(bkkt.jt_nzvals, :, c), view(bkkt.jac_vals, :, c), bkkt.jt_csc_map)
    end
    return bkkt
end

# numeric condensed assembly for one column: aug = H + diag(pr_diag) + Jᵀ diag(diag_buffer) J,
# via the shared dptr/hptr/jptr maps (port of single `_build_condensed_aug_coord!`).
@inbounds function _build_condensed_col!(aug_c, prd_c, H_c, Jt_c, dbuf_c, dptr, hptr, jptr)
    fill!(aug_c, zero(eltype(aug_c)))
    for idx in eachindex(hptr)
        i, j = hptr[idx]; aug_c[i] += H_c[j]
    end
    for idx in eachindex(dptr)
        i, j = dptr[idx]; aug_c[i] += prd_c[j]
    end
    for idx in eachindex(jptr)
        (i, (j, k, l)) = jptr[idx]; aug_c[i] += dbuf_c[j] * Jt_c[k] * Jt_c[l]
    end
end

function build_kkt!(bkkt::SparseCondensedUniformBatchKKTSystem{T}) where T
    n = bkkt.n; m = bkkt.m
    Σs = view(bkkt.pr_diag, n+1:n+m, :)
    Σd = bkkt.du_diag
    @. bkkt.diag_buffer = Σs / (one(T) - Σd * Σs)
    @inbounds for c in 1:bkkt.bs
        _build_condensed_col!(
            view(bkkt.aug_nzvals, :, c), view(bkkt.pr_diag, 1:n, c),
            view(bkkt.hess_nzvals, :, c), view(bkkt.jt_nzvals, :, c),
            view(bkkt.diag_buffer, :, c), bkkt.dptr, bkkt.hptr, bkkt.jptr,
        )
    end
    return bkkt
end

function factorize_kkt!(bkkt::SparseCondensedUniformBatchKKTSystem)
    fv = active_view(bkkt.batch_views)
    if !is_identity_view(fv)
        compact_active_columns_inplace!(bkkt.aug_nzvals, fv, bkkt.compact_buffer)
    end
    factorize_active!(bkkt.batch_solver, fv)
    return bkkt
end

# bound-dual elimination is identical to the augmented system (reuse the COO-diagonal helpers)
function reduce_rhs!(bkkt::SparseCondensedUniformBatchKKTSystem, d::BatchUnreducedKKTVector)
    lb_off = d.n + d.m
    _reduce_rhs_batch!(d.values, d.ind_lb, lb_off, bkkt.l_diag, d.ind_ub, lb_off + d.nlb, bkkt.u_diag)
    return d
end
function finish_aug_solve!(bkkt::SparseCondensedUniformBatchKKTSystem, d::BatchUnreducedKKTVector)
    lb_off = d.n + d.m
    _finish_aug_solve_batch!(d.values, d.ind_lb, lb_off, bkkt.l_lower, bkkt.l_diag,
                                       d.ind_ub, lb_off + d.nlb, bkkt.u_lower, bkkt.u_diag)
    return d
end

# batched CSC products with Jᵀ (shared (colptr,rowval); per-column values jt_nzvals).
# Y[1:n,c] += Jt(c) * X[:,c]   (Jt is n×m; X is m×bs; accumulate into Y)
@inbounds function _jt_mul_add!(Y, jt, jt_nz, X, bs)
    cp = jt.colptr; rv = jt.rowval
    for c in 1:bs, col in 1:size(X, 1)
        xc = X[col, c]
        for k in cp[col]:cp[col+1]-1
            Y[rv[k], c] += jt_nz[k, c] * xc
        end
    end
end
# Z[:,c] = Jt(c)' * W[:,c]   (Z is m×bs; W is n×bs)
@inbounds function _jtt_mul!(Z, jt, jt_nz, W, bs)
    cp = jt.colptr; rv = jt.rowval
    for c in 1:bs, col in 1:size(Z, 1)
        s = zero(eltype(Z))
        for k in cp[col]:cp[col+1]-1
            s += jt_nz[k, c] * W[rv[k], c]
        end
        Z[col, c] = s
    end
end

# solve the condensed n×n system K_cond * wx = rhs in place, original column layout
function _solve_condensed!(bkkt::SparseCondensedUniformBatchKKTSystem, wx::AbstractMatrix)
    active = active_view(bkkt.batch_views)
    if !is_identity_view(active)
        compact_active_columns_inplace!(wx, active, bkkt.compact_buffer)
        solve_active!(bkkt.batch_solver, wx, active)
        scatter_batch_view_columns!(wx, copy(wx), active)
    else
        solve_active!(bkkt.batch_solver, wx, active)
    end
    return wx
end

# Full batched condensed Newton solve (port of single solve_kkt!(::SparseCondensedKKTSystem)).
function solve_kkt!(bkkt::SparseCondensedUniformBatchKKTSystem{T}, d::BatchUnreducedKKTVector) where T
    n = bkkt.n; m = bkkt.m; bs = bkkt.bs
    wx = view(primal(d), 1:n, :)        # variable block
    ws = view(primal(d), n+1:n+m, :)    # slack block
    wz = dual(d)                        # constraint-dual block
    Σs = view(bkkt.pr_diag, n+1:n+m, :)
    reduce_rhs!(bkkt, d)                                   # eliminate bound duals
    @. bkkt.buffer = bkkt.diag_buffer * (wz + ws / Σs)
    _jt_mul_add!(wx, bkkt.jt_csc, bkkt.jt_nzvals, bkkt.buffer, bs)   # wx += Jt * buffer
    _solve_condensed!(bkkt, wx)                            # wx ← K_cond⁻¹ wx
    _jtt_mul!(bkkt.buffer2, bkkt.jt_csc, bkkt.jt_nzvals, wx, bs)     # buffer2 = Jt' * wx
    @. wz = -bkkt.buffer + bkkt.diag_buffer * bkkt.buffer2
    @. ws = (ws + wz) / Σs
    finish_aug_solve!(bkkt, d)                             # recover bound duals
    return d
end
