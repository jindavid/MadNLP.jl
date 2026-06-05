# Batched sparse augmented KKT system: the per-instance augmented matrices share one
# sparsity pattern, so their nonzeros are packed into the columns of `nzVals` (COO order)
# and `aug_com_nzvals` (CSC order). A single `build_kkt!`/`factorize!`/`solve` services
# the whole (active) batch. Milestone-1 scope: assembly + factorize + triangular solve.
# The SpMV operators (`hess_op/jt_op/j_op`) used for residual `mul!` / iterative
# refinement are deferred (they pull in BatchQuadraticModels).
# Ported from MadIPM.jl `src/batch/KKT/Sparse/augmented.jl`.

abstract type AbstractBatchKKTSystem{T} end

struct SparseUniformBatchKKTSystem{T, LS, MT, VI, VI32, BVS} <: AbstractBatchKKTSystem{T}
    nzVals::MT              # (aug_mat_length × batch_size) COO nonzero values
    aug_I::VI32             # shared COO row indices
    aug_J::VI32             # shared COO col indices
    batch_solver::LS        # batched linear solver (LoopedBatchLinearSolver or cuDSS)
    rhs_buffer::MT          # (n_tot+m) × batch_size for the reduced solve
    compact_buffer::MT      # scratch for active-set compaction
    batch_size::Int
    batch_views::BVS
    aug_com_nzvals::MT      # (nnz_csc × batch_size) CSC nonzero values
    batch_csc_map::VI       # flattened COO→CSC map for all instances
    n_tot::Int              # n + n_slack (total primal variables)
    m::Int                  # number of constraints
    nnzh::Int               # number of Hessian nonzeros (after fixed-var removal)
    nnzj::Int               # number of Jacobian nonzeros (after fixed-var removal)
    n_slack::Int            # number of inequality slacks
    # Diagonal / bound data for the unreduced→reduced elimination
    reg::MT                 # (n_tot × batch_size) primal regularization
    l_diag::MT              # (nlb × batch_size) lower bound slacks (x - xl)
    u_diag::MT              # (nub × batch_size) upper bound slacks (xu - x)
    l_lower::MT             # (nlb × batch_size) lower bound multipliers zl
    u_lower::MT             # (nub × batch_size) upper bound multipliers zu
    # iterative-refinement scratch ((n_tot+m) × batch_size)
    refine_b::MT            # saved reduced rhs
    refine_r::MT            # residual / correction
    refine_max::Base.RefValue{Int}    # max refinement iterations (0 ⇒ off)
    refine_tol::Base.RefValue{T}      # relative residual tolerance to stop
end

pr_diag(bkkt::SparseUniformBatchKKTSystem) = view(bkkt.nzVals, 1:bkkt.n_tot, :)
function du_diag(bkkt::SparseUniformBatchKKTSystem)
    du_off = size(bkkt.nzVals, 1) - bkkt.m
    return view(bkkt.nzVals, du_off+1:du_off+bkkt.m, :)
end
hess_values(bkkt::SparseUniformBatchKKTSystem) = view(bkkt.nzVals, bkkt.n_tot+1:bkkt.n_tot+bkkt.nnzh, :)
jac_coo_values(bkkt::SparseUniformBatchKKTSystem) =
    view(bkkt.nzVals, bkkt.n_tot+bkkt.nnzh+1:bkkt.n_tot+bkkt.nnzh+bkkt.nnzj, :)
# inertia target: the factorized augmented matrix has n_tot positive eigenvalues when correct
num_pos_target(bkkt::SparseUniformBatchKKTSystem) = bkkt.n_tot

function create_kkt_system(
    ::Type{SparseKKTSystem},
    bcb::UniformBatchCallback{T, VT, MT, VI},
    uniformbatch_linear_solver = LoopedBatchLinearSolver;
    opt_linear_solver = default_options(uniformbatch_linear_solver),
    batch_views,
) where {T, VT, MT, VI}
    batch_size = bcb.batch_size

    n = bcb.nvar
    m = bcb.ncon
    jac_sparsity_I = create_array(bcb, Int32, bcb.nnzj)
    jac_sparsity_J = create_array(bcb, Int32, bcb.nnzj)
    _jac_sparsity_wrapper!(bcb, jac_sparsity_I, jac_sparsity_J)

    hess_sparsity_I, hess_sparsity_J = build_hessian_structure(bcb, ExactHessian)
    force_lower_triangular!(hess_sparsity_I, hess_sparsity_J)

    ind_ineq = bcb.ind_ineq
    n_slack = length(ind_ineq)
    n_jac = length(jac_sparsity_I)
    n_hess = length(hess_sparsity_I)
    n_tot = n + n_slack

    aug_vec_length = n_tot + m
    aug_mat_length = n_tot + m + n_hess + n_jac + n_slack

    I = create_array(bcb, Int32, aug_mat_length)
    J = create_array(bcb, Int32, aug_mat_length)
    nzVals = fill!(similar(bcb.con_buffer, aug_mat_length, batch_size), zero(T))

    offset = n_tot + n_jac + n_slack + n_hess + m

    I[1:n_tot] .= 1:n_tot
    I[n_tot+1:n_tot+n_hess] = hess_sparsity_I
    I[n_tot+n_hess+1:n_tot+n_hess+n_jac] .= (jac_sparsity_I .+ n_tot)
    I[n_tot+n_hess+n_jac+1:n_tot+n_hess+n_jac+n_slack] .= ind_ineq .+ n_tot
    I[n_tot+n_hess+n_jac+n_slack+1:offset] .= (n_tot+1:n_tot+m)

    J[1:n_tot] .= 1:n_tot
    J[n_tot+1:n_tot+n_hess] = hess_sparsity_J
    J[n_tot+n_hess+1:n_tot+n_hess+n_jac] .= jac_sparsity_J
    J[n_tot+n_hess+n_jac+1:n_tot+n_hess+n_jac+n_slack] .= (n+1:n+n_slack)
    J[n_tot+n_hess+n_jac+n_slack+1:offset] .= (n_tot+1:n_tot+m)

    # Seed a non-singular initial diagonal (pr_diag=1, du_diag=-1) so the per-instance
    # symbolic+numeric factorization built below is valid before the first build_kkt!.
    view(nzVals, 1:n_tot, :) .= one(T)
    view(nzVals, aug_mat_length-m+1:aug_mat_length, :) .= -one(T)

    V = _madnlp_unsafe_column_wrap(nzVals, aug_mat_length, 1, VT)
    aug_raw = SparseMatrixCOO(aug_vec_length, aug_vec_length, I, J, V)
    aug_com, aug_csc_map = coo_to_csc(aug_raw)

    nnz_csc = SparseArrays.nnz(aug_com)
    aug_com_nzvals = fill!(similar(nzVals, nnz_csc, batch_size), zero(T))

    csc_offsets = similar(aug_csc_map, 1, batch_size)
    csc_offsets .= (0:batch_size-1)' .* nnz_csc
    batch_csc_map = vec(aug_csc_map .+ csc_offsets)

    # Populate CSC values from the seeded COO so the initial factorization is valid.
    _transfer!(vec(aug_com_nzvals), vec(nzVals), batch_csc_map)

    batch_ls = uniformbatch_linear_solver(aug_com, aug_com_nzvals, aug_vec_length; opt=opt_linear_solver)

    rhs_buffer = fill!(similar(nzVals, aug_vec_length, batch_size), zero(T))
    compact_buffer = similar(nzVals, max(nnz_csc, aug_vec_length), batch_size)

    nlb = length(bcb.ind_lb)
    nub = length(bcb.ind_ub)
    reg     = similar(nzVals, n_tot, batch_size)
    l_diag  = similar(nzVals, nlb, batch_size)
    u_diag  = similar(nzVals, nub, batch_size)
    l_lower = similar(nzVals, nlb, batch_size)
    u_lower = similar(nzVals, nub, batch_size)
    refine_b = similar(nzVals, aug_vec_length, batch_size)
    refine_r = similar(nzVals, aug_vec_length, batch_size)

    return SparseUniformBatchKKTSystem{T, typeof(batch_ls), MT, typeof(batch_csc_map), typeof(I), typeof(batch_views)}(
        nzVals, I, J, batch_ls, rhs_buffer, compact_buffer, batch_size, batch_views,
        aug_com_nzvals, batch_csc_map, n_tot, m, n_hess, n_jac, n_slack,
        reg, l_diag, u_diag, l_lower, u_lower,
        refine_b, refine_r, Ref(5), Ref(get_tolerance(T, SparseKKTSystem)^(T(5)/4)),
    )
end

function initialize!(bkkt::SparseUniformBatchKKTSystem{T}) where T
    pr_diag(bkkt) .= one(T)
    bkkt.nnzh > 0 && (hess_values(bkkt) .= zero(T))
    du_diag(bkkt) .= zero(T)
    fill!(bkkt.reg, zero(T))
    fill!(bkkt.l_diag, one(T))
    fill!(bkkt.u_diag, one(T))
    fill!(bkkt.l_lower, zero(T))
    fill!(bkkt.u_lower, zero(T))
    fill!(bkkt.aug_com_nzvals, zero(T))
    return bkkt
end

# --- assembly: write Jacobian / Hessian-of-Lagrangian values into nzVals ------------
# X_full: model variable matrix (nvar × bs). Y: constraint multipliers (m × bs).
# obj_weight: per-instance objective scaling (length bs). bv: scratch (m × bs).
function assemble_kkt!(
    bkkt::SparseUniformBatchKKTSystem, bcb::UniformBatchCallback,
    X_full::AbstractMatrix, Y::AbstractMatrix, obj_weight::AbstractVector, bv::AbstractMatrix,
)
    nzVals = bkkt.nzVals
    if bkkt.nnzh > 0
        hess = hess_values(bkkt)
        _eval_lag_hess_wrapper!(bcb, X_full, Y, bv, hess; obj_weight=obj_weight)
    end
    joff = bkkt.n_tot + bkkt.nnzh
    if bkkt.nnzj > 0
        jac_free = _eval_jac_wrapper!(bcb, X_full, bcb.jac_buffer)
        view(nzVals, joff+1:joff+bkkt.nnzj, :) .= jac_free
    end
    if bkkt.n_slack > 0
        view(nzVals, joff+bkkt.nnzj+1:joff+bkkt.nnzj+bkkt.n_slack, :) .= -one(eltype(nzVals))
    end
    return bkkt
end

function build_kkt!(bkkt::SparseUniformBatchKKTSystem)
    _transfer!(vec(bkkt.aug_com_nzvals), vec(bkkt.nzVals), bkkt.batch_csc_map)
    return bkkt
end

function factorize_kkt!(bkkt::SparseUniformBatchKKTSystem)
    factor_view = active_view(bkkt.batch_views)
    if !is_identity_view(factor_view)
        compact_active_columns_inplace!(bkkt.aug_com_nzvals, factor_view, bkkt.compact_buffer)
    end
    factorize_active!(bkkt.batch_solver, factor_view)
    return bkkt
end

function solve_linear_system!(bkkt::SparseUniformBatchKKTSystem{T}, rhs::AbstractMatrix) where T
    active = active_view(bkkt.batch_views)
    if !is_identity_view(active)
        compact_active_columns_inplace!(rhs, active, bkkt.compact_buffer)
    end
    solve_active!(bkkt.batch_solver, rhs, active)
    return rhs
end

# --- unreduced <-> reduced elimination of the bound-dual blocks ----------------------
function _reduce_rhs_batch!(values::AbstractMatrix, ind_lb, lb_off, l_diag, ind_ub, ub_off, u_diag)
    nlb = length(ind_lb); nub = length(ind_ub); bs = size(values, 2)
    @inbounds for j in 1:bs, i in 1:nlb
        values[ind_lb[i], j] -= values[lb_off + i, j] / l_diag[i, j]
    end
    @inbounds for j in 1:bs, i in 1:nub
        values[ind_ub[i], j] -= values[ub_off + i, j] / u_diag[i, j]
    end
end

function _finish_aug_solve_batch!(values::AbstractMatrix, ind_lb, lb_off, l_lower, l_diag,
                                                          ind_ub, ub_off, u_lower, u_diag)
    nlb = length(ind_lb); nub = length(ind_ub); bs = size(values, 2)
    @inbounds for j in 1:bs, i in 1:nlb
        values[lb_off + i, j] = (-values[lb_off + i, j] + l_lower[i, j] * values[ind_lb[i], j]) / l_diag[i, j]
    end
    @inbounds for j in 1:bs, i in 1:nub
        values[ub_off + i, j] = (values[ub_off + i, j] - u_lower[i, j] * values[ind_ub[i], j]) / u_diag[i, j]
    end
end

function reduce_rhs!(bkkt::SparseUniformBatchKKTSystem, d::BatchUnreducedKKTVector)
    lb_off = d.n + d.m
    _reduce_rhs_batch!(d.values, d.ind_lb, lb_off, bkkt.l_diag,
                                 d.ind_ub, lb_off + d.nlb, bkkt.u_diag)
    return d
end

function finish_aug_solve!(bkkt::SparseUniformBatchKKTSystem, d::BatchUnreducedKKTVector)
    lb_off = d.n + d.m
    _finish_aug_solve_batch!(d.values, d.ind_lb, lb_off, bkkt.l_lower, bkkt.l_diag,
                                       d.ind_ub, lb_off + d.nlb, bkkt.u_lower, bkkt.u_diag)
    return d
end

# Symmetric (lower-triangular-stored) mat-vec of the REDUCED augmented KKT with a per-column
# vector: Y = K_red * X over all columns, from the COO (aug_I, aug_J, nzVals). Each stored
# (i,l,v) contributes v·x[l]→y[i] and, off-diagonal, v·x[i]→y[l] (symmetry). Used to form the
# iterative-refinement residual; needs no SpMV operator package.
function batch_aug_mul!(Y::AbstractMatrix{T}, bkkt::SparseUniformBatchKKTSystem, X::AbstractMatrix{T}) where T
    fill!(Y, zero(T))
    aI = bkkt.aug_I; aJ = bkkt.aug_J; V = bkkt.nzVals
    nnz = length(aI)
    @inbounds for j in 1:size(X, 2), k in 1:nnz
        i = Int(aI[k]); l = Int(aJ[k]); v = V[k, j]
        Y[i, j] += v * X[l, j]
        i != l && (Y[l, j] += v * X[i, j])
    end
    return Y
end

# Solve the reduced augmented system K_red * x = rhs in place (rhs overwritten with x), in the
# ORIGINAL column layout (handles active-set compaction + scatter).
function _solve_reduced!(bkkt::SparseUniformBatchKKTSystem, rhs::AbstractMatrix)
    active = active_view(bkkt.batch_views)
    solve_linear_system!(bkkt, rhs)            # compacts active in place + solves
    if !is_identity_view(active)
        scatter_batch_view_columns!(rhs, copy(rhs), active)
    end
    return rhs
end

# Full batched Newton solve: d holds the unreduced rhs on input, the step on output.
# After the (approximate) factorization solve, run reduced-system iterative refinement —
# Richardson iteration with the factorization as preconditioner and `batch_aug_mul!` as the
# true operator — to recover accuracy lost to factorization error. Early-exits per the
# residual ratio, so it is ~free on well-conditioned systems.
function solve_kkt!(bkkt::SparseUniformBatchKKTSystem{T}, d::BatchUnreducedKKTVector) where T
    reduce_rhs!(bkkt, d)
    pd = primal_dual(d)
    active = active_view(bkkt.batch_views)
    # save the reduced rhs BEFORE the solve overwrites pd with the solution
    b = bkkt.refine_b
    copyto!(b, pd)
    rhs = bkkt.rhs_buffer
    copyto!(rhs, pd)
    solve_linear_system!(bkkt, rhs)
    if is_identity_view(active)
        copyto!(pd, rhs)
    else
        scatter_batch_view_columns!(pd, rhs, active)
    end
    # iterative refinement on the reduced system: x ← x + K_red⁻¹ (b - K_red x)
    if bkkt.refine_max[] > 0
        r = bkkt.refine_r
        nb = norm(b, Inf)
        if nb > zero(T)
            for _it in 1:bkkt.refine_max[]
                batch_aug_mul!(r, bkkt, pd)              # r = K_red * x
                @. r = b - r                             # residual
                (norm(r, Inf) / nb < bkkt.refine_tol[]) && break
                _solve_reduced!(bkkt, r)                 # r ← K_red⁻¹ residual (correction)
                @. pd = pd + r
            end
        end
    end
    finish_aug_solve!(bkkt, d)
    return d
end
