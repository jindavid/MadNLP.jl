# Batched feasibility restoration (robust restorer). When a regular-phase instance can't
# make progress (line search α < α_min), it enters restoration: a per-instance auxiliary
# feasibility problem  min ρΣ(p+n) + ζ/2‖D(x-x_ref)‖²  s.t.  c(x) - p + n = 0,  p,n ≥ 0.
# It shares the batched KKT sparsity (only the diagonal/rhs differ), so restoration and
# regular instances are solved in the same batched factorization, branching per column.
# Per-instance scalar work reuses MadNLP's RR kernels (get_*_R, finish_aug_solve_RR!, …).

# Relaxed-signature variants of the three over-typed restoration kernels: the originals
# in IPM/kernels.jl require MadNLP's `SubVector` (a 1-D view of a vector by an index
# vector), but our batched column slices are generic matrix views. These add methods for
# `AbstractVector` first args; the `SubVector` originals remain more specific (no ambiguity).
function get_inf_compl_R(x_lr::AbstractVector{T}, xl_r, zl_r, xu_r, x_ur, zu_r, pp, zp, nn, zn, mu_R, sc) where T
    r = zero(T)
    @inbounds for i in eachindex(x_lr); r = max(r, abs((x_lr[i]-xl_r[i])*zl_r[i]-mu_R)); end
    @inbounds for i in eachindex(xu_r); r = max(r, abs((xu_r[i]-x_ur[i])*zu_r[i]-mu_R)); end
    @inbounds for i in eachindex(pp);   r = max(r, abs(pp[i]*zp[i]-mu_R)); end
    @inbounds for i in eachindex(nn);   r = max(r, abs(nn[i]*zn[i]-mu_R)); end
    return r / sc
end
function get_varphi_R(obj_val, x_lr::AbstractVector{T}, xl_r, xu_r, x_ur, pp, nn, mu_R) where T
    v = obj_val
    @inbounds for i in eachindex(x_lr); d = x_lr[i]-xl_r[i]; v -= d < 0 ? T(Inf) : mu_R*log(d); end
    @inbounds for i in eachindex(xu_r); d = xu_r[i]-x_ur[i]; v -= d < 0 ? T(Inf) : mu_R*log(d); end
    @inbounds for i in eachindex(pp);   v -= pp[i] < 0 ? T(Inf) : mu_R*log(pp[i]); end
    @inbounds for i in eachindex(nn);   v -= nn[i] < 0 ? T(Inf) : mu_R*log(nn[i]); end
    return v
end
function get_alpha_z_R(zl_r::AbstractVector{T}, zu_r, dzl, dzu, zp, dzp, zn, dzn, tau_R) where T
    a = one(T)
    @inbounds for i in eachindex(dzl); a = min(a, dzl[i] < 0 ? -zl_r[i]*tau_R/dzl[i] : T(Inf)); end
    @inbounds for i in eachindex(dzu); a = min(a, dzu[i] < 0 ? -zu_r[i]*tau_R/dzu[i] : T(Inf)); end
    @inbounds for i in eachindex(dzp); a = min(a, dzp[i] < 0 ? -zp[i]*tau_R/dzp[i] : T(Inf)); end
    @inbounds for i in eachindex(dzn); a = min(a, dzn[i] < 0 ? -zn[i]*tau_R/dzn[i] : T(Inf)); end
    return a
end

# Enter restoration for instance j (port of initialize_robust_restorer!).
function enter_restoration!(s::UniformBatchMadNLPSolver{T}, j::Int) where T
    rr = s.rr; opt = s.opt; rho = opt.rho
    rr.inresto[j] = true
    x_j = view(s.x, 1:s.n_tot, j)
    copyto!(view(rr.x_ref, :, j), x_j)
    cj = _col(s.c, j)
    rr.theta_ref[j] = s.m == 0 ? zero(T) : norm(cj, 1)
    @inbounds for i in 1:s.n_tot
        rr.D_R[i, j] = min(one(T), one(T) / abs(rr.x_ref[i, j]))
    end
    rr.mu_R[j]  = max(s.mu[j], s.m == 0 ? zero(T) : norm(cj, Inf))
    rr.tau_R[j] = max(opt.tau_min, one(T) - rr.mu_R[j])
    rr.zeta[j]  = sqrt(rr.mu_R[j])
    if s.m > 0
        pp = _col(rr.pp, j); nn = _col(rr.nn, j); zp = _col(rr.zp, j); zn = _col(rr.zn, j)
        populate_RR_nn!(nn, cj, rr.mu_R[j], rho)
        @inbounds for i in 1:s.m
            pp[i] = cj[i] + nn[i]
            zp[i] = rr.mu_R[j] / pp[i]
            zn[i] = rr.mu_R[j] / nn[i]
        end
    end
    rr.obj_val_R[j] = get_obj_val_R(_col(rr.pp, j), _col(rr.nn, j), _col(rr.D_R, j),
                                    x_j, _col(rr.x_ref, j), rho, rr.zeta[j])
    fill!(view(rr.f_R, :, j), zero(T))
    rr.filters_R[j] = Tuple{T,T}[(s.theta_max[j], -T(Inf))]
    fill!(_col(s.y, j), zero(T))
    zl_r = _rows(s.zl, s.ind_lb, j); zu_r = _rows(s.zu, s.ind_ub, j)
    @. zl_r = min(rho, zl_r); @. zu_r = min(rho, zu_r)
    return
end

set_f_RR_col!(s, j) = (rr = s.rr;
    @inbounds for i in 1:s.n_tot
        rr.f_R[i, j] = rr.zeta[j] * rr.D_R[i, j]^2 * (s.x[i, j] - rr.x_ref[i, j])
    end)

# Robust-phase termination for instance j → INFEASIBLE_PROBLEM_DETECTED when the
# restoration KKT error is below tol (the original problem is locally infeasible).
function rr_update_termination!(s::UniformBatchMadNLPSolver{T}, j::Int) where T
    rr = s.rr; opt = s.opt
    y_j = _col(s.y, j); zl_r = _rows(s.zl, s.ind_lb, j); zu_r = _rows(s.zu, s.ind_ub, j)
    sd = get_sd(y_j, zl_r, zu_r, opt.s_max); sc = get_sc(zl_r, zu_r, opt.s_max)
    cj = _col(s.c, j); pp = _col(rr.pp, j); nn = _col(rr.nn, j); zp = _col(rr.zp, j); zn = _col(rr.zn, j)
    rr.inf_pr_R[j] = get_inf_pr_R(cj, pp, nn)
    rr.inf_du_R[j] = get_inf_du_R(_col(rr.f_R, j), y_j, view(s.zl,1:s.n_tot,j), view(s.zu,1:s.n_tot,j),
                                  view(s.jacl,1:s.n_tot,j), zp, zn, opt.rho, sd)
    x_lr = _rows(s.x, s.ind_lb, j); xl_r = _rows(s.xl, s.ind_lb, j)
    x_ur = _rows(s.x, s.ind_ub, j); xu_r = _rows(s.xu, s.ind_ub, j)
    rr.inf_compl_R[j] = get_inf_compl_R(x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, pp, zp, nn, zn, zero(T), sc)
    if max(rr.inf_pr_R[j], rr.inf_du_R[j], rr.inf_compl_R[j]) <= opt.tol
        s.status[j] = INFEASIBLE_PROBLEM_DETECTED
    elseif s.iter[j] >= opt.max_iter
        s.status[j] = MAXIMUM_ITERATIONS_EXCEEDED
    end
    return
end

# Monotone barrier update for the restoration phase (port of _update_monotone_RR!).
function rr_update_barrier!(s::UniformBatchMadNLPSolver{T}, j::Int) where T
    rr = s.rr; opt = s.opt; bar = opt.barrier
    zl_r = _rows(s.zl, s.ind_lb, j); zu_r = _rows(s.zu, s.ind_ub, j)
    sc = get_sc(zl_r, zu_r, opt.s_max)
    x_lr = _rows(s.x, s.ind_lb, j); xl_r = _rows(s.xl, s.ind_lb, j)
    x_ur = _rows(s.x, s.ind_ub, j); xu_r = _rows(s.xu, s.ind_ub, j)
    pp = _col(rr.pp, j); nn = _col(rr.nn, j); zp = _col(rr.zp, j); zn = _col(rr.zn, j)
    icmu() = get_inf_compl_R(x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, pp, zp, nn, zn, rr.mu_R[j], sc)
    while rr.mu_R[j] >= bar.mu_min &&
          max(rr.inf_pr_R[j], rr.inf_du_R[j], icmu()) <= opt.barrier_tol_factor * rr.mu_R[j]
        rr.mu_R[j] = get_mu(rr.mu_R[j], bar.mu_min, bar.mu_linear_decrease_factor,
                            bar.mu_superlinear_decrease_power, opt.tol)
        rr.tau_R[j] = max(opt.tau_min, one(T) - rr.mu_R[j])
        rr.zeta[j] = sqrt(rr.mu_R[j])
        rr.filters_R[j] = Tuple{T,T}[(s.theta_max[j], -T(Inf))]
    end
    return
end

# Set the KKT diagonal (column j) for the restoration phase (port of set_aug_RR!).
function rr_set_diag_col!(s::UniformBatchMadNLPSolver{T}, j::Int) where T
    rr = s.rr; opt = s.opt; bkkt = s.kkt
    # reg = prim_reg + zeta D_R^2  (written into pr_diag rows directly)
    prd = pr_diag(bkkt)
    @inbounds for i in 1:s.n_tot
        prd[i, j] = opt.default_primal_regularization + rr.zeta[j] * rr.D_R[i, j]^2
    end
    # du_diag = -dual_reg - pp/zp - nn/zn
    du = du_diag(bkkt)
    @inbounds for i in 1:s.m
        du[i, j] = -opt.default_dual_regularization - rr.pp[i, j]/rr.zp[i, j] - rr.nn[i, j]/rr.zn[i, j]
    end
    # l_diag/u_diag/l_lower/u_lower already set by the regular vectorized pass; fold bound
    # terms into pr_diag exactly as _set_aug_diagonal!.
    @inbounds for (ii, row) in enumerate(s.ind_lb)
        prd[row, j] -= bkkt.l_lower[ii, j] / bkkt.l_diag[ii, j]
    end
    @inbounds for (ii, row) in enumerate(s.ind_ub)
        prd[row, j] -= bkkt.u_lower[ii, j] / bkkt.u_diag[ii, j]
    end
    return
end

# Set the rhs (column j) for the restoration phase (port of set_aug_rhs_RR!).
function rr_set_rhs_col!(s::UniformBatchMadNLPSolver{T}, j::Int) where T
    rr = s.rr; opt = s.opt; rho = opt.rho
    set_f_RR_col!(s, j)
    px = view(primal(s.p), :, j); py = view(dual(s.p), :, j)
    pzl = view(dual_lb(s.p), :, j); pzu = view(dual_ub(s.p), :, j)
    @inbounds for i in 1:s.n_tot
        px[i] = -rr.f_R[i, j] + s.zl[i, j] - s.zu[i, j] - s.jacl[i, j]
    end
    yj = _col(s.y, j)
    @inbounds for i in 1:s.m
        py[i] = -s.c[i, j] + rr.pp[i, j] - rr.nn[i, j] +
                (rr.mu_R[j] - (rho - yj[i]) * rr.pp[i, j]) / rr.zp[i, j] -
                (rr.mu_R[j] - (rho + yj[i]) * rr.nn[i, j]) / rr.zn[i, j]
    end
    x_lr = _rows(s.x, s.ind_lb, j); xl_r = _rows(s.xl, s.ind_lb, j); zl_r = _rows(s.zl, s.ind_lb, j)
    x_ur = _rows(s.x, s.ind_ub, j); xu_r = _rows(s.xu, s.ind_ub, j); zu_r = _rows(s.zu, s.ind_ub, j)
    @. pzl = (xl_r - x_lr) * zl_r + rr.mu_R[j]
    @. pzu = (xu_r - x_ur) * zu_r - rr.mu_R[j]
    return
end

# Recover (dpp,dnn,dzp,dzn) for instance j after the KKT solve (finish_aug_solve_RR!).
function rr_finish_col!(s::UniformBatchMadNLPSolver{T}, j::Int) where T
    rr = s.rr
    finish_aug_solve_RR!(
        _col(rr.dpp, j), _col(rr.dnn, j), _col(rr.dzp, j), _col(rr.dzn, j),
        _col(s.y, j), view(dual(s.d), :, j),
        _col(rr.pp, j), _col(rr.nn, j), _col(rr.zp, j), _col(rr.zn, j), rr.mu_R[j], s.opt.rho,
    )
    return
end
