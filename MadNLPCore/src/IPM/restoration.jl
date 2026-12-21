# The watchdog state of the instances of the batch `y` (the multipliers). Its vectors are empty
# until `size_watchdog!` sizes them, at the first line search with the watchdog.
function WatchdogState(y::AbstractMatrix{T}) where {T}
    each(v) = BatchVector(fill(v, nbatch(y)))
    empty = similar_batch(y, 0)
    return WatchdogState{T, typeof(y)}(
        each(false), each(0), each(0),
        empty, empty, empty, empty, empty, empty, empty,
        each(zero(T)), each(zero(T)), each(zero(T)), each(zero(T)), each((zero(T), zero(T))), each((zero(T), zero(T))),
        empty,
    )
end
WatchdogState(solver::AbstractMadNLPSolver) = size_watchdog!(WatchdogState(get_y(solver)), solver)

# The vectors of the watchdog, sized as the iterate and the search direction of the solver.
function size_watchdog!(wd::WatchdogState, solver::AbstractMadNLPSolver)
    vec(x) = similar_batch(get_y(solver), size(x, 1))
    wd.x_ref, wd.y_ref = vec(full(get_x(solver))), vec(get_y(solver))
    wd.zl_ref, wd.zu_ref = vec(full(get_zl(solver))), vec(full(get_zu(solver)))
    wd.xl_ref, wd.xu_ref = vec(full(get_xl(solver))), vec(full(get_xu(solver)))
    wd.c_ref, wd.d_ref = vec(get_c(solver)), vec(full(get_d(solver)))
    return wd
end

# Saves the iterate and the search direction as the watchdog's reference. The filter is not
# saved: tentative steps never augment it, and the only change it can undergo during a watchdog
# is the reset by a change of μ, which must persist after a rollback.
function save_watchdog_iterate!(solver::AbstractMadNLPSolver{T}, wd::WatchdogState, M = allcolumns(solver)) where {T}
    isempty(M) && return
    w = solver._work
    foreach_column(copyto!, M, wd.x_ref, full(get_x(solver)))
    foreach_column(copyto!, M, wd.y_ref, get_y(solver))
    foreach_column(copyto!, M, wd.zl_ref, full(get_zl(solver)))
    foreach_column(copyto!, M, wd.zu_ref, full(get_zu(solver)))
    foreach_column(copyto!, M, wd.xl_ref, full(get_xl(solver)))
    foreach_column(copyto!, M, wd.xu_ref, full(get_xu(solver)))
    foreach_column(copyto!, M, wd.c_ref, get_c(solver))
    for b in M
        wd.obj_val_ref[b] = solver.obj_val[b]
    end
    colmap!(wd.theta_ref, get_theta, M, get_c(solver))
    varphi(out, mu) = colmap!(out, get_varphi, M, solver.obj_val, get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), mu)
    varphi_d(out, mu) = colmap!(
        out, get_varphi_d, M,
        primal(get_f(solver)), primal(get_x(solver)), primal(get_xl(solver)), primal(get_xu(solver)),
        primal(get_d(solver)), mu,
    )
    varphi(wd.varphi_ref, solver.mu)
    varphi0, varphi1 = varphi(w.varphi0, zero(T)), varphi(w.varphi1, one(T))
    varphi_d(wd.varphi_d_ref, solver.mu)
    varphi_d0, varphi_d1 = varphi_d(w.varphi_d0, zero(T)), varphi_d(w.varphi_d1, one(T))
    for b in M
        wd.varphi_ref_affine[b] = (varphi0[b], varphi1[b] - varphi0[b])
        wd.varphi_d_ref_affine[b] = (varphi_d0[b], varphi_d1[b] - varphi_d0[b])
    end
    foreach_column(copyto!, M, wd.d_ref, full(get_d(solver)))
    return
end

# Re-evaluates the reference's barrier objective and directional derivative of instance `b` at a new μ.
function update_watchdog_reference!(wd::WatchdogState, b, mu)
    wd.varphi_ref[b] = wd.varphi_ref_affine[b][1] + mu * wd.varphi_ref_affine[b][2]
    wd.varphi_d_ref[b] = wd.varphi_d_ref_affine[b][1] + mu * wd.varphi_d_ref_affine[b][2]
    return
end

# Rolls back to the reference and recomputes the gradient there. The Jacobian product `jacl`
# and the KKT factorization stay at the tentative point until the next iteration evaluates them;
# a second-order correction or a restoration phase started right after a rollback sees them.
function restore_watchdog_iterate!(solver::AbstractMadNLPSolver, wd::WatchdogState, M = allcolumns(solver))
    isempty(M) && return
    foreach_column(copyto!, M, full(get_x(solver)), wd.x_ref)
    foreach_column(copyto!, M, get_y(solver), wd.y_ref)
    foreach_column(copyto!, M, full(get_zl(solver)), wd.zl_ref)
    foreach_column(copyto!, M, full(get_zu(solver)), wd.zu_ref)
    foreach_column(copyto!, M, full(get_xl(solver)), wd.xl_ref)
    foreach_column(copyto!, M, full(get_xu(solver)), wd.xu_ref)
    foreach_column(copyto!, M, get_c(solver), wd.c_ref)
    for b in M
        solver.obj_val[b] = wd.obj_val_ref[b]
    end
    foreach_column(copyto!, M, full(get_d(solver)), wd.d_ref)
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), M)
    return
end

# The workspace of the instances of the batch `y` (the multipliers). Its arrays are empty until
# `size_restorer!` sizes them, at the first restoration phase or rescue.
function RobustRestorer(y::AbstractMatrix{T}) where {T}
    B = nbatch(y)
    each(v) = BatchVector(fill(v, B))
    empty = similar_batch(y, 0)
    return RobustRestorer(
        each(zero(T)), empty, empty, each(zero(T)), empty, each(zero(T)),
        empty, empty, empty, empty, empty, empty, empty, empty, empty, empty,
        each(zero(T)), each(zero(T)), each(zero(T)), each(zero(T)), each(zero(T)), each(zero(T)),
        BatchVector([Tuple{T, T}[] for _ in 1:B]), each(0), each(0), each(false), BatchVector(FallbackState{T}[]),
        empty, empty, empty, empty, empty, empty, empty, empty, empty, empty, empty,
    )
end

# The arrays of the workspace, sized for the solver.
function size_restorer!(RR::RobustRestorer, solver::AbstractMadNLPSolver)
    gn = get_opt(solver).feasibility_fallback_method === :gauss_newton
    n, m = get_n(solver), get_m(solver)
    ngn, mgn = gn ? n : 0, gn ? m : 0
    vec(k) = similar_batch(get_y(solver), k)
    RR.f_R, RR.x_ref, RR.D_R = vec(n), vec(n), vec(n)
    RR.pp, RR.nn, RR.zp, RR.zn = vec(m), vec(m), vec(m), vec(m)
    RR.dpp, RR.dnn, RR.dzp, RR.dzn = vec(m), vec(m), vec(m), vec(m)
    RR.pp_trial, RR.nn_trial = vec(m), vec(m)
    RR.x_last, RR.c_last, RR.g_fb, RR.x_prev_fb, RR.g_prev_fb = vec(n), vec(m), vec(n), vec(n), vec(n)
    # Gauss-Newton workspaces, empty unless that method is selected
    RR.d_fb, RR.s_fb, RR.p_fb, RR.w_fb = vec(ngn), vec(ngn), vec(ngn), vec(ngn)
    RR.q_fb, RR.r_fb = vec(mgn), vec(mgn)
    T = eltype(RR.mu_R)
    isempty(RR.fallback) && append!(RR.fallback.values, (FallbackState{T}() for _ in 1:nbatch(get_y(solver))))
    return RR
end

function initialize_robust_restorer!(solver::AbstractMadNLPSolver{T}, M = allcolumns(solver)) where {T}
    isempty(M) && return
    @trace(get_logger(solver),"Initializing restoration phase variables.")
    RR = get_RR(solver)
    isempty(RR.f_R) && size_restorer!(RR, solver)

    foreach_column(copyto!, M, RR.x_ref, full(get_x(solver)))
    colmap!(RR.theta_ref, get_theta, M, get_c(solver))
    @masked M RR.D_R .= min.(one(T), one(T) ./ abs.(RR.x_ref))

    norm_c = colmap!(solver._work.norm, norm, M, get_c(solver), Inf)
    for b in M
        RR.mu_R[b] = max(solver.mu[b], norm_c[b])
        RR.tau_R[b] = max(get_opt(solver).tau_min, 1 - RR.mu_R[b])
        RR.zeta[b] = sqrt(RR.mu_R[b])
    end

    rho = get_opt(solver).rho
    foreach_column(populate_RR_nn!, M, RR.nn, get_c(solver), RR.mu_R, rho)
    @masked M RR.pp .= get_c(solver) .+ RR.nn
    foreach_column(_set_RR_duals!, M, RR.zp, RR.zn, RR.pp, RR.nn, RR.mu_R)

    colmap!(RR.obj_val_R, get_obj_val_R, M, RR.pp, RR.nn, RR.D_R, full(get_x(solver)), RR.x_ref, get_opt(solver).rho, RR.zeta)
    foreach_column(fill!, M, RR.f_R, zero(T))

    foreach_column(fill!, M, get_y(solver), zero(T))
    @masked M begin
        get_zl_r(solver) .= min.(get_opt(solver).rho, get_zl_r(solver))
        get_zu_r(solver) .= min.(get_opt(solver).rho, get_zu_r(solver))
    end
    # fill!(get_zl_r(solver), one(T)) # Experimental
    # fill!(get_zu_r(solver), one(T)) # Experimental

    for b in M
        empty!(RR.filter[b])
        push!(RR.filter[b], (solver.theta_max[b], -Inf))
        solver.icnt[b].t = 0
        # misc
        solver.del_w[b] = zero(T)
    end
end

