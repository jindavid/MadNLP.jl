function WatchdogState(solver::AbstractMadNLPSolver{T}) where {T}
    VT = typeof(get_y(solver))
    vec(x) = similar_batch(get_y(solver), size(x, 1))
    each(v) = BatchVector(fill(v, nbatch(solver)))
    return WatchdogState{T, VT}(
        each(false), each(0), each(0),
        vec(full(get_x(solver))), vec(get_y(solver)),
        vec(full(get_zl(solver))), vec(full(get_zu(solver))),
        vec(full(get_xl(solver))), vec(full(get_xu(solver))),
        vec(get_c(solver)),
        each(zero(T)), each(zero(T)), each(zero(T)), each(zero(T)), each((zero(T), zero(T))), each((zero(T), zero(T))),
        vec(full(get_d(solver))),
    )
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
    varphi0, varphi1 = varphi(w.v1, zero(T)), varphi(w.v2, one(T))
    varphi_d(wd.varphi_d_ref, solver.mu)
    varphi_d0, varphi_d1 = varphi_d(w.v3, zero(T)), varphi_d(w.v4, one(T))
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

function RobustRestorer(solver::AbstractMadNLPSolver{T}) where {T}
    gn = get_opt(solver).feasibility_fallback_method === :gauss_newton
    ngn, mgn = gn ? get_n(solver) : 0, gn ? get_m(solver) : 0

    f_R = similar_batch(get_y(solver), get_n(solver))
    x_ref = similar_batch(get_y(solver), get_n(solver))
    D_R = similar_batch(get_y(solver), get_n(solver))
    pp = similar_batch(get_y(solver), get_m(solver))
    nn = similar_batch(get_y(solver), get_m(solver))
    zp = similar_batch(get_y(solver), get_m(solver))
    zn = similar_batch(get_y(solver), get_m(solver))
    dpp = similar_batch(get_y(solver), get_m(solver))
    dnn = similar_batch(get_y(solver), get_m(solver))
    dzp = similar_batch(get_y(solver), get_m(solver))
    dzn = similar_batch(get_y(solver), get_m(solver))
    pp_trial = similar_batch(get_y(solver), get_m(solver))
    nn_trial = similar_batch(get_y(solver), get_m(solver))

    B = nbatch(solver)
    each(v) = BatchVector(fill(v, B))
    return RobustRestorer(
        each(zero(T)),
        f_R,
        x_ref,
        each(zero(T)),
        D_R,
        each(zero(T)),
        pp,
        nn,
        zp, zn,
        dpp, dnn, dzp, dzn,
        pp_trial,
        nn_trial,
        each(zero(T)), each(zero(T)), each(zero(T)), each(zero(T)), each(zero(T)), each(zero(T)),
        BatchVector([Tuple{T, T}[] for _ in 1:B]),
        each(0),
        each(0),
        each(false),
        BatchVector{FallbackState{T}}(B),
        similar_batch(get_y(solver), get_n(solver)),
        similar_batch(get_y(solver), get_m(solver)),
        similar_batch(get_y(solver), get_n(solver)),
        similar_batch(get_y(solver), get_n(solver)),
        similar_batch(get_y(solver), get_n(solver)),
        # Gauss-Newton workspaces, empty unless that method is selected
        similar_batch(get_y(solver), ngn),
        similar_batch(get_y(solver), ngn),
        similar_batch(get_y(solver), ngn),
        similar_batch(get_y(solver), ngn),
        similar_batch(get_y(solver), mgn),
        similar_batch(get_y(solver), mgn),
    )
end

function initialize_robust_restorer!(solver::AbstractMadNLPSolver{T}, M = allcolumns(solver)) where {T}
    isempty(M) && return
    @trace(get_logger(solver),"Initializing restoration phase variables.")
    get_RR(solver) === nothing && set_RR!(solver, RobustRestorer(solver))
    # Explicitly type otherwise we get type instability because compiler can't know RR != nothing
    RR::RobustRestorer = get_RR(solver)

    foreach_column(copyto!, M, RR.x_ref, full(get_x(solver)))
    colmap!(RR.theta_ref, get_theta, M, get_c(solver))
    @masked M RR.D_R .= min.(one(T), one(T) ./ abs.(RR.x_ref))

    norm_c = colmap!(solver._work.v1, norm, M, get_c(solver), Inf)
    for b in M
        RR.mu_R[b] = max(solver.mu[b], norm_c[b])
        RR.tau_R[b] = max(get_opt(solver).tau_min, 1 - RR.mu_R[b])
        RR.zeta[b] = sqrt(RR.mu_R[b])
    end

    rho = get_opt(solver).rho
    populate_RR_nn!(RR.nn, get_c(solver), RR.mu_R, rho, M)
    @masked M begin
        RR.pp .= get_c(solver) .+ RR.nn
        RR.zp .= RR.mu_R ./ RR.pp
        RR.zn .= RR.mu_R ./ RR.nn
    end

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

