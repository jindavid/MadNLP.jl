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

    f_R = similar(get_y(solver), get_n(solver))
    x_ref = similar(get_y(solver), get_n(solver))
    D_R = similar(get_y(solver), get_n(solver))
    pp = similar(get_y(solver), get_m(solver))
    nn = similar(get_y(solver), get_m(solver))
    pp_trial = similar(get_y(solver), get_m(solver))
    nn_trial = similar(get_y(solver), get_m(solver))

    nn = similar(get_y(solver), get_m(solver))
    zp = similar(get_y(solver), get_m(solver))
    zn = similar(get_y(solver), get_m(solver))
    dpp= similar(get_y(solver), get_m(solver))
    dnn= similar(get_y(solver), get_m(solver))
    dzp= similar(get_y(solver), get_m(solver))
    dzn= similar(get_y(solver), get_m(solver))
    pp_trial = similar(get_y(solver), get_m(solver))
    nn_trial = similar(get_y(solver), get_m(solver))

    return RobustRestorer(
        zero(T), 
        f_R, 
        x_ref, 
        zero(T), 
        D_R, 
        zero(T), 
        pp, 
        nn, 
        zp, zn, 
        dpp, dnn, dzp, dzn, 
        pp_trial, 
        nn_trial, 
        zero(T), zero(T), zero(T), zero(T), zero(T), zero(T), 
        Tuple{T, T}[], 
        0,
        0,
        false,
        similar(get_y(solver), get_n(solver)),
        similar(get_y(solver), get_m(solver)),
        similar(get_y(solver), get_n(solver)),
        similar(get_y(solver), get_n(solver)),
        similar(get_y(solver), get_n(solver)),
        # Gauss-Newton workspaces, empty unless that method is selected
        similar(get_y(solver), ngn),
        similar(get_y(solver), ngn),
        similar(get_y(solver), ngn),
        similar(get_y(solver), ngn),
        similar(get_y(solver), mgn),
        similar(get_y(solver), mgn),
    )
end

function initialize_robust_restorer!(solver::AbstractMadNLPSolver{T}) where {T}
    @trace(get_logger(solver),"Initializing restoration phase variables.")
    get_RR(solver) == nothing && (set_RR!(solver, RobustRestorer(solver)))
    # Explicitly type otherwise we get type instability because compiler can't know RR != nothing
    RR::RobustRestorer = get_RR(solver)

    copyto!(RR.x_ref, full(get_x(solver)))
    RR.theta_ref = get_theta(get_c(solver))
    RR.D_R .= min.(one(T), one(T) ./ abs.(RR.x_ref))

    RR.mu_R = max(get_mu(solver), norm(get_c(solver), Inf))
    RR.tau_R= max(get_opt(solver).tau_min,1-RR.mu_R)
    RR.zeta = sqrt(RR.mu_R)

    rho = get_opt(solver).rho
    mu = RR.mu_R
    populate_RR_nn!(RR.nn, get_c(solver), mu, rho, allcolumns(solver))
    RR.pp .= get_c(solver) .+ RR.nn
    RR.zp .= RR.mu_R ./ RR.pp
    RR.zn .= RR.mu_R ./ RR.nn

    RR.obj_val_R = get_obj_val_R(RR.pp,RR.nn,RR.D_R,full(get_x(solver)),RR.x_ref,get_opt(solver).rho,RR.zeta)
    fill!(RR.f_R, zero(T))
    empty!(RR.filter)
    push!(RR.filter, (get_theta_max(solver),-Inf))

    fill!(get_y(solver), zero(T))
    get_zl_r(solver) .= min.(get_opt(solver).rho, get_zl_r(solver))
    get_zu_r(solver) .= min.(get_opt(solver).rho, get_zu_r(solver))
    # fill!(get_zl_r(solver), one(T)) # Experimental
    # fill!(get_zu_r(solver), one(T)) # Experimental
    
    get_cnt(solver).t = 0

    # misc
    set_del_w!(solver, zero(T))
end

