function RobustRestorer(solver::AbstractMadNLPSolver{T}) where {T}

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
    )
end

const RESTO_Z0 = IdDict{Any, Any}()

# IPOPT's bound-multiplier update after a successful restoration phase (MinC_1NrmRestorationPhase,
# ComputeBoundMultiplierStep): the primal change over the whole restoration phase is taken as the Newton step for
# the complementarity z s = mu of the original problem, dz = mu/s0 - z0 s/s0 (s0, z0 at the start of the restoration
# phase, s now), cut by the fraction to the boundary; all bound multipliers reset to 1 if the largest exceeds 1000
# (bound_mult_reset_threshold). Without it the multipliers left by the restoration iterations (barrier mu_R) go
# back into the original problem (case6468_rte: 541 boundary-limited iterations at mu = 0.1, IPOPT 109).
function _resto_bound_mult_update!(solver::AbstractMadNLPSolver{T}) where {T}
    haskey(RESTO_Z0, solver) || return nothing
    xl0, xu0, zl0, zu0, mu = RESTO_Z0[solver]
    delete!(RESTO_Z0, solver)
    tau = get_tau(solver)
    sl0 = xl0 .- get_xl_r(solver); sl = get_x_lr(solver) .- get_xl_r(solver)
    su0 = get_xu_r(solver) .- xu0;  su = get_xu_r(solver) .- get_x_ur(solver)
    dzl = mu ./ sl0 .- zl0 .* sl ./ sl0
    dzu = mu ./ su0 .- zu0 .* su ./ su0
    alpha = one(T)
    isempty(dzl) || (alpha = min(alpha, mapreduce((z, d) -> d < 0 ? tau * z / (-d) : one(T), min, zl0, dzl; init = one(T))))
    isempty(dzu) || (alpha = min(alpha, mapreduce((z, d) -> d < 0 ? tau * z / (-d) : one(T), min, zu0, dzu; init = one(T))))
    get_zl_r(solver) .= zl0 .+ alpha .* dzl
    get_zu_r(solver) .= zu0 .+ alpha .* dzu
    zmax = max(isempty(zl0) ? zero(T) : maximum(get_zl_r(solver)), isempty(zu0) ? zero(T) : maximum(get_zu_r(solver)))
    if zmax > 1000   # bound_mult_reset_threshold
        fill!(get_zl_r(solver), one(T))
        fill!(get_zu_r(solver), one(T))
    end
    return nothing
end

function initialize_robust_restorer!(solver::AbstractMadNLPSolver{T}) where {T}
    @trace(get_logger(solver),"Initializing restoration phase variables.")
    get_RR(solver) == nothing && (set_RR!(solver, RobustRestorer(solver)))
    # Explicitly type otherwise we get type instability because compiler can't know RR != nothing
    RR::RobustRestorer = get_RR(solver)

    copyto!(RR.x_ref, full(get_x(solver)))
    RR.theta_ref = get_theta(get_c(solver))
    # keep the bound slacks and multipliers at the start of the restoration phase for IPOPT's bound-multiplier update
    # when it returns (_resto_bound_mult_update!)
    RESTO_Z0[solver] = (copy(get_x_lr(solver)), copy(get_x_ur(solver)), copy(get_zl_r(solver)),
                        copy(get_zu_r(solver)), get_mu(solver))
    RR.D_R .= min.(one(T), one(T) ./ abs.(RR.x_ref))

    RR.mu_R = max(get_mu(solver), norm(get_c(solver), Inf))
    RR.tau_R= max(get_opt(solver).tau_min,1-RR.mu_R)
    RR.zeta = sqrt(RR.mu_R)

    rho = get_opt(solver).rho
    mu = RR.mu_R
    populate_RR_nn!(RR.nn, get_c(solver), mu, rho)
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

