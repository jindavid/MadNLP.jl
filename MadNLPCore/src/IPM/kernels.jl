# Filter line search and restoration kernels

# Fields used only by the filter line search and the restoration phase.
const FILTER_FIELDS = (:theta_min, :theta_max, :ftype, :filter, :RR, :watchdog)

# The diagonal of the KKT system from the iterate and the regularization options of the solver
function set_aug_diagonal!(kkt::AbstractKKTSystem{T}, solver::AbstractMadNLPSolver{T}, M = allcolumns(solver)) where {T}
    opt = get_opt(solver)
    _set_aug_diagonal!(
        solver, kkt, M, opt.default_primal_regularization, -opt.default_dual_regularization,
        get_x_lr(solver), get_xl_r(solver), get_x_ur(solver), get_xu_r(solver), get_zl_r(solver), get_zu_r(solver),
    )
    return
end

# `set_aug_diagonal!(kkt, args..., M)`. Two KKT systems take square roots of the distances to the bounds
# and of the multipliers, which throw at a starting point outside its bounds: that ends its instance.
_set_aug_diagonal!(solver, kkt, M, args...) = set_aug_diagonal!(kkt, args..., M)
_set_aug_diagonal!(solver, kkt::Union{SparseUnreducedKKTSystem, ScaledSparseKKTSystem}, M, args...) =
    foreach_instance!(b -> set_aug_diagonal!(kkt, args..., b), solver, M)

function set_aug_diagonal!(kkt::ScaledSparseKKTSystem{T}, solver::AbstractMadNLPSolver{T}, M = allcolumns(solver)) where {T}
    foreach_column(fill!, M, kkt.reg, get_opt(solver).default_primal_regularization)
    foreach_column(fill!, M, kkt.du_diag, -get_opt(solver).default_dual_regularization)
    # Ensure l_diag and u_diag have only non negative entries
    @masked M begin
        kkt.l_diag .= get_x_lr(solver) .- get_xl_r(solver)   # (X - Xˡ)
        kkt.u_diag .= get_xu_r(solver) .- get_x_ur(solver)   # (Xᵘ - X)
    end
    foreach_column(copyto!, M, kkt.l_lower, get_zl_r(solver))
    foreach_column(copyto!, M, kkt.u_lower, get_zu_r(solver))
    return _set_aug_diagonal!(solver, kkt, M)
end

# Termination measures and the initial right-hand side of MadNLPSolver
# The arguments of the complementarity measures get_inf_compl, get_inf_compl_R and get_F
complementarity_args(solver::AbstractMadNLPSolver) =
    (get_x_lr(solver), get_xl_r(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver))
get_inf_barrier(solver::AbstractMadNLPSolver) = max(get_inf_pr(solver),get_inf_du(solver),get_inf_compl_mu(solver))
# Violation of the bounds l <= g <= u by g; zero inside them.
bound_violation(g, l, u) = max(l - g, g - u, zero(g))

"""
    get_inf_pr_orig(solver)

Primal infeasibility for the termination test. On equality rows it is |c|. On an inequality row
it is the larger of two quantities.
- The violation of the slack bounds by g(x) = c + s. Those bounds are the constraint bounds
  after scaling and the `bound_relax_factor` relaxation.
- The slack residual |c| weighted by the row's multiplier, |y| |c|.
A slack that lags g(x) inside the bounds therefore counts only as far as its multiplier makes it
matter. In particular, a slack held at its bound with a nonzero multiplier, while g(x) is inside,
still has to close the gap for the solve to stop.
"""
get_inf_pr_orig(solver::AbstractMadNLPSolver) = norm(inf_pr_orig_entries!(solver), Inf)
# The entries of the measure
function inf_pr_orig_entries!(solver::AbstractMadNLPSolver, M = allcolumns(solver))
    # _w3 is scratch between the steps of an iteration; _w1 holds a backup during restore!, and _w4
    # the residual of the refinement of an instance that waits (`held`)
    buf = dual(get__w3(solver))
    ind_ineq = get_ind_ineq(solver)
    c = _rows(get_c(solver), ind_ineq)
    y = _rows(get_y(solver), ind_ineq)
    s = slack(get_x(solver))
    @masked M begin
        buf .= get_c(solver)
        _rows(buf, ind_ineq) .= max.(
            bound_violation.(c .+ s, slack(get_xl(solver)), slack(get_xu(solver))),
            abs.(y) .* abs.(c),
        )
    end
    return buf
end

function set_initial_rhs!(solver::AbstractMadNLPSolver{T}, kkt::AbstractKKTSystem, M = allcolumns(solver)) where {T}
    f = primal(get_f(solver))
    zl = primal(get_zl(solver))
    zu = primal(get_zu(solver))
    px = primal(get_p(solver))
    @masked M px .= .-f .+ zl .- zu
    foreach_column(fill!, M, dual(get_p(solver)), zero(T))
    foreach_column(fill!, M, dual_lb(get_p(solver)), zero(T))
    foreach_column(fill!, M, dual_ub(get_p(solver)), zero(T))
    return
end

# The watchdog state, or `nothing` as long as no iteration has started the watchdog
watchdog_state(solver::AbstractMadNLPSolver) = get_watchdog(solver)
watchdog_active(solver::AbstractMadNLPSolver, b) =
    get_opt(solver).watchdog && (wd = watchdog_state(solver)) !== nothing && wd.in_watchdog[b]

get_theta(solver::AbstractMadNLPSolver) = get_theta(get_c(solver))
get_varphi(solver::AbstractMadNLPSolver) = get_varphi(get_obj_val(solver), get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), get_mu(solver))

# The functions of MadCore on the point of one solver, for a solver of one model: those of its instance
function only_instance(solver::MadNLPSolver)
    nbatch(solver) == 1 || throw(ArgumentError("the solver holds $(nbatch(solver)) instances: call the function on one of them, `instance(solver, b)`"))
    return instance(solver)
end
eval_f_wrapper(solver::MadNLPSolver{T}, x::PrimalVector{T}) where {T} = eval_f_wrapper(only_instance(solver), column(x, 1))
get_average_complementarity(solver::MadNLPSolver) = get_average_complementarity(only_instance(solver))
get_min_complementarity(solver::MadNLPSolver) = get_min_complementarity(only_instance(solver))
get_inf_compl(solver::MadNLPSolver{T}, sc::T; mu = get_mu(solver)) where {T} = get_inf_compl(only_instance(solver), sc; mu)
print_iter(solver::MadNLPSolver; is_resto = false) = print_iter(solver, allcolumns(solver); is_resto)
MadNLPExecutionStats(solver::MadNLPSolver) = MadNLPExecutionStats(only_instance(solver))
update!(stats::MadNLPExecutionStats, solver::MadNLPSolver) = update!(stats, only_instance(solver))

# The iteration line of each instance of the mask `M`. In a batch of several instances, where each
# sweep has a line at INFO level (print_sweep), it is at DEBUG level, after the number of the instance.
function print_iter(solver::MadNLPSolver, M; is_resto = false)
    _logs(get_logger(solver), is_single(solver) ? INFO : DEBUG) || return
    is_resto || colmap!(solver._work.inf_pr_orig, norm, M, inf_pr_orig_entries!(solver, M), Inf)
    for b in M
        print_iter(instance(solver, b); is_resto)
    end
    return
end
# Whether the logger prints messages of level `level`, on the screen or to its file
_logs(logger, level) = get_level(logger) <= level || (MadCore.get_file(logger) !== nothing && MadCore.get_file_level(logger) <= level)
const ITER_HEADER = "iter    objective    inf_pr   inf_du inf_compl lg(mu) lg(rg) alpha_pr ir ls"
function print_iter(solver::InstanceView; is_resto = false)
    single, b = is_single(getfield(solver, :solver)), getfield(solver, :b)
    obj_scale = get_cb(solver).obj_scale[]
    single && mod(get_cnt(solver).k, 10) == 0 && @info(get_logger(solver), ITER_HEADER)
    if is_resto
        RR = get_RR(solver)::RobustRestorer
        inf_du = RR.inf_du_R[b]
        inf_pr = RR.inf_pr_R[b]
        inf_compl = RR.inf_compl_R[b]
        mu = log10(RR.mu_R[b])
    else
        inf_du = get_inf_du(solver)
        inf_pr = getfield(solver, :solver)._work.inf_pr_orig[b]
        inf_compl = get_inf_compl(solver)
        mu = log10(get_mu(solver))
    end
    line = @sprintf(
        "%4i%s% 10.7e %6.2e %6.2e %7.2e %5.1f  %s  %6.2e %2i %2i%s",
        get_cnt(solver).k,is_resto ? "r" : " ",get_obj_val(solver)/obj_scale,
        inf_pr, inf_du, inf_compl, mu,
        # get_cnt(solver).k == 0 ? 0. : norm(primal(get_d(solver)),Inf),
        get_del_w(solver) == 0 ? "   - " : @sprintf("%5.1f",log(10,get_del_w(solver))),
        get_alpha(solver),
        get_cnt(solver).ir,
        get_cnt(solver).l,
        get_ftype(solver),
    )
    single ? @info(get_logger(solver), line) : @debug(get_logger(solver), @sprintf("%4i ", instance_index(solver)) * line)
    return
end

"""
    print_sweep(solver::MadNLPSolver, sweep; header = false)

The line of a sweep of a batch of several instances, at INFO level: the numbers of instances in the
regular phase, in a restoration phase or a rescue, and finished, and the largest primal and dual
infeasibility of those in the regular phase. With `header = true`, the header, every 10 sweeps, and
that of the iteration lines at DEBUG level.
"""
function print_sweep(solver::MadNLPSolver{T}, sweep; header::Bool = false) where {T}
    is_single(solver) && return
    logger = get_logger(solver)
    if header
        mod(sweep, 10) == 0 || return
        @info(logger, "sweep  regular  restoration  finished    inf_pr    inf_du")
        @debug(logger, "inst " * ITER_HEADER)
        return
    end
    regular = restoration = 0
    inf_pr = inf_du = zero(T)
    for b in allcolumns(solver)
        if solver.status[b] == REGULAR
            regular += 1
            inf_pr = max(inf_pr, solver._work.inf_pr_orig[b])
            inf_du = max(inf_du, solver.inf_du[b])
        elseif is_running(solver, b)
            restoration += 1
        end
    end
    finished = solver.n_started - regular - restoration
    measures = regular == 0 ? "       -         -" : @sprintf("%8.2e  %8.2e", inf_pr, inf_du)
    @info(logger, @sprintf("%5i  %7i  %11i  %8i  %s", sweep, regular, restoration, finished, measures))
    return
end

# The summary of a solve of a batch of several instances: a line per instance, or with a queue per
# status, with the numbers of some instances that are not solved, and the times
function print_batch_summary(solver::MadNLPSolver, stats, sweeps)
    logger = get_logger(solver)
    message(status) = "$(Base.text_colors[color_status(status)])$(get_status_output(status, get_opt(solver)))$(Base.text_colors[:normal])"
    @notice(logger, "")
    @notice(logger, "Number of sweeps........: $sweeps\n")
    if has_queue(solver)
        # (the results of the instances in the columns are not written yet)
        statuses = [s.status for s in stats]
        for b in allcolumns(solver)
            k = solver.instance_index[b]
            k > 0 && (statuses[k] = solver.status[b])
        end
        @notice(logger, "instances  status")
        for status in unique(statuses)
            instances = findall(==(status), statuses)
            numbers = join(first(instances, 5), ", ") * (length(instances) > 5 ? ", ..." : "")
            @notice(logger, @sprintf("%9i  %s", length(instances), message(status)) * (status == SOLVE_SUCCEEDED ? "" : " ($numbers)"))
        end
    else
        @notice(logger, "instance  iter       objective    inf_pr    inf_du  status")
        for b in allcolumns(solver)
            s = instance(solver, b)
            objective = get_obj_val(s) / get_cb(s).obj_scale[]
            @notice(logger, @sprintf("%8i  %4i  % 14.7e  %8.2e  %8.2e  %s", b, get_cnt(s).k, objective, get_inf_pr(s), get_inf_du(s), message(get_status(s))))
        end
    end
    @notice(logger, "")
    print_times(solver)
    return
end

# Robust restoration
function set_aug_RR!(kkt::AbstractKKTSystem, solver::AbstractMadNLPSolver, RR::RobustRestorer, M)
    @masked M begin
        kkt.reg .= get_opt(solver).default_primal_regularization .+ RR.zeta .* RR.D_R .^ 2
        kkt.du_diag .= .- get_opt(solver).default_dual_regularization .- RR.pp ./ RR.zp .- RR.nn ./ RR.zn
        kkt.l_diag .= get_xl_r(solver) .- get_x_lr(solver)
        kkt.u_diag .= get_x_ur(solver) .- get_xu_r(solver)
    end
    foreach_column(copyto!, M, kkt.l_lower, get_zl_r(solver))
    foreach_column(copyto!, M, kkt.u_lower, get_zu_r(solver))

    _set_aug_diagonal!(solver, kkt, M)
    return
end

function set_aug_RR!(kkt::ScaledSparseKKTSystem, solver::AbstractMadNLPSolver, RR::RobustRestorer, M)
    @masked M begin
        kkt.reg .= get_opt(solver).default_primal_regularization .+ RR.zeta .* RR.D_R .^ 2
        kkt.du_diag .= .- get_opt(solver).default_dual_regularization .- RR.pp ./ RR.zp .- RR.nn ./ RR.zn
        kkt.l_diag .= get_x_lr(solver) .- get_xl_r(solver)
        kkt.u_diag .= get_xu_r(solver) .- get_x_ur(solver)
    end
    foreach_column(copyto!, M, kkt.l_lower, get_zl_r(solver))
    foreach_column(copyto!, M, kkt.u_lower, get_zu_r(solver))

    _set_aug_diagonal!(solver, kkt, M)
    return
end

function set_f_RR!(solver::AbstractMadNLPSolver, RR::RobustRestorer, M)
    x = full(get_x(solver))
    @masked M RR.f_R .= RR.zeta .* RR.D_R .^ 2 .* (x .- RR.x_ref)
    return
end

# Set RHS RR
function set_aug_rhs_RR!(
        solver::AbstractMadNLPSolver, kkt::AbstractKKTSystem, RR::RobustRestorer, rho, M,
    )
    zl = full(get_zl(solver))
    zu = full(get_zu(solver))

    px = primal(get_p(solver))
    py = dual(get_p(solver))
    pzl = dual_lb(get_p(solver))
    pzu = dual_ub(get_p(solver))

    mu = RR.mu_R

    @masked M begin
        px .= .- RR.f_R .+ zl .- zu .- get_jacl(solver)
        py .= .- get_c(solver) .+ RR.pp .- RR.nn .+
            (mu .- (rho .- get_y(solver)) .* RR.pp) ./ RR.zp .-
            (mu .- (rho .+ get_y(solver)) .* RR.nn) ./ RR.zn

        pzl .= (get_xl_r(solver) .- get_x_lr(solver)) .* get_zl_r(solver) .+ mu
        pzu .= (get_xu_r(solver) .- get_x_ur(solver)) .* get_zu_r(solver) .- mu
    end

    return
end

# Set ifr
function set_aug_rhs_ifr!(solver::AbstractMadNLPSolver{T}, kkt::AbstractKKTSystem, p0::AbstractKKTVector, M) where {T}
    foreach_column(fill!, M, primal(p0), zero(T))
    foreach_column(fill!, M, dual_lb(p0), zero(T))
    foreach_column(fill!, M, dual_ub(p0), zero(T))
    wy = dual(p0)
    @masked M wy .= .- get_c(solver)
    return
end

function set_g_ifr!(solver::AbstractMadNLPSolver, g::AbstractArray, M)
    f = full(get_f(solver))
    x = full(get_x(solver))
    xl = full(get_xl(solver))
    xu = full(get_xu(solver))
    @masked M g .= f .- solver.mu ./ (x .- xl) .+ solver.mu ./ (xu .- x) .+ get_jacl(solver)
    return
end

# Finish RR
function finish_aug_solve_RR!(dpp, dnn, dzp, dzn, l, dl, pp, nn, zp, zn, mu_R, rho, M)
    @masked M begin
        dzp .= rho .- l .- dl .- zp
        dzn .= rho .+ l .+ dl .- zn
        dpp .= .- pp .+ mu_R ./ zp .- (pp ./ zp) .* dzp
        dnn .= .- nn .+ mu_R ./ zn .- (nn ./ zn) .* dzn
    end
    return
end

function _get_varphi(x1::T, x2::T, mu::T) where T
    x = x1 - x2
    if x < 0
        return T(Inf)
    else
        return -mu * log(x)
    end
end

function get_varphi(obj_val, x_lr, xl_r, xu_r, x_ur, mu)
    varphi = obj_val
    for ii in eachindex(x_lr)
        varphi += _get_varphi(x_lr[ii],xl_r[ii],mu)
    end
    for ii in eachindex(xu_r)
        varphi += _get_varphi(xu_r[ii],x_ur[ii],mu)
    end
    return varphi
end

function get_varphi_d(
    f::AbstractVector{T},
    x::AbstractVector{T},
    xl::AbstractVector{T},
    xu::AbstractVector{T},
    dx::AbstractVector{T},
    mu,
) where T
    varphi_d = zero(T)
    for ii in eachindex(f)
        varphi_d += (f[ii] - mu/(x[ii]-xl[ii]) + mu/(xu[ii]-x[ii])) * dx[ii]
    end
    return varphi_d
end

function get_obj_val_R(
    p::AbstractVector{T},
    n::AbstractVector{T},
    D_R::AbstractVector{T},
    x::AbstractVector{T},
    x_ref::AbstractVector{T},
    rho,
    zeta,
) where T
    obj_val_R = zero(T)
    for ii in eachindex(p)
        obj_val_R += rho*(p[ii]+n[ii])
    end
    for ii in eachindex(x)
        obj_val_R += zeta/2*D_R[ii]^2*(x[ii]-x_ref[ii])^2
    end
    return obj_val_R
end

@inline get_theta(c) = norm(c, 1)

function get_theta_R(
    c::AbstractVector{T},
    p::AbstractVector{T},
    n::AbstractVector{T},
) where T
    theta_R = zero(T)
    for ii in eachindex(c)
        theta_R += abs(c[ii]-p[ii]+n[ii])
    end
    return theta_R
end

function get_inf_pr_R(
    c::AbstractVector{T},
    p::AbstractVector{T},
    n::AbstractVector{T},
) where T
    inf_pr_R = zero(T)
    for ii in eachindex(c)
        inf_pr_R = max(inf_pr_R, abs(c[ii]-p[ii]+n[ii]))
    end
    return inf_pr_R
end

function get_inf_du_R(
    f_R::AbstractVector{T},
    l::AbstractVector{T},
    zl::AbstractVector{T},
    zu::AbstractVector{T},
    jacl::AbstractVector{T},
    zp::AbstractVector{T},
    zn::AbstractVector{T},
    rho,
    sd,
) where T
    inf_du_R = zero(T)
    for ii in eachindex(f_R)
        inf_du_R = max(inf_du_R, abs(f_R[ii]-zl[ii]+zu[ii]+jacl[ii]))
    end
    for ii in eachindex(l)
        inf_du_R = max(inf_du_R, abs(rho-l[ii]-zp[ii]), abs(rho+l[ii]-zn[ii]))
    end
    return inf_du_R / sd
end

function get_inf_compl_R(
    x_lr::SubVector{T, VT, VI},
    xl_r,
    zl_r,
    xu_r,
    x_ur,
    zu_r,
    pp,
    zp,
    nn,
    zn,
    mu_R,
    sc
) where {T, VT <: AbstractVector{T}, VI}
    inf_compl_R = zero(T)
    for ii in eachindex(x_lr)
        inf_compl_R = max(inf_compl_R, abs((x_lr[ii]-xl_r[ii])*zl_r[ii]-mu_R))
    end
    for ii in eachindex(xu_r)
        inf_compl_R = max(inf_compl_R, abs((xu_r[ii]-x_ur[ii])*zu_r[ii]-mu_R))
    end
    for ii in eachindex(pp)
        inf_compl_R = max(inf_compl_R, abs(pp[ii]*zp[ii]-mu_R))
    end
    for ii in eachindex(nn)
        inf_compl_R = max(inf_compl_R, abs(nn[ii]*zn[ii]-mu_R))
    end
    return inf_compl_R / sc
end

function get_alpha_max_R(
    x::AbstractVector{T},
    xl::AbstractVector{T},
    xu::AbstractVector{T},
    dx::AbstractVector{T},
    pp::AbstractVector{T},
    dpp::AbstractVector{T},
    nn::AbstractVector{T},
    dnn::AbstractVector{T},
    tau_R,
) where T
    alpha_max_R = one(T)
    for ii in eachindex(x)
        candidate = if dx[ii] < 0
            (-x[ii]+xl[ii])*tau_R/dx[ii]
        elseif dx[ii] > 0
            (-x[ii]+xu[ii])*tau_R/dx[ii]
        else
            T(Inf)
        end
        alpha_max_R = min(alpha_max_R, candidate)
    end
    for ii in eachindex(pp)
        alpha_max_R = min(alpha_max_R, dpp[ii] < 0 ? -pp[ii]*tau_R/dpp[ii] : T(Inf))
    end
    for ii in eachindex(nn)
        alpha_max_R = min(alpha_max_R, dnn[ii] < 0 ? -nn[ii]*tau_R/dnn[ii] : T(Inf))
    end
    return alpha_max_R
end

function get_alpha_z_R(
    zl_r::SubVector{T, VT, VI},
    zu_r,
    dzl,
    dzu,
    zp,
    dzp,
    zn,
    dzn,
    tau_R,
) where {T, VT <: AbstractVector{T}, VI}
    alpha_z_R = one(T)
    for ii in eachindex(dzl)
        alpha_z_R = min(alpha_z_R, dzl[ii] < 0.0 ? -zl_r[ii]*tau_R/dzl[ii] : T(Inf))
    end
    for ii in eachindex(dzu)
        alpha_z_R = min(alpha_z_R, dzu[ii] < 0.0 ? -zu_r[ii]*tau_R/dzu[ii] : T(Inf))
    end
    for ii in eachindex(dzp)
        alpha_z_R = min(alpha_z_R, dzp[ii] < 0.0 ? -zp[ii]*tau_R/dzp[ii] : T(Inf))
    end
    for ii in eachindex(dzn)
        alpha_z_R = min(alpha_z_R, dzn[ii] < 0.0 ? -zn[ii]*tau_R/dzn[ii] : T(Inf))
    end
    return alpha_z_R
end

function get_varphi_R(
    obj_val,
    x_lr::SubVector{T, VT, VI},
    xl_r,
    xu_r,
    x_ur,
    pp,
    nn,
    mu_R,
)  where {T, VT <: AbstractVector{T}, VI}
    varphi_R = obj_val
    for ii in eachindex(x_lr)
        d = x_lr[ii] - xl_r[ii]
        varphi_R -= d < 0.0 ? T(Inf) : mu_R * log(d)
    end
    for ii in eachindex(xu_r)
        d = xu_r[ii] - x_ur[ii]
        varphi_R -= d < 0.0 ? T(Inf) : mu_R * log(d)
    end
    for ii in eachindex(pp)
        varphi_R -= pp[ii] < 0.0 ? T(Inf) : mu_R*log(pp[ii])
    end
    for ii in eachindex(nn)
        varphi_R -= nn[ii] < 0.0 ? T(Inf) : mu_R*log(nn[ii])
    end
    return varphi_R
end

function get_F(
    c::AbstractVector{T},
    f,
    zl,
    zu,
    jacl,
    x_lr,
    xl_r,
    zl_r,
    xu_r,
    x_ur,
    zu_r,
    mu,
) where T
    # NOTE: Does not allocate
    F1 = mapreduce(
        abs,
        +,
        c;
        init = zero(T)
    )

    F2 = zero(T)
    for ii in eachindex(f)
        F2 += abs(f[ii]-zl[ii]+zu[ii]+jacl[ii])
    end

    F3 = zero(T)
    for ii in eachindex(x_lr)
        F3 += (x_lr[ii] >= xl_r[ii] && zl_r[ii] >= 0) ? abs((x_lr[ii]-xl_r[ii])*zl_r[ii]-mu) : T(Inf)
    end

    F4 = zero(T)
    for ii in eachindex(xu_r)
        F4 += (xu_r[ii] >= x_ur[ii] && zu_r[ii] >= 0) ? abs((xu_r[ii]-x_ur[ii])*zu_r[ii]-mu) : T(Inf)
    end

    return F1 + F2 + F3 + F4
end

function get_varphi_d_R(
    f_R::AbstractVector{T},
    x::AbstractVector{T},
    xl::AbstractVector{T},
    xu::AbstractVector{T},
    dx::AbstractVector{T},
    pp::AbstractVector{T},
    nn::AbstractVector{T},
    dpp::AbstractVector{T},
    dnn::AbstractVector{T},
    mu_R,
    rho,
) where T
    varphi_d = zero(T)
    for ii in eachindex(f_R)
        varphi_d += (f_R[ii] - mu_R/(x[ii]-xl[ii]) + mu_R/(xu[ii]-x[ii])) * dx[ii]
    end
    for ii in eachindex(pp)
        varphi_d += (rho - mu_R/pp[ii]) * dpp[ii]
    end
    for ii in eachindex(nn)
        varphi_d += (rho - mu_R/nn[ii]) * dnn[ii]
    end
    return varphi_d
end

function get_rel_search_norm(x::AbstractVector{T}, dx::AbstractVector{T}) where T
    rel_search_norm = zero(T)
    for ii in eachindex(x)
        rel_search_norm = max(rel_search_norm, abs(dx[ii]) / (one(T) + abs(x[ii])))
    end
    return rel_search_norm
end

function get_alpha_min(
    theta,
    varphi_d,
    theta_min,
    gamma_theta,
    gamma_phi,
    alpha_min_frac,
    del,
    s_theta,
    s_phi,
)
    if varphi_d<0
        if theta<=theta_min
            return alpha_min_frac*min(
                gamma_theta,gamma_phi*theta/(-varphi_d),
                del*theta^s_theta/(-varphi_d)^s_phi,
            )
        else
            return alpha_min_frac*min(
                gamma_theta,
                -gamma_phi*theta/varphi_d,
            )
        end
    else
        return alpha_min_frac*gamma_theta
    end
end

function is_switching(varphi_d, alpha, s_phi, del, theta, s_theta)
    return (varphi_d < 0) && (alpha*(-varphi_d)^s_phi > del*theta^s_theta)
end

function is_armijo(varphi_trial, varphi, eta_phi, alpha, varphi_d)
    return (varphi_trial <= varphi + eta_phi*alpha*varphi_d)
end

function is_sufficient_progress(theta_trial::T, theta, gamma_theta, varphi_trial, varphi, gamma_phi, has_constraints) where T
    (has_constraints && ((theta_trial<=(1-gamma_theta)*theta+10*eps(T)*abs(theta))) || ((varphi_trial<=varphi-gamma_phi*theta +10*eps(T)*abs(varphi))))
end

function augment_filter!(filter, theta, varphi, gamma_theta, gamma_phi)
    return push!(filter, ((1 - gamma_theta) * theta, varphi - gamma_phi * theta))
end

function is_filter_acceptable(filter, theta, varphi)
    !isnan(theta) || return false
    !isinf(theta) || return false
    !isnan(varphi) || return false
    !isinf(varphi) || return false

    for (theta_F,varphi_F) in filter
        theta <= theta_F || varphi <= varphi_F || return false
    end
    return true
end

function is_barr_obj_rapid_increase(varphi::T, varphi_trial, obj_max_inc) where T
    return (varphi_trial >= varphi) && (log10(varphi_trial-varphi) > obj_max_inc + max(one(T), log10(abs(varphi))))
end

function get_ftype(filter,theta,theta_trial,varphi,varphi_trial,switching_condition,armijo_condition,
                   theta_min,obj_max_inc,gamma_theta,gamma_phi,has_constraints)
    is_filter_acceptable(filter,theta_trial,varphi_trial) || return " "
    !is_barr_obj_rapid_increase(varphi,varphi_trial,obj_max_inc) || return " "

    if theta <= theta_min && switching_condition
        armijo_condition && return "f"
    else
        is_sufficient_progress(
            theta_trial,theta,gamma_theta,varphi_trial,varphi,gamma_phi,has_constraints) && return "h"
    end

    return " "
end

function populate_RR_nn!(nn, c, mu, rho, M)
    @masked M nn .= (mu .- rho .* c) ./ (2 .* rho) .+ sqrt.(((mu .- rho .* c) ./ (2 .* rho)) .^ 2 .+ mu .* c ./ (2 .* rho))
    return
end
