# Filter line search and restoration kernels

# Fields used only by the filter line search and the restoration phase.
const FILTER_FIELDS = (:theta_min, :theta_max, :ftype, :filter, :RR, :watchdog)

# The diagonal of the KKT system from the iterate and the regularization options of the solver
function set_aug_diagonal!(kkt::AbstractKKTSystem{T}, solver::AbstractMadNLPSolver{T}, M = allcolumns(solver)) where {T}
    foreach_column(fill!, M, kkt.reg, get_opt(solver).default_primal_regularization)
    foreach_column(fill!, M, kkt.du_diag, -get_opt(solver).default_dual_regularization)
    @masked M begin
        kkt.l_diag .= get_xl_r(solver) .- get_x_lr(solver)   # (Xˡ - X)
        kkt.u_diag .= get_x_ur(solver) .- get_xu_r(solver)   # (X - Xᵘ)
    end
    foreach_column(copyto!, M, kkt.l_lower, get_zl_r(solver))
    foreach_column(copyto!, M, kkt.u_lower, get_zu_r(solver))

    foreach_column(set_aug_diagonal!, M, kkt)
    return
end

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
    return foreach_column(set_aug_diagonal!, M, kkt)
end

# y .+= a .* x on the vectors of one instance: the step of the bound multipliers, a broadcast
# (axpy! would fuse the multiplication and the addition)
_add_scaled!(y, a, x) = (y .+= a .* x; y)

# Termination measures and the initial right-hand side of MadNLPSolver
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
get_inf_pr_orig(solver::AbstractMadNLPSolver) = get_inf_pr_orig(_inf_pr_orig_args(solver)...)
# The entries of the measure of each instance of the mask `M` (in a buffer); then the measure of
# instance `b` is the norm of its column of the buffer (`_inf_pr_orig_buffer`).
inf_pr_orig_entries!(solver::AbstractMadNLPSolver, M) = foreach_column(_inf_pr_orig_entries!, M, _inf_pr_orig_args(solver)...)
# _w4 is scratch outside a linear solve; _w1 holds a backup during restore!
_inf_pr_orig_buffer(solver) = dual(get__w4(solver))
_inf_pr_orig_args(solver) = (
    _inf_pr_orig_buffer(solver), get_c(solver), get_y(solver),
    slack(get_x(solver)), slack(get_xl(solver)), slack(get_xu(solver)), get_ind_ineq(solver),
)
# the measure of one instance, computed in `buf`
get_inf_pr_orig(buf, c, y, s, xl_s, xu_s, ind_ineq) = norm(_inf_pr_orig_entries!(buf, c, y, s, xl_s, xu_s, ind_ineq), Inf)
function _inf_pr_orig_entries!(buf, c, y, s, xl_s, xu_s, ind_ineq)
    copyto!(buf, c)
    c = view(c, ind_ineq)
    y = view(y, ind_ineq)
    view(buf, ind_ineq) .= max.(
        bound_violation.(c .+ s, xl_s, xu_s),
        abs.(y) .* abs.(c),
    )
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

# The watchdog state, or `nothing` for a solver type without a `watchdog` field, which then
# runs without the watchdog.
watchdog_state(solver::AbstractMadNLPSolver) =
    hasfield(typeof(solver), :watchdog) ? get_watchdog(solver) : nothing
watchdog_active(solver::AbstractMadNLPSolver, b) =
    get_opt(solver).watchdog && (wd = watchdog_state(solver)) !== nothing && wd.in_watchdog[b]

get_theta(solver::AbstractMadNLPSolver) = get_theta(get_c(solver))
get_varphi(solver::AbstractMadNLPSolver) = get_varphi(get_obj_val(solver), get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), get_mu(solver))

# The iteration line of each instance of the mask `M`. In a batch of several instances, the line
# of an instance is at DEBUG level, after its number, and each sweep has a line at INFO level
# (print_sweep); the measures of the lines are computed only for a log at DEBUG level.
function print_iter(solver::MadNLPSolver, M; is_resto = false)
    nbatch(solver) > 1 && !_logs(get_logger(solver), DEBUG) && return
    for b in M
        print_iter(instance(solver, b); is_resto)
    end
    return
end
# whether the logger prints messages of level `level`, on the screen or to its file
_logs(logger, level) = get_level(logger) <= level || (MadCore.get_file(logger) !== nothing && MadCore.get_file_level(logger) <= level)
const ITER_HEADER = "iter    objective    inf_pr   inf_du inf_compl lg(mu) lg(rg) alpha_pr ir ls"
function print_iter(solver::InstanceView; is_resto = false)
    single = nbatch(getfield(solver, :solver)) == 1
    obj_scale = get_cb(solver).obj_scale[]
    single && mod(get_cnt(solver).k, 10) == 0 && @info(get_logger(solver), ITER_HEADER)
    if is_resto
        RR, b = get_RR(solver)::RobustRestorer, getfield(solver, :b)
        inf_du = RR.inf_du_R[b]
        inf_pr = RR.inf_pr_R[b]
        inf_compl = RR.inf_compl_R[b]
        mu = log10(RR.mu_R[b])
    else
        inf_du = get_inf_du(solver)
        inf_pr = get_inf_pr_orig(solver)
        inf_compl = get_inf_compl(solver)
        mu = log10(get_mu(solver))
    end
    if single
        @info(get_logger(solver), iter_line(solver, is_resto, obj_scale, inf_pr, inf_du, inf_compl, mu))
    else
        @debug(get_logger(solver), @sprintf("%4i ", getfield(solver, :b)) * iter_line(solver, is_resto, obj_scale, inf_pr, inf_du, inf_compl, mu))
    end
    return
end
iter_line(solver, is_resto, obj_scale, inf_pr, inf_du, inf_compl, mu) = @sprintf(
    "%4i%s% 10.7e %6.2e %6.2e %7.2e %5.1f  %s  %6.2e %2i %2i%s",
    get_cnt(solver).k, is_resto ? "r" : " ", get_obj_val(solver) / obj_scale, inf_pr, inf_du, inf_compl, mu,
    get_del_w(solver) == 0 ? "   - " : @sprintf("%5.1f", log(10, get_del_w(solver))),
    get_alpha(solver), get_cnt(solver).ir, get_cnt(solver).l, get_ftype(solver),
)

"""
    print_sweep(solver::MadNLPSolver, sweep; header = false)

The line of sweep `sweep` of a batch of several instances, at INFO level: the numbers of
instances in the regular phase, in a restoration phase and finished, and the largest primal and
dual infeasibility (those of the iteration lines) of the instances in the regular phase. With
`header = true`, before the sweep, the header, every 10 sweeps, and that of the iteration lines
of the instances, at DEBUG level. A solver of one instance logs its iterations only.
"""
function print_sweep(solver::MadNLPSolver{T}, sweep; header::Bool = false) where {T}
    nbatch(solver) == 1 && return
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
        elseif solver.status[b] in (RESTORE, ROBUST)
            restoration += 1
        end
    end
    @info(logger, sweep_line(sweep, regular, restoration, nbatch(solver) - regular - restoration, inf_pr, inf_du))
    return
end
# without measures when no instance is in the regular phase
function sweep_line(sweep, regular, restoration, finished, inf_pr, inf_du)
    measures = regular == 0 ? "       -         -" : @sprintf("%8.2e  %8.2e", inf_pr, inf_du)
    return @sprintf("%5i  %7i  %11i  %8i  ", sweep, regular, restoration, finished) * measures
end

# The summary of a solve of a batch of several instances: a line per instance (its iterations,
# objective, primal and dual infeasibility and status), and the times of the batch.
function print_batch_summary(solver::MadNLPSolver, sweeps)
    logger = get_logger(solver)
    @notice(logger, "")
    @notice(logger, "Number of sweeps........: $sweeps\n")
    @notice(logger, "instance  iter       objective    inf_pr    inf_du  status")
    for b in allcolumns(solver)
        s = instance(solver, b)
        status = get_status(s)
        objective = get_obj_val(s) / get_cb(s).obj_scale[]
        message = "$(Base.text_colors[color_status(status)])$(get_status_output(status, get_opt(solver)))$(Base.text_colors[:normal])"
        @notice(logger, @sprintf("%8i  %4i  % 14.7e  %8.2e  %8.2e  %s", b, get_cnt(s).k, objective, get_inf_pr(s), get_inf_du(s), message))
    end
    @notice(logger, "")
    print_times(solver)
    return
end

# Robust restoration
function set_aug_RR!(kkt::AbstractKKTSystem, solver::AbstractMadNLPSolver, RR::RobustRestorer, M)
    foreach_column(_set_reg_RR!, M, kkt.reg, get_opt(solver).default_primal_regularization, RR.zeta, RR.D_R)
    @masked M kkt.du_diag .= .- get_opt(solver).default_dual_regularization .- RR.pp ./ RR.zp .- RR.nn ./ RR.zn
    foreach_column(copyto!, M, kkt.l_lower, get_zl_r(solver))
    foreach_column(copyto!, M, kkt.u_lower, get_zu_r(solver))
    @masked M begin
        kkt.l_diag .= get_xl_r(solver) .- get_x_lr(solver)
        kkt.u_diag .= get_x_ur(solver) .- get_xu_r(solver)
    end

    foreach_column(set_aug_diagonal!, M, kkt)
    return
end

function set_aug_RR!(kkt::ScaledSparseKKTSystem, solver::AbstractMadNLPSolver, RR::RobustRestorer, M)
    foreach_column(_set_reg_RR!, M, kkt.reg, get_opt(solver).default_primal_regularization, RR.zeta, RR.D_R)
    @masked M kkt.du_diag .= .- get_opt(solver).default_dual_regularization .- RR.pp ./ RR.zp .- RR.nn ./ RR.zn
    foreach_column(copyto!, M, kkt.l_lower, get_zl_r(solver))
    foreach_column(copyto!, M, kkt.u_lower, get_zu_r(solver))
    @masked M begin
        kkt.l_diag .= get_x_lr(solver) .- get_xl_r(solver)
        kkt.u_diag .= get_xu_r(solver) .- get_x_ur(solver)
    end

    foreach_column(set_aug_diagonal!, M, kkt)
    return
end

# the primal regularization of the restoration phase, of one instance
_set_reg_RR!(reg, r, zeta, D_R) = (reg .= r .+ zeta .* D_R .^ 2; reg)
# the duals of the slacks of the restoration phase at its start, of one instance
_set_RR_duals!(zp, zn, pp, nn, mu) = (zp .= mu ./ pp; zn .= mu ./ nn; nothing)
# the gradient of the proximal term of the restoration phase, of one instance
_set_f_R!(f_R, zeta, D_R, x, x_ref) = (f_R .= zeta .* D_R .^ 2 .* (x .- x_ref); nothing)
# the constraint rows of the right-hand side of the restoration phase, of one instance
_set_rhs_RR!(py, c, y, pp, nn, zp, zn, mu, rho) = (
    py .= .- c .+ pp .- nn .+
        (mu .- (rho .- y) .* pp) ./ zp .-
        (mu .- (rho .+ y) .* nn) ./ zn; nothing
)
# the right-hand side of the next second-order correction, c_soc <- alpha_soc * c_soc + c(x_soc),
# of one instance
_update_c_soc!(c_soc, alpha, c_trial) = (c_soc .= alpha .* c_soc .+ c_trial; nothing)
# the gradient of the barrier problem in the inertia-free test, of one instance
_set_g_ifr!(g, f, x, xl, xu, jacl, mu) = (g .= f .- mu ./ (x .- xl) .+ mu ./ (xu .- x) .+ jacl; nothing)

function set_f_RR!(solver::AbstractMadNLPSolver, RR::RobustRestorer, M)
    foreach_column(_set_f_R!, M, RR.f_R, RR.zeta, RR.D_R, full(get_x(solver)), RR.x_ref)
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

    @masked M px .= .- RR.f_R .+ zl .- zu .- get_jacl(solver)
    foreach_column(_set_rhs_RR!, M, py, get_c(solver), get_y(solver), RR.pp, RR.nn, RR.zp, RR.zn, RR.mu_R, rho)

    foreach_column(
        _set_compl_rhs!, M, pzl, pzu,
        get_xl_r(solver), get_x_lr(solver), get_zl_r(solver), get_xu_r(solver), get_x_ur(solver), get_zu_r(solver), RR.mu_R,
    )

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
    return foreach_column(_set_g_ifr!, M, g, f, x, xl, xu, get_jacl(solver), solver.mu)
end

# Finish RR
function finish_aug_solve_RR!(dpp, dnn, dzp, dzn, l, dl, pp, nn, zp, zn, mu_R, rho)
    dzp .= rho .- l .- dl .- zp
    dzn .= rho .+ l .+ dl .- zn
    dpp .= .- pp .+ mu_R ./zp .- (pp./zp) .* dzp
    dnn .= .- nn .+ mu_R ./zn .- (nn./zn) .* dzn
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

function populate_RR_nn!(nn, c, mu, rho)
    for ii in eachindex(nn)
        nn[ii] = (mu - rho*c[ii])/(2*rho)+ sqrt(((mu-rho*c[ii])/(2*rho))^2 + mu*c[ii]/(2*rho))
    end
end
