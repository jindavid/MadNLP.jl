# The reductions and per-column calls of MadNLPCore (IPM/kernels.jl) on the columns of a batch of
# several instances on a GPU: one kernel for all instances (MadCore.reduce_columns!,
# MadCore.masked_broadcast!), with the operations of the GPU methods for one instance.
import MadCore
import MadNLPCore: get_theta, _add_scaled!, _get_varphi, bound_violation
import MadCore: BatchMatrix, BatchVector, ColumnReductions, colmap!, column_reductions, foreach_column, reduce_columns!, masked_broadcast!, dual_inf_perturbation!
import LinearAlgebra: norm

const GPUColumns{T} = BatchMatrix{T, <:Union{AbstractGPUMatrix{T}, SubArray{T, 2, <:AbstractGPUArray{T}}}}
_value(x, b) = x
_value(v::BatchVector, b) = v[b]
_broadcast(f, args...) = Base.Broadcast.broadcasted(f, args...)

column_reductions(::typeof(get_theta), c::GPUColumns) = column_reductions(norm, c, 1)

column_reductions(::typeof(get_varphi), obj_val, x_lr::GPUColumns{T}, xl_r, xu_r, x_ur, mu) where {T} = ColumnReductions(
    x_lr,
    (
        (+, zero(T), (x1, x2, mu) -> _get_varphi(x1, x2, mu), x_lr, xl_r, mu),
        (+, zero(T), (x1, x2, mu) -> _get_varphi(x1, x2, mu), xu_r, x_ur, mu),
    ),
    (r, b) -> _value(obj_val, b) + r[1] + r[2],
)

column_reductions(::typeof(get_varphi_d), f::GPUColumns{T}, x, xl, xu, dx, mu) where {T} = ColumnReductions(
    f, ((+, zero(T), (f, x, xl, xu, dx, mu) -> (f - mu / (x - xl) + mu / (xu - x)) * dx, f, x, xl, xu, dx, mu),), (r, b) -> r[1],
)

column_reductions(::typeof(get_rel_search_norm), x::GPUColumns{T}, dx) where {T} =
    ColumnReductions(x, ((max, zero(T), (x, dx) -> abs(dx) / (one(T) + abs(x)), x, dx),), (r, b) -> r[1])

# as the method for one instance, with `buf` a batch of the constraint rows
function foreach_column(::typeof(MadNLPCore._inf_pr_orig_entries!), M, buf::GPUColumns{T}, c::GPUColumns, y, s, xl_s, xu_s, ind_ineq) where {T}
    masked_broadcast!(M, buf, _broadcast(identity, c))
    masked_broadcast!(
        M, MadCore._rows(buf.data, ind_ineq),
        _broadcast((c, s, l, u, y) -> max(bound_violation(c + s, l, u), abs(y) * abs(c)), MadCore._rows(c.data, ind_ineq), s, xl_s, xu_s, MadCore._rows(y.data, ind_ineq)),
    )
    return
end

foreach_column(::typeof(_add_scaled!), M, y::GPUColumns, a, x::GPUColumns) =
    masked_broadcast!(M, y, _broadcast((y, a, x) -> y + a * x, y, a, x))

# The trial point of the line search (line_search.jl) in one kernel
foreach_column(::typeof(MadNLPCore._trial_point!), M, x_trial::MadCore.PrimalVector{T, <:GPUColumns{T}}, x, alpha, d) where {T} =
    masked_broadcast!(M, MadCore.full(x_trial), _broadcast(muladd, alpha, MadCore.primal(d), MadCore.full(x)))

# The quality function of the barrier update (barrier.jl)
foreach_column(::typeof(MadNLPCore._combine_steps!), M, d::GPUColumns, step_aff::GPUColumns, sigma, step_cen::GPUColumns) =
    masked_broadcast!(M, d, _broadcast((a, s, c) -> a + s * c, step_aff, sigma, step_cen))
column_reductions(::typeof(MadNLPCore._quality_compl_lb), x_lr::GPUColumns{T}, xl_r, dx_lr, zl_r, dzl, alpha_pr, alpha_du) where {T} = ColumnReductions(
    x_lr, ((+, zero(T), (x, xl, dx, z, dz, ap, ad) -> ((x + ap * dx - xl) * (z + ad * dz))^2, x_lr, xl_r, dx_lr, zl_r, dzl, alpha_pr, alpha_du),), (r, b) -> r[1],
)
column_reductions(::typeof(MadNLPCore._quality_compl_ub), x_ur::GPUColumns{T}, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du) where {T} = ColumnReductions(
    x_ur, ((+, zero(T), (x, xu, dx, z, dz, ap, ad) -> ((xu - x - ap * dx) * (z + ad * dz))^2, x_ur, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du),), (r, b) -> r[1],
)
function foreach_column(::typeof(MadNLPCore._set_centering_rhs!), M, pzl::GPUColumns, pzu::GPUColumns, mu)
    masked_broadcast!(M, pzl, _broadcast(identity, mu))
    masked_broadcast!(M, pzu, _broadcast(-, mu))
    return
end

#=
    The restoration phases (restoration.jl, kernels.jl) and the second-order correction
    (solver.jl), as the GPU methods for one instance (restoration.jl of this extension)
=#
_slack_step(d, z, tau) = d < 0 ? -z * tau / d : oftype(z, Inf)
_log_barrier(x, mu) = x < 0 ? oftype(x, Inf) : mu * log(x)

column_reductions(::typeof(get_obj_val_R), p::GPUColumns{T}, n, D_R, x, x_ref, rho, zeta) where {T} = ColumnReductions(
    p,
    (
        (+, zero(T), (p, n, rho) -> rho * (p + n), p, n, rho),
        (+, zero(T), (D_R, x, x_ref, zeta) -> zeta / 2 * D_R^2 * (x - x_ref)^2, D_R, x, x_ref, zeta),
    ),
    (r, b) -> r[1] + r[2],
)
column_reductions(::typeof(get_theta_R), c::GPUColumns{T}, p, n) where {T} =
    ColumnReductions(c, ((+, zero(T), (c, p, n) -> abs(c - p + n), c, p, n),), (r, b) -> r[1])
column_reductions(::typeof(get_inf_pr_R), c::GPUColumns{T}, p, n) where {T} =
    ColumnReductions(c, ((max, zero(T), (c, p, n) -> abs(c - p + n), c, p, n),), (r, b) -> r[1])
column_reductions(::typeof(get_inf_du_R), f_R::GPUColumns{T}, l, zl, zu, jacl, zp, zn, rho, sd) where {T} = ColumnReductions(
    f_R,
    (
        (max, zero(T), (f, zl, zu, jacl) -> abs(f - zl + zu + jacl), f_R, zl, zu, jacl),
        (max, zero(T), (l, zp, rho) -> abs(rho - l - zp), l, zp, rho),
        (max, zero(T), (l, zn, rho) -> abs(rho + l - zn), l, zn, rho),
    ),
    (r, b) -> max(r[1], r[2], r[3]) / _value(sd, b),
)
column_reductions(::typeof(get_inf_compl_R), x_lr::GPUColumns{T}, xl_r, zl_r, xu_r, x_ur, zu_r, pp, zp, nn, zn, mu_R, sc) where {T} = ColumnReductions(
    x_lr,
    (
        (max, zero(T), (x, xl, z, mu) -> abs((x - xl) * z - mu), x_lr, xl_r, zl_r, mu_R),
        (max, zero(T), (xu, x, z, mu) -> abs((xu - x) * z - mu), xu_r, x_ur, zu_r, mu_R),
        (max, zero(T), (p, z, mu) -> abs(p * z - mu), pp, zp, mu_R),
        (max, zero(T), (n, z, mu) -> abs(n * z - mu), nn, zn, mu_R),
    ),
    (r, b) -> max(r[1], r[2], r[3], r[4]) / _value(sc, b),
)
column_reductions(::typeof(get_alpha_max_R), x::GPUColumns{T}, xl, xu, dx, pp, dpp, nn, dnn, tau_R) where {T} = ColumnReductions(
    x,
    (
        (min, one(T), (x, xl, xu, dx, tau) -> dx < 0 ? (-x + xl) * tau / dx : dx > 0 ? (-x + xu) * tau / dx : T(Inf), x, xl, xu, dx, tau_R),
        (min, one(T), (p, dp, tau) -> dp < 0 ? -p * tau / dp : T(Inf), pp, dpp, tau_R),
        (min, one(T), (n, dn, tau) -> dn < 0 ? -n * tau / dn : T(Inf), nn, dnn, tau_R),
    ),
    (r, b) -> min(r[1], r[2], r[3]),
)
column_reductions(::typeof(get_alpha_z_R), zl_r::GPUColumns{T}, zu_r, dzl, dzu, zp, dzp, zn, dzn, tau_R) where {T} = ColumnReductions(
    zl_r,
    (
        (min, one(T), _slack_step, dzl, zl_r, tau_R), (min, one(T), _slack_step, dzu, zu_r, tau_R),
        (min, one(T), _slack_step, dzp, zp, tau_R), (min, one(T), _slack_step, dzn, zn, tau_R),
    ),
    (r, b) -> min(r[1], r[2], r[3], r[4]),
)
column_reductions(::typeof(get_varphi_R), obj_val, x_lr::GPUColumns{T}, xl_r, xu_r, x_ur, pp, nn, mu_R) where {T} = ColumnReductions(
    x_lr,
    (
        (+, zero(T), (x, xl, mu) -> _log_barrier(x - xl, mu), x_lr, xl_r, mu_R),
        (+, zero(T), (xu, x, mu) -> _log_barrier(xu - x, mu), xu_r, x_ur, mu_R),
        (+, zero(T), _log_barrier, pp, mu_R), (+, zero(T), _log_barrier, nn, mu_R),
    ),
    (r, b) -> _value(obj_val, b) - (r[1] + r[2] + r[3] + r[4]),
)
column_reductions(::typeof(get_varphi_d_R), f_R::GPUColumns{T}, x, xl, xu, dx, pp, nn, dpp, dnn, mu_R, rho) where {T} = ColumnReductions(
    f_R,
    (
        (+, zero(T), (f, x, xl, xu, dx, mu) -> (f - mu / (x - xl) + mu / (xu - x)) * dx, f_R, x, xl, xu, dx, mu_R),
        (+, zero(T), (p, dp, mu, rho) -> (rho - mu / p) * dp, pp, dpp, mu_R, rho),
        (+, zero(T), (n, dn, mu, rho) -> (rho - mu / n) * dn, nn, dnn, mu_R, rho),
    ),
    (r, b) -> r[1] + r[2] + r[3],
)
column_reductions(::typeof(get_F), c::GPUColumns{T}, f, zl, zu, jacl, x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, mu) where {T} = ColumnReductions(
    c,
    (
        (+, zero(T), abs, c), (+, zero(T), (f, zl, zu, jacl) -> abs(f - zl + zu + jacl), f, zl, zu, jacl),
        (+, zero(T), (x, xl, z, mu) -> x >= xl && z >= 0 ? abs((x - xl) * z - mu) : T(Inf), x_lr, xl_r, zl_r, mu),
        (+, zero(T), (xu, x, z, mu) -> xu >= x && z >= 0 ? abs((xu - x) * z - mu) : T(Inf), xu_r, x_ur, zu_r, mu),
    ),
    (r, b) -> r[1] + r[2] + r[3] + r[4],
)
# whether all entries of each column are finite
column_reductions(::Base.Fix1{typeof(all), typeof(isfinite)}, x::GPUColumns{T}) where {T} =
    ColumnReductions(x, ((max, zero(T), x -> isfinite(x) ? zero(T) : one(T), x),), (r, b) -> iszero(r[1]))

foreach_column(::typeof(populate_RR_nn!), M, nn::GPUColumns, c::GPUColumns, mu, rho) = masked_broadcast!(
    M, nn, _broadcast((c, mu, rho) -> (mu - rho * c) / (2 * rho) + sqrt(((mu - rho * c) / (2 * rho))^2 + mu * c / (2 * rho)), c, mu, rho),
)
foreach_column(::typeof(MadNLPCore._set_reg_RR!), M, reg::GPUColumns, r, zeta, D_R) =
    masked_broadcast!(M, reg, _broadcast((r, zeta, D) -> r + zeta * D^2, r, zeta, D_R))
function foreach_column(::typeof(MadNLPCore._set_RR_duals!), M, zp::GPUColumns, zn::GPUColumns, pp, nn, mu)
    masked_broadcast!(M, zp, _broadcast(/, mu, pp))
    masked_broadcast!(M, zn, _broadcast(/, mu, nn))
    return
end
foreach_column(::typeof(MadNLPCore._set_f_R!), M, f_R::GPUColumns, zeta, D_R, x, x_ref) =
    masked_broadcast!(M, f_R, _broadcast((zeta, D, x, xr) -> zeta * D^2 * (x - xr), zeta, D_R, x, x_ref))
foreach_column(::typeof(MadNLPCore._set_rhs_RR!), M, py::GPUColumns, c, y, pp, nn, zp, zn, mu, rho) = masked_broadcast!(
    M, py, _broadcast(
        (c, y, p, n, zp, zn, mu, rho) -> -c + p - n + (mu - (rho - y) * p) / zp - (mu - (rho + y) * n) / zn, c, y, pp, nn, zp, zn, mu, rho,
    ),
)
foreach_column(::typeof(MadNLPCore._set_g_ifr!), M, g::GPUColumns, f, x, xl, xu, jacl, mu) =
    masked_broadcast!(M, g, _broadcast((f, x, xl, xu, jacl, mu) -> f - mu / (x - xl) + mu / (xu - x) + jacl, f, x, xl, xu, jacl, mu))
foreach_column(::typeof(MadNLPCore._update_c_soc!), M, c_soc::GPUColumns, alpha, c_trial) =
    masked_broadcast!(M, c_soc, _broadcast((c, a, t) -> a * c + t, c_soc, alpha, c_trial))
function foreach_column(::typeof(MadNLPCore.finish_aug_solve_RR!), M, dpp::GPUColumns, dnn, dzp, dzn, l, dl, pp, nn, zp, zn, mu_R, rho)
    masked_broadcast!(M, dzp, _broadcast((l, dl, z, rho) -> rho - l - dl - z, l, dl, zp, rho))
    masked_broadcast!(M, dzn, _broadcast((l, dl, z, rho) -> rho + l + dl - z, l, dl, zn, rho))
    masked_broadcast!(M, dpp, _broadcast((p, z, dz, mu) -> -p + mu / z - (p / z) * dz, pp, zp, dzp, mu_R))
    masked_broadcast!(M, dnn, _broadcast((n, z, dz, mu) -> -n + mu / z - (n / z) * dz, nn, zn, dzn, mu_R))
    return
end

# The feasibility fallback (feasibility.jl)
foreach_column(::typeof(MadNLPCore._fallback_trial!), M, xt::GPUColumns, x, d, step, l, u) = masked_broadcast!(
    M, xt, _broadcast((x, d, s, l, u) -> clamp(x + s * d, MadNLPCore._fallback_lo(l, u), MadNLPCore._fallback_hi(l, u)), x, d, step, l, u),
)
function foreach_column(::typeof(MadNLPCore._fallback_duals!), M, zl_r::GPUColumns, zu_r, x_lr, xl_r, xu_r, x_ur, mu)
    masked_broadcast!(M, zl_r, _broadcast((x, l, mu) -> mu / (x - l), x_lr, xl_r, mu))
    masked_broadcast!(M, zu_r, _broadcast((u, x, mu) -> mu / (u - x), xu_r, x_ur, mu))
    return
end
foreach_column(::typeof(MadNLPCore._cgls_probe!), M, xt::GPUColumns, x, free, p, h) =
    masked_broadcast!(M, xt, _broadcast((x, h, f, p) -> x + h * f * p, x, h, free, p))
foreach_column(::typeof(MadNLPCore._cgls_difference!), M, q::GPUColumns, ct, c, h) = masked_broadcast!(M, q, _broadcast((t, c, h) -> (t - c) / h, ct, c, h))
function foreach_column(::typeof(MadNLPCore._cgls_update!), M, d::GPUColumns, r, p, q, a)
    masked_broadcast!(M, d, _broadcast((d, a, p) -> d + a * p, d, a, p))
    masked_broadcast!(M, r, _broadcast((r, a, q) -> r - a * q, r, a, q))
    return
end
foreach_column(::typeof(MadNLPCore._cgls_gradient!), M, s::GPUColumns, free, d, lambda) =
    masked_broadcast!(M, s, _broadcast((s, f, l, d) -> s * f - l * d, s, free, lambda, d))
foreach_column(::typeof(MadNLPCore._cgls_direction!), M, p::GPUColumns, s, beta) = masked_broadcast!(M, p, _broadcast((s, b, p) -> s + b * p, s, beta, p))

#=
    The statistics of the instances of a model of the batch API on a GPU (solver.jl): the vectors
    of the results of all instances computed together, with the arithmetic of `update!` of each
    instance (and of `update_z_together!` for the fixed variables), then copied to the vectors of
    the statistics of each instance. The vectors of the statistics are allocated without values,
    which `update_stats!` gives them at the end of the solve.
=#
_results_together(solver) = MadCore.nbatch(solver) > 1 && (cb = MadCore.get_cb(solver); cb isa MadCore.BatchCallback && cb.evaluation isa MadCore.BatchEvaluation)

function MadNLPCore.execution_stats(solver::MadNLPCore.MadNLPSolver{T, VT}, nlp::MadCore.NLPModels.AbstractBatchNLPModel) where {T, VT <: AbstractGPUVector}
    _results_together(solver) || return invoke(MadNLPCore.execution_stats, Tuple{Any, MadCore.NLPModels.AbstractBatchNLPModel}, solver, nlp)
    v = MadCore.get_x0(MadCore.get_nlp(MadNLPCore.instance(solver, 1)))
    n, m = MadCore.get_nvar(nlp), MadCore.get_ncon(nlp)
    return [
        MadCore.MadNLPExecutionStats(
                MadCore.get_opt(solver), solver.status[b], similar(v, n), zero(T), similar(v, m), zero(T), zero(T),
                similar(v, m), similar(v, n), similar(v, n), 0, solver.icnt[b],
            ) for b in MadCore.allcolumns(solver)
    ]
end

function MadNLPCore.update_stats!(stats::AbstractVector{<:MadCore.MadNLPExecutionStats}, solver::MadNLPCore.MadNLPSolver{T, VT}) where {T, VT <: AbstractGPUVector}
    _results_together(solver) || return invoke(MadNLPCore.update_stats!, Tuple{AbstractVector{<:MadCore.MadNLPExecutionStats}, Any}, stats, solver)
    cb = MadCore.get_cb(solver)
    E = cb.evaluation
    sign = cb.obj_sign
    x, xs = MadCore.variable(MadCore.get_x(solver)), MadCore.slack(MadCore.get_x(solver))
    # unpack_x!: all variables, the fixed ones with their values
    X = MadCore._full_point(E, cb, x)
    # unpack_y!
    Y = similar(X, size(E.con_buffer, 1), size(X, 2))
    Y .= (MadCore.get_y(solver).data .* E.con_scale.data) .* (sign ./ E.obj_scale.data)
    # unpack_z!, and the multipliers of the fixed variables
    ZL, ZU = similar(X), similar(X)
    zl, zu = MadCore.variable(MadCore.get_zl(solver)).data, MadCore.variable(MadCore.get_zu(solver)).data
    if E.free === nothing
        ZL .= zl .* (sign ./ E.obj_scale.data)
        ZU .= zu .* (sign ./ E.obj_scale.data)
    else
        MadCore._rows(ZL, E.free.variables) .= zl .* (sign ./ E.obj_scale.data)
        MadCore._rows(ZU, E.free.variables) .= zu .* (sign ./ E.obj_scale.data)
        G = MadCore.lagrangian_gradient!(cb, X, Y)
        fixed = cb.fixed_handler.fixed
        MadCore._rows(ZL, fixed) .= sign .* max.(zero(T), sign .* MadCore._rows(G, fixed))
        MadCore._rows(ZU, fixed) .= sign .* max.(zero(T), .-sign .* MadCore._rows(G, fixed))
    end
    # the constraints, with the right-hand side and the slacks, without their scaling
    C = MadCore.get_c(solver).data .+ MadCore.get_rhs(solver).data
    MadCore._rows(C, MadCore.get_ind_ineq(solver)) .+= xs.data
    C ./= E.con_scale.data
    for b in MadCore.allcolumns(solver)
        s = stats[b]
        s.status = solver.status[b]
        copyto!(s.solution, view(X, :, b))
        copyto!(s.multipliers, view(Y, :, b))
        copyto!(s.multipliers_L, view(ZL, :, b))
        copyto!(s.multipliers_U, view(ZU, :, b))
        copyto!(s.constraints, view(C, :, b))
        s.objective = MadCore.unpack_obj(MadCore.column(cb, b), solver.obj_val[b])
        s.dual_feas = solver.inf_du[b]
        s.primal_feas = solver.inf_pr[b]
        s.iter = solver.icnt[b].k
    end
    return stats
end
