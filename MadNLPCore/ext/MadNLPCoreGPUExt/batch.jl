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

# The centering right-hand side of the barrier update (barrier.jl)
function foreach_column(::typeof(MadNLPCore._set_centering_rhs!), M, pzl::GPUColumns, pzu::GPUColumns, mu)
    masked_broadcast!(M, pzl, _broadcast(identity, mu))
    masked_broadcast!(M, pzu, _broadcast(-, mu))
    return
end

#=
    The searches of the quality functions of the barrier update (barrier.jl): a round evaluates
    the quality function of an instance at up to three points (`quality_capacity`), each point a
    column of views of the vectors of the instances with the columns of their points (column
    (j - 1)B + b is point j of instance b). The steps Δ(σ) = Δ_aff + σ Δ_cen are taken entry by
    entry in the reductions: one kernel reduces the step lengths of all points, and after them
    another the complementarity terms, with one read.
=#
# The points per instance: three, or two, as long as the reductions of a round take at most
# QUALITY_WORKGROUPS workgroups (chunks of 1024 rows, as the reductions of MadCore on a GPU), and
# one otherwise. A point more costs a pass over the vectors, a round less a read from the device:
# measured on an L40S (CondensedPreset, 64 instances of case118_ieee and case300_ieee, 256 of
# case118_ieee), three points take 1 to 8% less time per iteration than one, and seven or fifteen
# more than three.
const QUALITY_WORKGROUPS = 4608
function MadNLPCore.quality_capacity(solver::MadNLPCore.MadNLPSolver{T, VT}) where {T, VT <: AbstractGPUVector}
    B = MadCore.nbatch(solver)
    B == 1 && return 1
    chunks(n) = max(1, cld(n, 1024))
    n = size(MadCore.full(MadCore.get_x(solver)), 1)
    workgroups = B * (2 * chunks(n) + chunks(MadCore.get_nlb(solver)) + chunks(MadCore.get_nub(solver)))
    for K in (3, 2)
        K * workgroups <= QUALITY_WORKGROUPS && return K
    end
    return 1
end

# the step lengths and the complementarity terms at the step Δ(σ), as get_alpha_max, get_alpha_z,
# _quality_compl_lb and _quality_compl_ub at Δ(σ) (keys of their reductions)
function _quality_alpha_pr end
function _quality_alpha_du end
function _quality_compl_lb_at end
function _quality_compl_ub_at end
column_reductions(::typeof(_quality_alpha_pr), x::GPUColumns{T}, xl, xu, aff, cen, sigma, tau) where {T} = ColumnReductions(
    x,
    (
        (min, one(T), (x, xl, a, c, s, tau) -> (dx = a + s * c; dx < 0 ? (-x + xl) * tau / dx : T(Inf)), x, xl, aff, cen, sigma, tau),
        (min, one(T), (x, xu, a, c, s, tau) -> (dx = a + s * c; dx > 0 ? (-x + xu) * tau / dx : T(Inf)), x, xu, aff, cen, sigma, tau),
    ),
    (r, b) -> min(r[1], r[2]),
)
column_reductions(::typeof(_quality_alpha_du), zl_r::GPUColumns{T}, zu_r, aff_zl, aff_zu, cen_zl, cen_zu, sigma, tau) where {T} = ColumnReductions(
    zl_r,
    (
        (min, one(T), (z, a, c, s, tau) -> (dz = a + s * c; dz < 0 ? (-z) * tau / dz : T(Inf)), zl_r, aff_zl, cen_zl, sigma, tau),
        (min, one(T), (z, a, c, s, tau) -> (dz = a + s * c; dz < 0 ? (-z) * tau / dz : T(Inf)), zu_r, aff_zu, cen_zu, sigma, tau),
    ),
    (r, b) -> min(r[1], r[2]),
)
column_reductions(::typeof(_quality_compl_lb_at), x_lr::GPUColumns{T}, xl_r, aff_lr, cen_lr, zl_r, aff_zl, cen_zl, sigma, alpha_pr, alpha_du) where {T} =
    ColumnReductions(
    x_lr,
    (
        (
            +, zero(T), (x, xl, a, c, z, az, cz, s, ap, ad) -> ((x + ap * (a + s * c) - xl) * (z + ad * (az + s * cz)))^2,
            x_lr, xl_r, aff_lr, cen_lr, zl_r, aff_zl, cen_zl, sigma, alpha_pr, alpha_du,
        ),
    ),
    (r, b) -> r[1],
)
column_reductions(::typeof(_quality_compl_ub_at), x_ur::GPUColumns{T}, xu_r, aff_ur, cen_ur, zu_r, aff_zu, cen_zu, sigma, alpha_pr, alpha_du) where {T} =
    ColumnReductions(
    x_ur,
    (
        (
            +, zero(T), (x, xu, a, c, z, az, cz, s, ap, ad) -> ((xu - x - ap * (a + s * c)) * (z + ad * (az + s * cz)))^2,
            x_ur, xu_r, aff_ur, cen_ur, zu_r, aff_zu, cen_zu, sigma, alpha_pr, alpha_du,
        ),
    ),
    (r, b) -> r[1],
)

# The arrays of the points of a round: the views of the vectors with the columns of the points, the
# values of the points, and their mask; kept with the points (untyped: the evaluation takes them
# behind a function barrier)
function _quality_arrays(solver, points::MadNLPCore.QualityPoints{T}, step_aff, step_cen) where {T}
    B, K = MadCore.nbatch(solver), points.capacity
    like = MadCore.full(MadCore.get_x(solver)).data
    proto = similar(like, Int32, 0)
    return get!(points.cache, :arrays) do
        cols = copyto!(similar(proto, B * K), Int32[b for _ in 1:K for b in 1:B])
        P(A::BatchMatrix) = BatchMatrix(_point_view(A.data, cols), nothing)
        values() = BatchVector(zeros(T, B * K))
        (;
            x = P(MadCore.primal(MadCore.get_x(solver))), xl = P(MadCore.primal(MadCore.get_xl(solver))),
            xu = P(MadCore.primal(MadCore.get_xu(solver))), aff = P(MadCore.primal(step_aff)), cen = P(MadCore.primal(step_cen)),
            zl_r = P(MadCore.get_zl_r(solver)), zu_r = P(MadCore.get_zu_r(solver)),
            aff_zl = P(MadCore.dual_lb(step_aff)), aff_zu = P(MadCore.dual_ub(step_aff)),
            cen_zl = P(MadCore.dual_lb(step_cen)), cen_zu = P(MadCore.dual_ub(step_cen)),
            x_lr = P(MadCore.get_x_lr(solver)), xl_r = P(MadCore.get_xl_r(solver)), aff_lr = P(step_aff.xp_lr), cen_lr = P(step_cen.xp_lr),
            x_ur = P(MadCore.get_x_ur(solver)), xu_r = P(MadCore.get_xu_r(solver)), aff_ur = P(step_aff.xp_ur), cen_ur = P(step_cen.xp_ur),
            sigma = values(), tau = values(), alpha_pr = values(), alpha_du = values(), compl_lb = values(), compl_ub = values(),
            mask = MadCore.Mask(B * K),
        )
    end
end
# the columns `cols` of the data of a batch: of a matrix, or of a view of its rows (of the matrix)
_point_view(A::AbstractGPUMatrix, cols) = @inbounds view(A, :, cols)
_point_view(A::SubArray, cols) = @inbounds view(parent(A), parentindices(A)[1], cols)

# The quality functions of the instances of the mask `M` at the points of the round, together
function MadNLPCore._evaluate_quality_points!(
        solver::MadNLPCore.MadNLPSolver, points::MadNLPCore.QualityPoints{T}, step_aff::MadCore.AbstractKKTVector{T, <:GPUColumns{T}}, step_cen,
        res_primal, res_dual, M,
    ) where {T}
    _evaluate_quality_points!(solver, points, _quality_arrays(solver, points, step_aff, step_cen), res_primal, res_dual, M)
    return
end
function _evaluate_quality_points!(solver, points::MadNLPCore.QualityPoints{T}, a, res_primal, res_dual, M) where {T}
    B = MadCore.nbatch(solver)
    mask = empty!(a.mask)
    for j in 1:points.capacity, b in M
        j <= points.count[b] || continue
        c = (j - 1) * B + b
        push!(mask, c)
        a.sigma[c] = points.sigma[b, j]
        a.tau[c] = solver.tau[b]
    end
    MadCore.colmaps_chain!(
        mask,
        (
            (a.alpha_pr, _quality_alpha_pr, a.x, a.xl, a.xu, a.aff, a.cen, a.sigma, a.tau),
            (a.alpha_du, _quality_alpha_du, a.zl_r, a.zu_r, a.aff_zl, a.aff_zu, a.cen_zl, a.cen_zu, a.sigma, a.tau),
        ),
        (
            (a.compl_lb, _quality_compl_lb_at, a.x_lr, a.xl_r, a.aff_lr, a.cen_lr, a.zl_r, a.aff_zl, a.cen_zl, a.sigma, a.alpha_pr, a.alpha_du),
            (a.compl_ub, _quality_compl_ub_at, a.x_ur, a.xu_r, a.aff_ur, a.cen_ur, a.zu_r, a.aff_zu, a.cen_zu, a.sigma, a.alpha_pr, a.alpha_du),
        ),
    )
    for j in 1:points.capacity, b in M
        j <= points.count[b] || continue
        c = (j - 1) * B + b
        points.phi[b, j] = MadNLPCore._quality_value(
            solver, a.sigma[c], a.alpha_pr[c], a.alpha_du[c], a.compl_lb[c], a.compl_ub[c], res_primal[b], res_dual[b],
        )
    end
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
