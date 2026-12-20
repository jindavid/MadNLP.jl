# The reductions and per-column calls of MadNLPCore (IPM/kernels.jl) on the columns of a batch of
# several instances on a GPU: one kernel for all instances (MadCore.reduce_columns!,
# MadCore.masked_broadcast!), with the operations of the GPU methods for one instance.
import MadCore
import MadNLPCore: get_theta, get_inf_pr_orig, _add_scaled!, _get_varphi, bound_violation
import MadCore: BatchMatrix, BatchVector, colmap!, foreach_column, reduce_columns!, masked_broadcast!, dual_inf_perturbation!
import LinearAlgebra: norm

const GPUColumns{T} = BatchMatrix{T, <:Union{AbstractGPUMatrix{T}, SubArray{T, 2, <:AbstractGPUArray{T}}}}
_value(x, b) = x
_value(v::BatchVector, b) = v[b]
_broadcast(f, args...) = Base.Broadcast.broadcasted(f, args...)

colmap!(out::AbstractVector, ::typeof(get_theta), M, c::GPUColumns) = colmap!(out, norm, M, c, 1)

function colmap!(out::AbstractVector, ::typeof(get_varphi), M, obj_val, x_lr::GPUColumns{T}, xl_r, xu_r, x_ur, mu) where {T}
    R = reduce_columns!(
        x_lr.data, M, (+, zero(T), (x1, x2, mu) -> _get_varphi(x1, x2, mu), x_lr, xl_r, mu),
        (+, zero(T), (x1, x2, mu) -> _get_varphi(x1, x2, mu), xu_r, x_ur, mu),
    )
    for b in M
        out[b] = _value(obj_val, b) + R[b, 1] + R[b, 2]
    end
    return out
end

function colmap!(out::AbstractVector, ::typeof(get_varphi_d), M, f::GPUColumns{T}, x, xl, xu, dx, mu) where {T}
    R = reduce_columns!(f.data, M, (+, zero(T), (f, x, xl, xu, dx, mu) -> (f - mu / (x - xl) + mu / (xu - x)) * dx, f, x, xl, xu, dx, mu))
    for b in M
        out[b] = R[b, 1]
    end
    return out
end

function colmap!(out::AbstractVector, ::typeof(get_rel_search_norm), M, x::GPUColumns{T}, dx) where {T}
    R = reduce_columns!(x.data, M, (max, zero(T), (x, dx) -> abs(dx) / (one(T) + abs(x)), x, dx))
    for b in M
        out[b] = R[b, 1]
    end
    return out
end

# as the method for one instance, with `buf` a batch of the constraint rows
function colmap!(out::AbstractVector, ::typeof(get_inf_pr_orig), M, buf::GPUColumns{T}, c::GPUColumns, y, s, xl_s, xu_s, ind_ineq) where {T}
    masked_broadcast!(M, buf, _broadcast(identity, c))
    masked_broadcast!(
        M, MadCore._rows(buf.data, ind_ineq),
        _broadcast((c, s, l, u, y) -> max(bound_violation(c + s, l, u), abs(y) * abs(c)), MadCore._rows(c.data, ind_ineq), s, xl_s, xu_s, MadCore._rows(y.data, ind_ineq)),
    )
    return colmap!(out, norm, M, buf, Inf)
end

foreach_column(::typeof(_add_scaled!), M, y::GPUColumns, a, x::GPUColumns) =
    masked_broadcast!(M, y, _broadcast((y, a, x) -> y + a * x, y, a, x))

# The quality function of the barrier update (barrier.jl)
foreach_column(::typeof(MadNLPCore._combine_steps!), M, d::GPUColumns, step_aff::GPUColumns, sigma, step_cen::GPUColumns) =
    masked_broadcast!(M, d, _broadcast((a, s, c) -> a + s * c, step_aff, sigma, step_cen))
function colmap!(out::AbstractVector, ::typeof(MadNLPCore._quality_compl_lb), M, x_lr::GPUColumns{T}, xl_r, dx_lr, zl_r, dzl, alpha_pr, alpha_du) where {T}
    R = reduce_columns!(
        x_lr.data, M,
        (+, zero(T), (x, xl, dx, z, dz, ap, ad) -> ((x + ap * dx - xl) * (z + ad * dz))^2, x_lr, xl_r, dx_lr, zl_r, dzl, alpha_pr, alpha_du),
    )
    for b in M
        out[b] = R[b, 1]
    end
    return out
end
function colmap!(out::AbstractVector, ::typeof(MadNLPCore._quality_compl_ub), M, x_ur::GPUColumns{T}, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du) where {T}
    R = reduce_columns!(
        x_ur.data, M,
        (+, zero(T), (x, xu, dx, z, dz, ap, ad) -> ((xu - x - ap * dx) * (z + ad * dz))^2, x_ur, xu_r, dx_ur, zu_r, dzu, alpha_pr, alpha_du),
    )
    for b in M
        out[b] = R[b, 1]
    end
    return out
end
function foreach_column(::typeof(MadNLPCore._set_centering_rhs!), M, pzl::GPUColumns, pzu::GPUColumns, mu)
    masked_broadcast!(M, pzl, _broadcast(identity, mu))
    masked_broadcast!(M, pzu, _broadcast(-, mu))
    return
end

#=
    The restoration phases (restoration.jl, kernels.jl) and the second-order correction
    (solver.jl), as the GPU methods for one instance (restoration.jl of this extension)
=#
# the reductions `R` of the instances of `M` combined by `f(R[b, 1], R[b, 2], ...)`
function _combine!(f, out, M, R)
    for b in M
        out[b] = f(b, view(R, b, :))
    end
    return out
end
_slack_step(d, z, tau) = d < 0 ? -z * tau / d : oftype(z, Inf)
_log_barrier(x, mu) = x < 0 ? oftype(x, Inf) : mu * log(x)

function colmap!(out::AbstractVector, ::typeof(get_obj_val_R), M, p::GPUColumns{T}, n, D_R, x, x_ref, rho, zeta) where {T}
    R = reduce_columns!(
        p.data, M, (+, zero(T), (p, n, rho) -> rho * (p + n), p, n, rho),
        (+, zero(T), (D_R, x, x_ref, zeta) -> zeta / 2 * D_R^2 * (x - x_ref)^2, D_R, x, x_ref, zeta),
    )
    return _combine!((b, r) -> r[1] + r[2], out, M, R)
end
colmap!(out::AbstractVector, ::typeof(get_theta_R), M, c::GPUColumns{T}, p, n) where {T} =
    _combine!((b, r) -> r[1], out, M, reduce_columns!(c.data, M, (+, zero(T), (c, p, n) -> abs(c - p + n), c, p, n)))
colmap!(out::AbstractVector, ::typeof(get_inf_pr_R), M, c::GPUColumns{T}, p, n) where {T} =
    _combine!((b, r) -> r[1], out, M, reduce_columns!(c.data, M, (max, zero(T), (c, p, n) -> abs(c - p + n), c, p, n)))
function colmap!(out::AbstractVector, ::typeof(get_inf_du_R), M, f_R::GPUColumns{T}, l, zl, zu, jacl, zp, zn, rho, sd) where {T}
    R = reduce_columns!(
        f_R.data, M, (max, zero(T), (f, zl, zu, jacl) -> abs(f - zl + zu + jacl), f_R, zl, zu, jacl),
        (max, zero(T), (l, zp, rho) -> abs(rho - l - zp), l, zp, rho),
        (max, zero(T), (l, zn, rho) -> abs(rho + l - zn), l, zn, rho),
    )
    return _combine!((b, r) -> max(r[1], r[2], r[3]) / _value(sd, b), out, M, R)
end
function colmap!(out::AbstractVector, ::typeof(get_inf_compl_R), M, x_lr::GPUColumns{T}, xl_r, zl_r, xu_r, x_ur, zu_r, pp, zp, nn, zn, mu_R, sc) where {T}
    R = reduce_columns!(
        x_lr.data, M, (max, zero(T), (x, xl, z, mu) -> abs((x - xl) * z - mu), x_lr, xl_r, zl_r, mu_R),
        (max, zero(T), (xu, x, z, mu) -> abs((xu - x) * z - mu), xu_r, x_ur, zu_r, mu_R),
        (max, zero(T), (p, z, mu) -> abs(p * z - mu), pp, zp, mu_R),
        (max, zero(T), (n, z, mu) -> abs(n * z - mu), nn, zn, mu_R),
    )
    return _combine!((b, r) -> max(r[1], r[2], r[3], r[4]) / _value(sc, b), out, M, R)
end
function colmap!(out::AbstractVector, ::typeof(get_alpha_max_R), M, x::GPUColumns{T}, xl, xu, dx, pp, dpp, nn, dnn, tau_R) where {T}
    R = reduce_columns!(
        x.data, M,
        (min, one(T), (x, xl, xu, dx, tau) -> dx < 0 ? (-x + xl) * tau / dx : dx > 0 ? (-x + xu) * tau / dx : T(Inf), x, xl, xu, dx, tau_R),
        (min, one(T), (p, dp, tau) -> dp < 0 ? -p * tau / dp : T(Inf), pp, dpp, tau_R),
        (min, one(T), (n, dn, tau) -> dn < 0 ? -n * tau / dn : T(Inf), nn, dnn, tau_R),
    )
    return _combine!((b, r) -> min(r[1], r[2], r[3]), out, M, R)
end
function colmap!(out::AbstractVector, ::typeof(get_alpha_z_R), M, zl_r::GPUColumns{T}, zu_r, dzl, dzu, zp, dzp, zn, dzn, tau_R) where {T}
    R = reduce_columns!(
        zl_r.data, M, (min, one(T), _slack_step, dzl, zl_r, tau_R), (min, one(T), _slack_step, dzu, zu_r, tau_R),
        (min, one(T), _slack_step, dzp, zp, tau_R), (min, one(T), _slack_step, dzn, zn, tau_R),
    )
    return _combine!((b, r) -> min(r[1], r[2], r[3], r[4]), out, M, R)
end
function colmap!(out::AbstractVector, ::typeof(get_varphi_R), M, obj_val, x_lr::GPUColumns{T}, xl_r, xu_r, x_ur, pp, nn, mu_R) where {T}
    R = reduce_columns!(
        x_lr.data, M, (+, zero(T), (x, xl, mu) -> _log_barrier(x - xl, mu), x_lr, xl_r, mu_R),
        (+, zero(T), (xu, x, mu) -> _log_barrier(xu - x, mu), xu_r, x_ur, mu_R),
        (+, zero(T), _log_barrier, pp, mu_R), (+, zero(T), _log_barrier, nn, mu_R),
    )
    return _combine!((b, r) -> _value(obj_val, b) - (r[1] + r[2] + r[3] + r[4]), out, M, R)
end
function colmap!(out::AbstractVector, ::typeof(get_varphi_d_R), M, f_R::GPUColumns{T}, x, xl, xu, dx, pp, nn, dpp, dnn, mu_R, rho) where {T}
    R = reduce_columns!(
        f_R.data, M, (+, zero(T), (f, x, xl, xu, dx, mu) -> (f - mu / (x - xl) + mu / (xu - x)) * dx, f_R, x, xl, xu, dx, mu_R),
        (+, zero(T), (p, dp, mu, rho) -> (rho - mu / p) * dp, pp, dpp, mu_R, rho),
        (+, zero(T), (n, dn, mu, rho) -> (rho - mu / n) * dn, nn, dnn, mu_R, rho),
    )
    return _combine!((b, r) -> r[1] + r[2] + r[3], out, M, R)
end
function colmap!(out::AbstractVector, ::typeof(get_F), M, c::GPUColumns{T}, f, zl, zu, jacl, x_lr, xl_r, zl_r, xu_r, x_ur, zu_r, mu) where {T}
    R = reduce_columns!(
        c.data, M, (+, zero(T), abs, c), (+, zero(T), (f, zl, zu, jacl) -> abs(f - zl + zu + jacl), f, zl, zu, jacl),
        (+, zero(T), (x, xl, z, mu) -> x >= xl && z >= 0 ? abs((x - xl) * z - mu) : T(Inf), x_lr, xl_r, zl_r, mu),
        (+, zero(T), (xu, x, z, mu) -> xu >= x && z >= 0 ? abs((xu - x) * z - mu) : T(Inf), xu_r, x_ur, zu_r, mu),
    )
    return _combine!((b, r) -> r[1] + r[2] + r[3] + r[4], out, M, R)
end
# whether all entries of each column are finite
colmap!(out::AbstractVector, ::Base.Fix1{typeof(all), typeof(isfinite)}, M, x::GPUColumns{T}) where {T} =
    _combine!((b, r) -> iszero(r[1]), out, M, reduce_columns!(x.data, M, (max, zero(T), x -> isfinite(x) ? zero(T) : one(T), x)))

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
