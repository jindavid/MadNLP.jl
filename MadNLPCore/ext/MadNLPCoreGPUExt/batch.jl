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
