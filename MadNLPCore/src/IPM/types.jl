# The state of the feasibility fallback of an instance (feasibility.jl): the tolerance on ‖c‖∞,
# ½‖c‖², its last 10 values, the Barzilai-Borwein step `tau` or the Gauss-Newton damping `lambda`,
# the step length and the trials of the line search, its reference and the slope of the direction
# (the CGLS of a Gauss-Newton step keeps its γ in `slope` and its first γ in `ref`), the
# infeasibility and the objective at the start of the rescue, the iterations, and its result:
# REGULAR, the limit or stop that ends it, or `nothing`.
mutable struct FallbackState{T}
    tol::T
    phi::T
    const hist::Vector{T}
    tau::T
    lambda::T
    alpha::T
    trials::Int
    ref::T
    slope::T
    theta_ref::T
    obj_last::T
    iter::Int
    have_prev::Bool
    accepted::Bool
    result::Union{Nothing, Status}
end
FallbackState{T}() where {T} = FallbackState{T}(zero(T), zero(T), zeros(T, 10), one(T), zero(T), one(T), 0, zero(T), zero(T), zero(T), zero(T), 0, false, false, nothing)

# Workspace of the robust restoration phase: arrays with a column per instance, and the
# values of each instance

mutable struct RobustRestorer{T, VT}
    obj_val_R::BatchVector{T}
    f_R::VT
    x_ref::VT

    theta_ref::BatchVector{T}
    D_R::VT
    obj_val_R_trial::BatchVector{T}

    pp::VT
    nn::VT
    zp::VT
    zn::VT

    dpp::VT
    dnn::VT
    dzp::VT
    dzn::VT

    pp_trial::VT
    nn_trial::VT

    inf_pr_R::BatchVector{T}
    inf_du_R::BatchVector{T}
    inf_compl_R::BatchVector{T}

    mu_R::BatchVector{T}
    tau_R::BatchVector{T}
    zeta::BatchVector{T}

    filter::BatchVector{Vector{Tuple{T, T}}}

    n_feasible_returns::BatchVector{Int}

    # feasibility fallback
    n_rescues::BatchVector{Int}
    infeasible_seen::BatchVector{Bool}
    fallback::BatchVector{FallbackState{T}}
    x_last::VT
    c_last::VT
    g_fb::VT
    x_prev_fb::VT
    g_prev_fb::VT
    # Gauss-Newton fallback
    d_fb::VT
    s_fb::VT
    p_fb::VT
    w_fb::VT
    q_fb::VT
    r_fb::VT
end

# State of the watchdog line search of each instance: the reference iterate and search direction
# it rolls back to, the reference values of the acceptance tests, and the step counters.
mutable struct WatchdogState{T, VT}
    in_watchdog::BatchVector{Bool}
    shortened_iter::BatchVector{Int}
    trial_iter::BatchVector{Int}
    x_ref::VT
    y_ref::VT
    zl_ref::VT
    zu_ref::VT
    xl_ref::VT
    xu_ref::VT
    c_ref::VT
    obj_val_ref::BatchVector{T}
    theta_ref::BatchVector{T}
    varphi_ref::BatchVector{T}
    varphi_d_ref::BatchVector{T}
    # barrier objective and directional derivative at the reference, as a + μ b
    varphi_ref_affine::BatchVector{Tuple{T, T}}
    varphi_d_ref_affine::BatchVector{Tuple{T, T}}
    d_ref::VT
end

abstract type AbstractInertiaCorrector end
struct InertiaAuto <: AbstractInertiaCorrector end
# After the dual block of an instance has needed regularization in 3 consecutive iterations, its
# Jacobian is taken as degenerate and δ_c is applied from the first factorization, as in Ipopt.
struct InertiaBased <: AbstractInertiaCorrector
    degen_iters::BatchVector{Int}
    jac_degenerate::BatchVector{Bool}
end
InertiaBased(B::Integer = 1) = InertiaBased(BatchVector(zeros(Int, B)), BatchVector(fill(false, B)))
struct InertiaIgnore <: AbstractInertiaCorrector end
struct InertiaFree{
    T,
        VT <: AbstractVecOrMat{T},
        KKTVec <: AbstractKKTVector{T},
} <: AbstractInertiaCorrector
    p0::KKTVec
    d0::KKTVec
    t::VT
    wx::VT
    g::VT
end


"""
    AbstractBarrierUpdate{T}

Abstraction used to implement the different rules to update the barrier parameter.
The barrier is updated using either a monotone rule or an adaptive rule.

"""
abstract type AbstractBarrierUpdate{T} end

"""
    MonotoneUpdate{T} <: AbstractBarrierUpdate{T}

Update the barrier parameter using the classical Fiacco-McCormick monotone rule.

"""
@kwdef mutable struct MonotoneUpdate{T} <: AbstractBarrierUpdate{T}
    mu_init::T = 1e-1
    mu_min::T = 1e-11
    mu_superlinear_decrease_power::T = 1.5
    mu_linear_decrease_factor::T = .2
end
function MonotoneUpdate(tol::T, barrier_tol_factor) where T
    return MonotoneUpdate{T}(; mu_min=min(1e-4, tol ) / (barrier_tol_factor + 1))
end

"""
    AbstractAdaptiveUpdate{T} <: AbstractBarrierUpdate{T}

Abstraction used to implement the adaptive barrier updates described in [Nocedal2009].

## References
[Nocedal2009] Nocedal, J., Wächter, A., & Waltz, R. A. (2009).
Adaptive barrier update strategies for nonlinear interior methods.
SIAM Journal on Optimization, 19(4), 1674-1693.

"""
abstract type AbstractAdaptiveUpdate{T} <: AbstractBarrierUpdate{T} end

# The state of an adaptive barrier update during a solve: in free mode it applies its rule, and it
# falls back to the monotone rule when the iterates make no progress; `n_update` counts the updates
# by the rule, and `kkt_ref` is the KKT error when the monotone mode began. It is kept in the solver,
# so that the update itself holds only options.
mutable struct AdaptiveBarrierState
    free_mode::Bool
    n_update::Int
    kkt_ref::Float64
end
AdaptiveBarrierState() = AdaptiveBarrierState(true, 0, Inf)

"""
    QualityFunctionUpdate{T} <: AbstractAdaptiveUpdate{T}

Find the barrier parameter using a quality function encoding the ℓ1-norm of the KKT violations.
At each IPM iteration, the minimum of the quality function is found using a golden-section search algorithm.

If no sufficient progress is made, the barrier falls back to a monotone rule, in which the barrier
parameter decreases at most by `monotone_mu_decrease_max` per iteration. It returns to the free mode
once the line search has added a filter entry and the KKT error is below `kkt_reduction` times its
value when the monotone mode began, or, if the constraint violation is at most `theta_min`, once the
barrier subproblem is solved.

The new barrier parameter is `σ μ_avg`, with `μ_avg` the average complementarity and `σ` at least
`sigma_min`; it is also at least `μ / mu_decrease_max`, with `μ` the current barrier parameter
(no bound by default).

## References
The algorithm is described in [Nocedal2009, Section 4].

"""
@kwdef mutable struct QualityFunctionUpdate{T} <: AbstractAdaptiveUpdate{T}
    mu_init::T = 1e-1
    mu_min::T = 1e-11
    mu_max::T = 1e5
    sigma_min::T = 1e-6
    sigma_max::T = 1e2
    sigma_tol::T = 1e-2
    gamma::T = 1.0
    max_gs_iter::Int = 8
    # the barrier parameter decreases at most by this factor per iteration (Inf: no bound)
    mu_decrease_max::T = Inf
    # For non-free mode
    mu_superlinear_decrease_power::T = 1.5
    mu_linear_decrease_factor::T = 0.2
    globalization::Bool = true
    kkt_reduction::T = 0.9
    monotone_mu_decrease_max::T = 1000.0
end
function QualityFunctionUpdate(tol::T, barrier_tol_factor) where T
    return QualityFunctionUpdate{T}(; mu_min=min(1e-4, tol ) / (barrier_tol_factor + 1))
end

"""
    LOQOUpdate{T} <: AbstractAdaptiveUpdate{T}

Find the barrier parameter using the rule used in the LOQO solver.
The rule is explicit in [Nocedal2009, Eq (3.6)].

If no sufficient progress is made, the barrier falls back to a monotone rule. It returns to the
free mode as described for [`QualityFunctionUpdate`](@ref).

## References
The algorithm is described in [Nocedal2009, Section 3].

"""
@kwdef mutable struct LOQOUpdate{T} <: AbstractAdaptiveUpdate{T}
    mu_init::T = 1e-1
    mu_min::T = 1e-11
    mu_max::T = 1e5
    gamma::T = 0.1 # scale factor
    r::T = .95 # Steplength param
    mu_superlinear_decrease_power::T = 1.5
    mu_linear_decrease_factor::T = 0.2
    globalization::Bool = true
    kkt_reduction::T = 0.9
end
function LOQOUpdate(tol::T, barrier_tol_factor) where T
    return LOQOUpdate{T}(; mu_min=min(1e-4, tol ) / (barrier_tol_factor + 1))
end
