function build_inertia_corrector(::Type{InertiaBased}, ::Type{VT}, n, m, nlb, nub, ind_lb, ind_ub) where VT
    return InertiaBased()
end
function build_inertia_corrector(::Type{InertiaIgnore}, ::Type{VT}, n, m, nlb, nub, ind_lb, ind_ub) where VT
    return InertiaIgnore()
end
function build_inertia_corrector(::Type{InertiaFree}, ::Type{VT}, n, m, nlb, nub, ind_lb, ind_ub) where VT
    p0 = UnreducedKKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub)
    d0 = UnreducedKKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub)
    t = VT(undef, n)
    wx= VT(undef, n)
    g = VT(undef, n)
    
    return InertiaFree(
        p0, d0, t, wx, g
    )
end

function build_inertia_corrector(
    method,
    kkt,
    ::Type{VT},
    n,
    m,
    nlb,
    nub,
    ind_lb,
    ind_ub;
    options=Dict{Symbol, Any}(),
) where {VT}
    return build_inertia_corrector(method, VT, n, m, nlb, nub, ind_lb, ind_ub)
end

predict_initial_shift!(::NoRegularizationPredictor, solver, base_shift) = base_shift
predict_before_factorization(::AbstractRegularizationPredictor) = false
regularize_dual_before_prediction(::AbstractRegularizationPredictor, solver) = false
predict_after_dual_regularization(::AbstractRegularizationPredictor) = false
refine_prediction_after_dual_regularization(::AbstractRegularizationPredictor) = false
initial_factorization_result!(::AbstractRegularizationPredictor, shifted, success) = nothing
initial_factorization_result!(
    predictor::AbstractRegularizationPredictor,
    shifted,
    factorization_success,
    success,
) = initial_factorization_result!(predictor, shifted, success)
initial_factorization_result!(
    predictor::AbstractRegularizationPredictor,
    solver,
    shifted,
    factorization_success,
    success,
) = initial_factorization_result!(
    predictor, shifted, factorization_success, success,
)
regularization_trial_failed!(::AbstractRegularizationPredictor) = nothing
regularization_succeeded!(::AbstractRegularizationPredictor, solver) = nothing
regularization_factorization_status(
    ::AbstractRegularizationPredictor,
    solver,
    reported_status,
) = reported_status
