function build_inertia_corrector(::Type{InertiaBased}, cb::AbstractCallback, n, m, nlb, nub, ind_lb, ind_ub)
    return InertiaBased()
end
function build_inertia_corrector(::Type{InertiaIgnore}, cb::AbstractCallback, n, m, nlb, nub, ind_lb, ind_ub)
    return InertiaIgnore()
end
function build_inertia_corrector(::Type{InertiaFree}, cb::AbstractCallback, n, m, nlb, nub, ind_lb, ind_ub)
    p0 = UnreducedKKTVector(create_array(cb, n + m + nlb + nub), n, m, nlb, nub, ind_lb, ind_ub)
    d0 = UnreducedKKTVector(create_array(cb, n + m + nlb + nub), n, m, nlb, nub, ind_lb, ind_ub)
    t = create_array(cb, n)
    wx = create_array(cb, n)
    g = create_array(cb, n)
    
    return InertiaFree(
        p0, d0, t, wx, g
    )
end
