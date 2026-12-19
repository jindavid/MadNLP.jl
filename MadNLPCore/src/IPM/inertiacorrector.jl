# The inertia corrector of the instances of a batch, whose search directions are like `d` (zero)
# and multipliers like `y`
function build_inertia_corrector(::Type{InertiaBased}, d, y)
    return InertiaBased(nbatch(y))
end
function build_inertia_corrector(::Type{InertiaIgnore}, d, y)
    return InertiaIgnore()
end
function build_inertia_corrector(::Type{InertiaFree}, d, y)
    n = size(primal(d), 1)
    return InertiaFree(copy(d), copy(d), similar_batch(y, n), similar_batch(y, n), similar_batch(y, n))
end
