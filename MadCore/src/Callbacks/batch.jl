#=
    Batches of models

A batch solver takes its instances as one model, a `NLPModels.AbstractBatchNLPModel`: a vector of
models as `BatchedModels`. The instances have one structure, and each has a callback of its own
(`SparseCallback`) with its scaling and buffers. The callback of a vector of models evaluates each
model in turn.
=#

"""
    BatchedModels(models)

The models `models` as the instances of a batch: `column(batch, b)` is `models[b]`. They must have
the same numbers of variables and constraints, sparsity patterns of the Jacobian and of the
Hessian, sense of optimization, and classes of bounds.
"""
struct BatchedModels{T, VT, M <: AbstractNLPModel{T}} <: NLPModels.AbstractBatchNLPModel{T, VT}
    models::Vector{M}
    # (no `meta`: the sizes, the starting points and the bounds are those of the models)
    function BatchedModels(models::AbstractVector{M}) where {T, M <: AbstractNLPModel{T}}
        isempty(models) && throw(ArgumentError("a batch needs at least one model"))
        foreach(m -> _check_sizes(m, first(models)), models)
        return new{T, typeof(get_x0(first(models))), M}(collect(models))
    end
end

const ONE_STRUCTURE = "the models of a batch must have one structure: the same numbers of variables, constraints and nonzeros, the same sparsity patterns and sense, and bounds of the same classes"
_sizes(m) = (get_nvar(m), get_ncon(m), get_nnzj(m), get_nnzh(m), get_minimize(m))
_check_sizes(m, m1) = _sizes(m) == _sizes(m1) || throw(ArgumentError(ONE_STRUCTURE))

nbatch(nlp::BatchedModels) = length(nlp.models)
column(nlp::BatchedModels, b) = nlp.models[b]
get_minimize(nlp::BatchedModels) = get_minimize(first(nlp.models))

"""
    BatchCallback(cols)

The callback of a batch, `column(cb, b) = cols[b]` that of instance `b`. Each instance has its own
buffers and scaling. The instances share the other fields (sizes, index sets), read from instance 1.
"""
struct BatchCallback{T, VT, FH, CB <: AbstractCallback{T, VT, FH}} <: AbstractCallback{T, VT, FH}
    cols::Vector{CB}
end
function Base.getproperty(cb::BatchCallback, name::Symbol)
    hasfield(BatchCallback, name) && return getfield(cb, name)
    name in (:con_buffer, :jac_buffer, :grad_buffer, :hess_buffer, :con_scale, :jac_scale, :obj_scale) &&
        throw(ArgumentError("the instances of a vector of models have a `$name` each: that of `column(cb, b)`"))
    return getproperty(first(getfield(cb, :cols)), name)
end
nbatch(cb::BatchCallback) = length(cb.cols)
column(cb::BatchCallback, b) = cb.cols[b]
n_variables(cb::BatchCallback) = n_variables(column(cb, 1))
n_constraints(cb::BatchCallback) = n_constraints(column(cb, 1))
con_scales(cb::BatchCallback) = BatchVector([c.con_scale for c in cb.cols])

function create_callback(::Type{CB}, nlp::BatchedModels, ::Type{FVT}, ::Type{EQT}) where {CB <: AbstractCallback, FVT, EQT}
    cols = [create_callback(CB, m, FVT, EQT) for m in nlp.models]
    foreach(b -> _check_structure(cols[b], cols[1]), 2:length(cols))
    return length(cols) == 1 ? only(cols) : BatchCallback(cols)
end
# The callbacks of two instances have the same sizes, sparsity patterns and index sets of the bounds.
function _check_structure(cb::AbstractCallback, cb1::AbstractCallback)
    for f in fieldnames(typeof(cb1))
        x = getfield(cb1, f)
        x isa Union{Int, AbstractVector{Int}} && x != getfield(cb, f) && throw(ArgumentError(ONE_STRUCTURE))
    end
    return cb
end

# The objective and the Hessian of one instance, as those of a minimization
_eval_f_signed(cb, x, sense) = sense * eval_f_callback(cb, x)
_eval_lag_hess!(cb, x, l, hess, scale) = eval_lag_hess_callback!(cb, x, l, hess; obj_weight = scale)
