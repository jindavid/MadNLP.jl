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
Hessian, and sense of optimization.
"""
struct BatchedModels{T, MT, M <: AbstractNLPModel{T}} <: NLPModels.AbstractBatchNLPModel{T, MT}
    models::Vector{M}
    meta::NLPModels.BatchNLPModelMeta{T, MT}
end

function BatchedModels(models::AbstractVector{<:AbstractNLPModel{T}}) where {T}
    isempty(models) && throw(ArgumentError("a batch needs at least one model"))
    m1 = first(models)
    # the sparsity patterns, in arrays of the model's type
    function pattern(m)
        x0 = get_x0(m)
        jac, hess = (similar(x0, Int, get_nnzj(m)), similar(x0, Int, get_nnzj(m))), (similar(x0, Int, get_nnzh(m)), similar(x0, Int, get_nnzh(m)))
        NLPModels.jac_structure!(m, jac...)
        NLPModels.hess_structure!(m, hess...)
        return (jac, hess)
    end
    p1 = pattern(m1)
    for m in models
        get_nvar(m) == get_nvar(m1) && get_ncon(m) == get_ncon(m1) && get_nnzj(m) == get_nnzj(m1) &&
            get_nnzh(m) == get_nnzh(m1) && get_minimize(m) == get_minimize(m1) && pattern(m) == p1 ||
            throw(ArgumentError("the models of a batch must have one structure: the same numbers of variables, constraints and nonzeros, sparsity patterns and sense"))
    end
    columns(f) = reduce(hcat, [f(m) for m in models])
    meta = NLPModels.BatchNLPModelMeta{T, typeof(columns(get_x0))}(
        length(models), get_nvar(m1);
        x0 = columns(get_x0), lvar = columns(get_lvar), uvar = columns(get_uvar),
        ncon = get_ncon(m1), y0 = columns(get_y0), lcon = columns(get_lcon), ucon = columns(get_ucon),
        nnzj = get_nnzj(m1), nnzh = get_nnzh(m1), minimize = get_minimize(m1),
        name = "batch of $(length(models)) $(m1.meta.name)",
    )
    return BatchedModels(collect(models), meta)
end

nbatch(nlp::BatchedModels) = length(nlp.models)
column(nlp::BatchedModels, b) = nlp.models[b]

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

function create_callback(::Type{CB}, nlp::BatchedModels; kwargs...) where {CB <: AbstractCallback}
    _check_bound_classes(nlp)
    cols = [create_callback(CB, m; kwargs...) for m in nlp.models]
    return length(cols) == 1 ? only(cols) : BatchCallback(cols)
end

# The bounds of the instances must have the classes of those of instance 1, whose index sets are those
# of the batch.
function _check_bound_classes(nlp::NLPModels.AbstractBatchNLPModel{T}) where {T}
    m = nlp.meta
    same(A) = all(A .== view(A, :, 1:1))
    classes = (
        (m.lvar .== m.uvar, "fixed variables"), (m.lvar .> -T(Inf), "variable lower bounds"), (m.uvar .< T(Inf), "variable upper bounds"),
        (m.lcon .== m.ucon, "equality constraints"), (m.lcon .> -T(Inf), "constraint lower bounds"), (m.ucon .< T(Inf), "constraint upper bounds"),
    )
    for (A, name) in classes
        same(A) || throw(ArgumentError("the instances of a batch must have bounds of the same classes: their $name differ"))
    end
    return
end

# The objective and the Hessian of one instance, as those of a minimization
_eval_f_signed(cb, x, sense) = sense * eval_f_callback(cb, x)
_eval_lag_hess!(cb, x, l, hess, scale) = eval_lag_hess_callback!(cb, x, l, hess; obj_weight = scale)
