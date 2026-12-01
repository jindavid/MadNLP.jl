# Batches of problem instances of one structure, as NLPModels batch models.

"""
    BatchedModels(models)

`models`, NLPModels of one structure (the same numbers of variables and constraints, the same
Jacobian and Hessian sparsity patterns, the same sense of optimization), as an
`NLPModels.AbstractBatchNLPModel` whose batch evaluations evaluate each model in turn. Its
instance `b` is `models[b]`.
"""
struct BatchedModels{T, VT, MT, M <: AbstractNLPModel{T, VT}} <: NLPModels.AbstractBatchNLPModel{T, MT}
    models::Vector{M}
    meta::NLPModels.BatchNLPModelMeta{T, MT}
end

function BatchedModels(models::AbstractVector{<:AbstractNLPModel{T, VT}}) where {T, VT}
    isempty(models) && throw(ArgumentError("a batch needs at least one model"))
    first_model = first(models)
    jac_pattern(m) = NLPModels.jac_structure(m)
    hess_pattern(m) = NLPModels.hess_structure(m)
    pattern = (jac_pattern(first_model), hess_pattern(first_model))
    for m in models
        same = get_nvar(m) == get_nvar(first_model) && get_ncon(m) == get_ncon(first_model) &&
            get_nnzj(m) == get_nnzj(first_model) && get_nnzh(m) == get_nnzh(first_model) &&
            get_minimize(m) == get_minimize(first_model) && (jac_pattern(m), hess_pattern(m)) == pattern
        same || throw(ArgumentError("the models of a batch must have one structure"))
    end
    columns(f) = reduce(hcat, [f(m) for m in models])
    MT = typeof(columns(get_x0))
    meta = NLPModels.BatchNLPModelMeta{T, MT}(
        length(models), get_nvar(first_model);
        x0 = columns(get_x0), lvar = columns(get_lvar), uvar = columns(get_uvar),
        ncon = get_ncon(first_model), y0 = columns(get_y0), lcon = columns(get_lcon), ucon = columns(get_ucon),
        nnzj = get_nnzj(first_model), nnzh = get_nnzh(first_model), minimize = get_minimize(first_model),
        islp = first_model.meta.islp, name = "batch of $(length(models)) $(first_model.meta.name)",
    )
    return BatchedModels{T, VT, MT, eltype(models)}(collect(models), meta)
end

"""
    instance_model(model::AbstractBatchNLPModel, b)

The instance `b` of a batch model, as an `NLPModels.AbstractNLPModel`.
"""
instance_model(model::BatchedModels, b::Integer) = model.models[b]

function NLPModels.obj!(model::BatchedModels, bx::AbstractMatrix, bf::AbstractVector)
    copyto!(bf, [obj(m, view(bx, :, b)) for (b, m) in enumerate(model.models)])
    return bf
end
for (f!, args) in ((:grad!, (:bx,)), (:cons!, (:bx,)), (:jac_coord!, (:bx,)))
    @eval function NLPModels.$f!(model::BatchedModels, bx::AbstractMatrix, out::AbstractMatrix)
        for (b, m) in enumerate(model.models)
            $f!(m, view(bx, :, b), view(out, :, b))
        end
        return out
    end
end
function NLPModels.hess_coord!(
        model::BatchedModels, bx::AbstractMatrix, by::AbstractMatrix, bobj_weight::AbstractVector, bhvals::AbstractMatrix,
    )
    weights = Array(bobj_weight)
    for (b, m) in enumerate(model.models)
        hess_coord!(m, view(bx, :, b), view(by, :, b), view(bhvals, :, b); obj_weight = weights[b])
    end
    return bhvals
end
NLPModels.jac_structure!(model::BatchedModels, rows::AbstractVector, cols::AbstractVector) =
    jac_structure!(first(model.models), rows, cols)
NLPModels.hess_structure!(model::BatchedModels, rows::AbstractVector, cols::AbstractVector) =
    hess_structure!(first(model.models), rows, cols)
