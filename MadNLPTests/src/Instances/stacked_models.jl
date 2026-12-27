"""
    StackedModels(models, B = length(models); meta_options...)

A model of the batch API of NLPModels whose instances are the models `models`, each evaluated in
turn. It has `min(B, length(models))` columns. The keywords are those of its `BatchNLPModelMeta`.
"""
struct StackedModels{T, MT, M} <: NLPModels.AbstractBatchNLPModel{T, MT}
    models::Vector{M} # those of the columns
    meta::NLPModels.BatchNLPModelMeta{T, MT}
    all_models::Vector{M}
end
const COLUMN_DATA = (:x0, :lvar, :uvar, :y0, :lcon, :ucon)
function StackedModels(all_models, B = length(all_models); meta_options...)
    models = all_models[1:min(B, length(all_models))]
    m1 = first(models).meta
    columns(f) = reduce(hcat, [getfield(m.meta, f) for m in models])
    data = (f => columns(f) for f in COLUMN_DATA)
    sizes = (f => getfield(m1, f) for f in (:ncon, :nnzj, :nnzh, :minimize))
    meta = NLPModels.BatchNLPModelMeta{eltype(m1.x0), typeof(columns(:x0))}(length(models), m1.nvar; data..., sizes..., meta_options...)
    return StackedModels(models, meta, collect(all_models))
end
MadNLP.ninstances(s::StackedModels) = length(s.all_models)
function MadNLP.load_instances!(s::StackedModels, slots, instances)
    for (b, k) in zip(slots, instances)
        m = s.models[b] = s.all_models[k]
        foreach(f -> copyto!(view(getfield(s.meta, f), :, b), getfield(m.meta, f)), COLUMN_DATA)
    end
    return s
end

function NLPModels.obj!(s::StackedModels, X::AbstractMatrix, F::AbstractVector)
    return copyto!(F, [NLPModels.obj(m, X[:, b]) for (b, m) in enumerate(s.models)])
end
for (f, n) in ((:grad!, :nvar), (:cons!, :ncon), (:jac_coord!, :nnzj))
    @eval function NLPModels.$f(s::StackedModels, X::AbstractMatrix, out::AbstractMatrix)
        for (b, m) in enumerate(s.models)
            v = similar(out, s.meta.$n)
            NLPModels.$f(m, X[:, b], v)
            copyto!(view(out, :, b), v)
        end
        return out
    end
end
function NLPModels.hess_coord!(s::StackedModels, X::AbstractMatrix, Y::AbstractMatrix, w::AbstractVector, H::AbstractMatrix)
    weights = Array(w)
    for (b, m) in enumerate(s.models)
        v = similar(H, s.meta.nnzh)
        NLPModels.hess_coord!(m, X[:, b], Y[:, b], v; obj_weight = weights[b])
        copyto!(view(H, :, b), v)
    end
    return H
end
function NLPModels.jtprod!(s::StackedModels, X::AbstractMatrix, Y::AbstractMatrix, JTV::AbstractMatrix)
    s.meta.jtprod_available || error("this model has no jtprod!")
    for (b, m) in enumerate(s.models)
        v = similar(JTV, s.meta.nvar)
        NLPModels.jtprod!(m, X[:, b], Y[:, b], v)
        copyto!(view(JTV, :, b), v)
    end
    return JTV
end
NLPModels.jac_structure!(s::StackedModels, rows::AbstractVector, cols::AbstractVector) = NLPModels.jac_structure!(first(s.models), rows, cols)
NLPModels.hess_structure!(s::StackedModels, rows::AbstractVector, cols::AbstractVector) = NLPModels.hess_structure!(first(s.models), rows, cols)
