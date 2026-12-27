"""
    StackedModels(models; meta_options...)

A model of the batch API of NLPModels whose instances are the models `models`, each evaluated in
turn. The keywords are those of its `BatchNLPModelMeta`.
"""
struct StackedModels{T, MT, M} <: NLPModels.AbstractBatchNLPModel{T, MT}
    models::Vector{M}
    meta::NLPModels.BatchNLPModelMeta{T, MT}
end
function StackedModels(models; meta_options...)
    m1 = first(models).meta
    columns(f) = reduce(hcat, [getfield(m.meta, f) for m in models])
    data = (f => columns(f) for f in (:x0, :lvar, :uvar, :y0, :lcon, :ucon))
    sizes = (f => getfield(m1, f) for f in (:ncon, :nnzj, :nnzh, :minimize))
    meta = NLPModels.BatchNLPModelMeta{eltype(m1.x0), typeof(columns(:x0))}(length(models), m1.nvar; data..., sizes..., meta_options...)
    return StackedModels(models, meta)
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
