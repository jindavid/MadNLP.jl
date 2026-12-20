#=
    Batches of models

A batch solver takes its instances as one model of the batch, a `NLPModels.AbstractBatchNLPModel`.
`BatchedModels` is the batch of a vector of models. The instances share their structure; each
has its own callback (`SparseCallback`), whose model is the instance's: its scaling, buffers and
evaluations are those of a single solve of the instance.
=#

"""
    BatchedModels(models)

The models `models` as the instances of a batch: instance `b` is `models[b]`
(`column(batch, b)`). The models have one structure: the numbers of variables and constraints,
the Jacobian and Hessian sparsity patterns and the sense of optimization; the solver of the
batch checks that their bounds have the same classes (finite or not, equal or not). Its batch
evaluations evaluate each model in turn.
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

The callback of a batch of several instances: `column(cb, b) = cols[b]` is the callback of
instance `b`. The structure of the instances (sizes, index sets) is that of instance 1, and the
fields of the callback are those of instance 1.
"""
struct BatchCallback{T, VT, FH, CB <: AbstractCallback{T, VT, FH}} <: AbstractCallback{T, VT, FH}
    cols::Vector{CB}
end
Base.getproperty(cb::BatchCallback, name::Symbol) =
    name === :cols ? getfield(cb, :cols) : getproperty(first(getfield(cb, :cols)), name)
nbatch(cb::BatchCallback) = length(cb.cols)
column(cb::BatchCallback, b) = cb.cols[b]

# The index sets of a callback that the instances of a batch share
const SHARED_INDEXES = (:ind_eq, :ind_ineq, :ind_fixed, :ind_lb, :ind_ub, :ind_llb, :ind_uub)

function create_callback(::Type{CB}, nlp::BatchedModels; kwargs...) where {CB <: AbstractCallback}
    cols = [create_callback(CB, m; kwargs...) for m in nlp.models]
    cb1 = first(cols)
    for (b, cb) in enumerate(cols), name in SHARED_INDEXES
        getproperty(cb, name) == getproperty(cb1, name) || throw(
            ArgumentError(
                "the instances of a batch must have bounds of the same classes: $name of instance $b differs from that of instance 1"
            )
        )
    end
    return length(cols) == 1 ? cb1 : BatchCallback(cols)
end
