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

# The instances of a batch model for a batch solver.
#
# The solver of an instance is built on a `BatchInstanceModel`, which stores the vectors of the
# solver in the storage of the batch and evaluates the instance: directly if the batch model
# holds a model of each instance (`BatchedModels`), through the batch API otherwise.

# The meta of instance `b`: column `b` of the starting point, the bounds and the multipliers.
# Whether the Jacobian and the Hessian are sparse is a property of the model that evaluates
# the instance, with coordinate or with dense evaluations.
function instance_meta(
        model::NLPModels.AbstractBatchNLPModel{T}, b::Integer; sparse_jacobian::Bool = true, sparse_hessian::Bool = true,
    ) where {T}
    meta = model.meta
    column(A) = copyto!(similar(A, size(A, 1)), view(A, :, b))
    x0 = column(meta.x0)
    return NLPModelMeta{T, typeof(x0)}(
        meta.nvar;
        x0, lvar = column(meta.lvar), uvar = column(meta.uvar),
        ncon = meta.ncon, y0 = column(meta.y0), lcon = column(meta.lcon), ucon = column(meta.ucon),
        nnzj = meta.nnzj, nnzh = meta.nnzh, minimize = meta.minimize, islp = meta.islp, name = meta.name,
        sparse_jacobian, sparse_hessian,
        grad_available = meta.grad_available, jac_available = meta.jac_available,
        hess_available = meta.hess_available, jprod_available = meta.jprod_available,
        jtprod_available = meta.jtprod_available, hprod_available = meta.hprod_available,
    )
end

# The matrices of the batch evaluations that evaluate one instance (`BatchColumnModel`). Between
# two evaluations, the columns of `x` and `y` hold the starting points and multipliers of the batch.
struct BatchScratch{VT, MT}
    x::MT       # nvar × nbatch
    y::MT       # ncon × nbatch
    weights::VT # nbatch
    obj::VT     # nbatch
    grad::MT    # nvar × nbatch
    cons::MT    # ncon × nbatch
    jac::MT     # nnzj × nbatch
    hess::MT    # nnzh × nbatch
    jac_rows::Vector{Int} # the Jacobian pattern, for products without the batch model's own
    jac_cols::Vector{Int}
    lock::ReentrantLock   # one evaluation at a time: the instances may run as tasks
end

function BatchScratch(model::NLPModels.AbstractBatchNLPModel)
    meta = model.meta
    matrix(n) = similar(meta.x0, n, meta.nbatch)
    return BatchScratch(
        copyto!(matrix(meta.nvar), meta.x0), copyto!(matrix(meta.ncon), meta.y0),
        similar(meta.x0, meta.nbatch), similar(meta.x0, meta.nbatch),
        matrix(meta.nvar), matrix(meta.ncon), matrix(meta.nnzj), matrix(meta.nnzh),
        NLPModels.jac_structure(model)..., ReentrantLock(),
    )
end

# Instance `index` of a batch model, evaluated through the batch API: the point is written to
# column `index` of the points of the batch, the batch is evaluated, and column `index` of the
# result is read. The other columns hold the starting points of their instances, at which the
# batch model must evaluate. An evaluation of one instance costs an evaluation of the batch.
# The batch API evaluates the Jacobian and the Hessian in coordinates, so the model is sparse.
struct BatchColumnModel{T, VT, M <: NLPModels.AbstractBatchNLPModel{T}, S <: BatchScratch} <: AbstractNLPModel{T, VT}
    batch::M
    index::Int
    scratch::S
    meta::NLPModelMeta{T, VT}
    counters::NLPModels.Counters
end

# Evaluate the batch with `x`, and the multipliers `y` if given, in the column of the instance,
# and return `read()`, which reads the result of the instance. The instances share the scratch
# and may run as tasks, so the column is written, the batch evaluated and the result read under
# one lock; the column is restored before the lock is released.
function at_point(read, evaluate!, m::BatchColumnModel, x::AbstractVector, y = nothing)
    meta, s, b = m.batch.meta, m.scratch, m.index
    return @lock s.lock begin
        copyto!(view(s.x, :, b), x)
        y === nothing || copyto!(view(s.y, :, b), y)
        try
            evaluate!()
            read()
        finally
            copyto!(view(s.x, :, b), view(meta.x0, :, b))
            y === nothing || copyto!(view(s.y, :, b), view(meta.y0, :, b))
        end
    end
end

function NLPModels.obj(m::BatchColumnModel, x::AbstractVector)
    s, b = m.scratch, m.index
    return at_point(() -> only(Array(view(s.obj, b:b))), () -> NLPModels.obj!(m.batch, s.x, s.obj), m, x)
end
function NLPModels.grad!(m::BatchColumnModel, x::AbstractVector, g::AbstractVector)
    s = m.scratch
    return at_point(() -> copyto!(g, view(s.grad, :, m.index)), () -> grad!(m.batch, s.x, s.grad), m, x)
end
function NLPModels.cons!(m::BatchColumnModel, x::AbstractVector, c::AbstractVector)
    s = m.scratch
    return at_point(() -> copyto!(c, view(s.cons, :, m.index)), () -> cons!(m.batch, s.x, s.cons), m, x)
end
function NLPModels.jac_coord!(m::BatchColumnModel, x::AbstractVector, J::AbstractVector)
    s = m.scratch
    return at_point(() -> copyto!(J, view(s.jac, :, m.index)), () -> jac_coord!(m.batch, s.x, s.jac), m, x)
end
function NLPModels.hess_coord!(
        m::BatchColumnModel{T}, x::AbstractVector, y::AbstractVector, H::AbstractVector; obj_weight = one(T),
    ) where {T}
    s = m.scratch
    evaluate!() = (fill!(s.weights, obj_weight); hess_coord!(m.batch, s.x, s.y, s.weights, s.hess))
    return at_point(() -> copyto!(H, view(s.hess, :, m.index)), evaluate!, m, x, y)
end
# The product with the transposed Jacobian: the batch model's own when it has one, and otherwise
# from the Jacobian in coordinates, on the host (MadNLP needs it once per solve, for the
# multipliers of the fixed variables).
function NLPModels.jtprod!(m::BatchColumnModel{T}, x::AbstractVector, v::AbstractVector, Jtv::AbstractVector) where {T}
    s = m.scratch
    if m.batch.meta.jtprod_available && applicable(NLPModels.jtprod!, m.batch, s.x, s.y, s.grad)
        return at_point(() -> copyto!(Jtv, view(s.grad, :, m.index)), () -> NLPModels.jtprod!(m.batch, s.x, s.y, s.grad), m, x, v)
    end
    values = at_point(() -> Array(view(s.jac, :, m.index)), () -> jac_coord!(m.batch, s.x, s.jac), m, x)
    host_v = Array(v)
    product = zeros(T, length(Jtv))
    for (k, value) in enumerate(values)
        product[s.jac_cols[k]] += value * host_v[s.jac_rows[k]]
    end
    return copyto!(Jtv, product)
end
NLPModels.jac_structure!(m::BatchColumnModel, rows::AbstractVector, cols::AbstractVector) =
    jac_structure!(m.batch, rows, cols)
NLPModels.hess_structure!(m::BatchColumnModel, rows::AbstractVector, cols::AbstractVector) =
    hess_structure!(m.batch, rows, cols)

"""
    instance_models(model::AbstractBatchNLPModel)

The instances of a batch model, as `NLPModels.AbstractNLPModel`s that evaluate one instance
each. Those of [`BatchedModels`](@ref) are its models. Those of another batch model evaluate
the batch through the NLPModels batch API, with the point of the instance in its column and
the starting points of the other instances in theirs, and read the column of the instance:
this holds for any batch model, but an evaluation of one instance costs an evaluation of the
batch, and it fails if the batch model does not evaluate at the starting point of another
instance.
"""
instance_models(model::BatchedModels) = model.models
function instance_models(model::NLPModels.AbstractBatchNLPModel)
    scratch = BatchScratch(model)
    return map(1:model.meta.nbatch) do b
        BatchColumnModel(model, b, scratch, instance_meta(model, b), NLPModels.Counters())
    end
end

"""
    BatchInstanceModel(model::AbstractBatchNLPModel, b, storage::BatchStorage, inner)

Instance `b` of the batch model `model`, as an `NLPModels.AbstractNLPModel` for the solver of
that instance in a batch. Its meta holds column `b` of the starting point, of the bounds and
of the multipliers of `model`. The solver stores its vectors in `storage`: while the solver is
built ([`build_instance!`](@ref)), `create_array(instance, n)` is column `b` of a slot of the
storage ([`BatchStorage`](@ref)).

The evaluations are those of `inner`, a model of the instance ([`instance_models`](@ref)),
whose meta says whether they are sparse or dense. As in [`ModelBarrier`](@ref), `inner` and
`model` are fields of abstract type, so the solvers of the instances of all batch models with
one element type and one array type share their compiled code, and each evaluation is one
dynamic call.
"""
struct BatchInstanceModel{T, VT} <: AbstractNLPModel{T, VT}
    batch::NLPModels.AbstractBatchNLPModel
    index::Int
    inner::AbstractNLPModel{T, VT}
    meta::NLPModelMeta{T, VT}
    counters::NLPModels.Counters
    storage::BatchStorage{VT}
end

function BatchInstanceModel(
        model::NLPModels.AbstractBatchNLPModel, b::Integer, storage::BatchStorage, inner::AbstractNLPModel,
    )
    (; sparse_jacobian, sparse_hessian) = inner.meta
    meta = instance_meta(model, b; sparse_jacobian, sparse_hessian)
    return BatchInstanceModel(model, b, inner, meta, NLPModels.Counters(), storage)
end

"""
    BatchStorage(model::AbstractBatchNLPModel)

The storage of the solvers of the instances of `model`.
"""
BatchStorage(model::NLPModels.AbstractBatchNLPModel) = BatchStorage(similar(model.meta.x0, 0), model.meta.nbatch)

"""
    batch_instances(model::AbstractBatchNLPModel, storage::BatchStorage)

The instances of `model` as [`BatchInstanceModel`](@ref)s whose solvers store their vectors in
`storage`.
"""
batch_instances(model::NLPModels.AbstractBatchNLPModel, storage::BatchStorage) =
    [BatchInstanceModel(model, b, storage, inner) for (b, inner) in enumerate(instance_models(model))]

# A vector of the solver of the instance: in the storage of the batch while the solver is built,
# an ordinary vector otherwise. Arrays of another element type or shape are ordinary arrays.
function create_array(m::BatchInstanceModel, n::Integer)
    storage = m.storage
    return storage.building == m.index ? allocate_vector!(storage, n) : similar(get_x0(m), n)
end

NLPModels.obj(m::BatchInstanceModel{T}, x::AbstractVector) where {T} = Base.invokelatest(NLPModels.obj, m.inner, x)::T
NLPModels.grad!(m::BatchInstanceModel, x::AbstractVector, g::AbstractVector) =
    (Base.invokelatest(NLPModels.grad!, m.inner, x, g); g)
NLPModels.cons!(m::BatchInstanceModel, x::AbstractVector, c::AbstractVector) =
    (Base.invokelatest(NLPModels.cons!, m.inner, x, c); c)
NLPModels.jac_structure!(m::BatchInstanceModel, I::AbstractVector, J::AbstractVector) =
    (Base.invokelatest(NLPModels.jac_structure!, m.inner, I, J); (I, J))
NLPModels.hess_structure!(m::BatchInstanceModel, I::AbstractVector, J::AbstractVector) =
    (Base.invokelatest(NLPModels.hess_structure!, m.inner, I, J); (I, J))
NLPModels.jac_coord!(m::BatchInstanceModel, x::AbstractVector, J::AbstractVector) =
    (Base.invokelatest(NLPModels.jac_coord!, m.inner, x, J); J)
NLPModels.hess_coord!(
    m::BatchInstanceModel{T}, x::AbstractVector, y::AbstractVector, H::AbstractVector; obj_weight = one(T),
) where {T} = (Base.invokelatest(NLPModels.hess_coord!, m.inner, x, y, H; obj_weight = obj_weight); H)
NLPModels.jprod!(m::BatchInstanceModel, x::AbstractVector, v::AbstractVector, Jv::AbstractVector) =
    (Base.invokelatest(NLPModels.jprod!, m.inner, x, v, Jv); Jv)
NLPModels.jtprod!(m::BatchInstanceModel, x::AbstractVector, v::AbstractVector, Jtv::AbstractVector) =
    (Base.invokelatest(NLPModels.jtprod!, m.inner, x, v, Jtv); Jtv)
NLPModels.jac_dense!(m::BatchInstanceModel, x::AbstractVector, J::AbstractMatrix) =
    (Base.invokelatest(NLPModels.jac_dense!, m.inner, x, J); J)
NLPModels.hess_dense!(
    m::BatchInstanceModel{T}, x::AbstractVector, y::AbstractVector, H::AbstractMatrix; obj_weight = one(T),
) where {T} = (Base.invokelatest(NLPModels.hess_dense!, m.inner, x, y, H; obj_weight = obj_weight); H)

"""
    check_bound_structure(model::AbstractBatchNLPModel)

Throw an `ArgumentError` unless the bounds of all instances of `model` have the structure of
those of the first instance: the same bounds of the variables and of the constraints are
infinite, and the same variables are fixed (`lvar == uvar`) and the same constraints are
equalities (`lcon == ucon`). The solvers of the instances then have one layout.
"""
function check_bound_structure(model::NLPModels.AbstractBatchNLPModel{T}) where {T}
    meta = model.meta
    same(pattern) = all(pattern .== view(pattern, :, 1:1))
    for (bounds, l, u) in (("variables", meta.lvar, meta.uvar), ("constraints", meta.lcon, meta.ucon))
        same(l .== -T(Inf)) && same(u .== T(Inf)) && same(l .== u) && same(l .< u) || throw(
            ArgumentError(
                "the instances of a batch must have one structure: the bounds of the $bounds must be " *
                    "infinite, and equal to each other, in the same places in every instance",
            ),
        )
    end
    return
end
