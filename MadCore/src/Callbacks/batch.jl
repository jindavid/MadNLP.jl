#=
    Batches of models

A batch solver takes its instances as one model of the batch, a `NLPModels.AbstractBatchNLPModel`.
`BatchedModels` is the batch of a vector of models. The instances share their structure; each
has its own callback (`SparseCallback`), whose model is the instance's: its scaling, buffers and
evaluations are those of a single solve of the instance. A model of the batch API itself is
evaluated for all instances in one call (`BatchEvaluation`); the callback of an instance has
its instance as a model, `BatchColumnModel`, for its setup and its results.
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

nbatch(nlp::NLPModels.AbstractBatchNLPModel) = nlp.meta.nbatch
column(nlp::NLPModels.AbstractBatchNLPModel, b) = BatchColumnModel(nlp, b)
nbatch(nlp::BatchedModels) = length(nlp.models)
column(nlp::BatchedModels, b) = nlp.models[b]

"""
    BatchModelBarrier(nlp)

The batch model `nlp` behind an abstractly typed field, as `ModelBarrier` for one model: the
solver of a batch is compiled once for all batch models of one element and array type, and its
compilation does not go through the type of the model (the type of a model of ExaModels holds
its expressions). `madnlp(nlp)` wraps a batch model so unless `specialize_model = true`.
"""
struct BatchModelBarrier{T, MT} <: NLPModels.AbstractBatchNLPModel{T, MT}
    inner::NLPModels.AbstractBatchNLPModel{T, MT}
    meta::NLPModels.BatchNLPModelMeta{T, MT}
    BatchModelBarrier{T, MT}(@nospecialize(inner), meta) where {T, MT} = new{T, MT}(inner, meta)
end
BatchModelBarrier(@nospecialize(nlp::NLPModels.AbstractBatchNLPModel)) =
    _batch_model_barrier(nlp, Base.invokelatest(getproperty, nlp, :meta)::NLPModels.BatchNLPModelMeta)
_batch_model_barrier(@nospecialize(nlp), meta::NLPModels.BatchNLPModelMeta{T, MT}) where {T, MT} = BatchModelBarrier{T, MT}(nlp, meta)
BatchModelBarrier(nlp::BatchModelBarrier) = nlp
BatchModelBarrier(nlp::BatchedModels) = nlp

NLPModels.obj!(m::BatchModelBarrier, X::AbstractMatrix, F::AbstractVector) = (Base.invokelatest(NLPModels.obj!, m.inner, X, F); F)
NLPModels.grad!(m::BatchModelBarrier, X::AbstractMatrix, G::AbstractMatrix) = (Base.invokelatest(NLPModels.grad!, m.inner, X, G); G)
NLPModels.cons!(m::BatchModelBarrier, X::AbstractMatrix, C::AbstractMatrix) = (Base.invokelatest(NLPModels.cons!, m.inner, X, C); C)
NLPModels.jac_coord!(m::BatchModelBarrier, X::AbstractMatrix, J::AbstractMatrix) = (Base.invokelatest(NLPModels.jac_coord!, m.inner, X, J); J)
NLPModels.hess_coord!(m::BatchModelBarrier, X::AbstractMatrix, Y::AbstractMatrix, w::AbstractVector, H::AbstractMatrix) =
    (Base.invokelatest(NLPModels.hess_coord!, m.inner, X, Y, w, H); H)
NLPModels.jtprod!(m::BatchModelBarrier, X::AbstractMatrix, V::AbstractMatrix, JTV::AbstractMatrix) =
    (Base.invokelatest(NLPModels.jtprod!, m.inner, X, V, JTV); JTV)
NLPModels.jac_structure!(m::BatchModelBarrier, rows::AbstractVector, cols::AbstractVector) =
    (Base.invokelatest(NLPModels.jac_structure!, m.inner, rows, cols); (rows, cols))
NLPModels.hess_structure!(m::BatchModelBarrier, rows::AbstractVector, cols::AbstractVector) =
    (Base.invokelatest(NLPModels.hess_structure!, m.inner, rows, cols); (rows, cols))

"""
    BatchColumnModel(nlp, b)

Instance `b` of the batch model `nlp` as a model of one instance, with the data (starting point,
bounds, multipliers) of column `b` of those of the batch. Its evaluations evaluate the batch
with every column at the given point and keep column `b`: the solver evaluates the batch itself,
and the model of an instance serves the setup of its callback and its results.
"""
struct BatchColumnModel{T, VT, BM <: NLPModels.AbstractBatchNLPModel{T}} <: AbstractNLPModel{T, VT}
    batch::BM
    b::Int
    meta::NLPModels.NLPModelMeta{T, VT}
    counters::NLPModels.Counters
end

function BatchColumnModel(nlp::NLPModels.AbstractBatchNLPModel{T}, b::Integer) where {T}
    m = nlp.meta
    col(A) = _column_object(A, b)
    meta = NLPModels.NLPModelMeta{T, typeof(col(m.x0))}(
        m.nvar; x0 = col(m.x0), lvar = col(m.lvar), uvar = col(m.uvar), ncon = m.ncon, y0 = col(m.y0),
        lcon = col(m.lcon), ucon = col(m.ucon), nnzj = m.nnzj, nnzh = m.nnzh, minimize = m.minimize,
        name = "$(m.name), instance $b",
    )
    return BatchColumnModel(nlp, Int(b), meta, NLPModels.Counters())
end
# Instance `b`, with the index sets of the bounds of `meta1` (those of instance 1), when the bounds
# of the instances have the same classes: the index sets of a model are found on the device of
# its arrays, a search and a copy each.
function BatchColumnModel(nlp::NLPModels.AbstractBatchNLPModel{T}, b::Integer, meta1::NLPModels.NLPModelMeta{T, VT}) where {T, VT}
    col(A) = _column_object(A, b)
    values = (;
        x0 = col(nlp.meta.x0), lvar = col(nlp.meta.lvar), uvar = col(nlp.meta.uvar), y0 = col(nlp.meta.y0), lcon = col(nlp.meta.lcon),
        ucon = col(nlp.meta.ucon), name = "$(nlp.meta.name), instance $b",
    )
    fields = (haskey(values, f) ? values[f] : getfield(meta1, f) for f in fieldnames(NLPModels.NLPModelMeta))
    return BatchColumnModel(nlp, Int(b), NLPModels.NLPModelMeta{T, VT}(fields...), NLPModels.Counters())
end

# The batch evaluated with every column at `x`: column `b` of the result `f!(X, out)`
function _instance_evaluation(f!, m::BatchColumnModel, x, n)
    X = similar(x, length(x), nbatch(m.batch))
    X .= x
    out = similar(x, n, nbatch(m.batch))
    f!(X, out)
    return out[:, m.b]
end
NLPModels.obj(m::BatchColumnModel, x::AbstractVector) =
    only(Array(_instance_evaluation((X, F) -> NLPModels.obj!(m.batch, X, vec(F)), m, x, 1)))
NLPModels.grad!(m::BatchColumnModel, x::AbstractVector, g::AbstractVector) =
    copyto!(g, _instance_evaluation((X, G) -> NLPModels.grad!(m.batch, X, G), m, x, m.meta.nvar))
NLPModels.cons!(m::BatchColumnModel, x::AbstractVector, c::AbstractVector) =
    copyto!(c, _instance_evaluation((X, C) -> NLPModels.cons!(m.batch, X, C), m, x, m.meta.ncon))
NLPModels.jac_coord!(m::BatchColumnModel, x::AbstractVector, J::AbstractVector) =
    copyto!(J, _instance_evaluation((X, V) -> NLPModels.jac_coord!(m.batch, X, V), m, x, m.meta.nnzj))
function NLPModels.hess_coord!(m::BatchColumnModel{T}, x::AbstractVector, y::AbstractVector, H::AbstractVector; obj_weight = one(T)) where {T}
    Y = similar(y, length(y), nbatch(m.batch))
    Y .= y
    w = fill!(similar(x, nbatch(m.batch)), obj_weight)
    return copyto!(H, _instance_evaluation((X, V) -> NLPModels.hess_coord!(m.batch, X, Y, w, V), m, x, m.meta.nnzh))
end
function NLPModels.jtprod!(m::BatchColumnModel{T}, x::AbstractVector, y::AbstractVector, Jtv::AbstractVector) where {T}
    if m.batch.meta.jtprod_available
        Y = similar(y, length(y), nbatch(m.batch))
        Y .= y
        return copyto!(Jtv, _instance_evaluation((X, V) -> NLPModels.jtprod!(m.batch, X, Y, V), m, x, m.meta.nvar))
    end
    # from the Jacobian, on the host
    rows, cols = NLPModels.jac_structure(m)
    J = similar(x, m.meta.nnzj)
    values, yh, out = Array(NLPModels.jac_coord!(m, x, J)), Array(y), zeros(T, m.meta.nvar)
    for k in eachindex(values)
        out[cols[k]] += values[k] * yh[rows[k]]
    end
    return copyto!(Jtv, out)
end
NLPModels.jac_structure!(m::BatchColumnModel, rows::AbstractVector, cols::AbstractVector) =
    NLPModels.jac_structure!(m.batch, rows, cols)
NLPModels.hess_structure!(m::BatchColumnModel, rows::AbstractVector, cols::AbstractVector) =
    NLPModels.hess_structure!(m.batch, rows, cols)

"""
    BatchCallback(cols, evaluation = nothing)

The callback of a batch of several instances: `column(cb, b) = cols[b]` is the callback of
instance `b`. The structure of the instances (sizes, index sets) is that of instance 1, and the
fields of the callback are those of instance 1. The instances are evaluated each by its callback,
or all together by `evaluation`, a [`BatchEvaluation`](@ref).
"""
struct BatchCallback{T, VT, FH, CB <: AbstractCallback{T, VT, FH}, E} <: AbstractCallback{T, VT, FH}
    cols::Vector{CB}
    evaluation::E
end
BatchCallback(cols::Vector) = BatchCallback(cols, nothing)
Base.getproperty(cb::BatchCallback, name::Symbol) =
    name === :cols || name === :evaluation ? getfield(cb, name) : getproperty(first(getfield(cb, :cols)), name)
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

"""
    BatchEvaluation

The evaluation of the instances of a batch model in one call of its batch API, with the scaling
of each instance. Its arrays have a column per instance, which are the arrays of the callback of
that instance: the buffers (`con_buffer`, `jac_buffer`, `grad_buffer`, `hess_buffer`), the scaling
of the constraints and of the Jacobian (`con_scale`, `jac_scale`), and, with fixed variables
made parameters, the point and the gradient in all variables (`x_full`, `g_full`). `obj_scale` is
the scaling of the objective of each instance, a row; `free` the free variables, and the rows
of their gradient and their nonzeros.
"""
struct BatchEvaluation{BM, MB, VT, V, F}
    nlp::BM
    con_buffer::MB
    jac_buffer::MB
    grad_buffer::MB
    hess_buffer::MB
    con_scale::MB
    jac_scale::MB
    obj_scale::MB
    x_full::Union{Nothing, MB}
    g_full::Union{Nothing, MB}
    free::F
    obj::VT # the objectives of the instances, on the device of the batch
    obj_host::Vector{V}
    weights::VT # the weights of the objective in the Hessian
    weights_host::Vector{V}
end

function create_callback(::Type{CB}, nlp::NLPModels.AbstractBatchNLPModel{T}; kwargs...) where {CB <: AbstractCallback, T}
    B = nbatch(nlp)
    cb1 = create_callback(CB, column(nlp, 1); kwargs...)
    B == 1 && return cb1
    cb1 isa SparseCallback || throw(ArgumentError("a batch model of several instances needs a SparseCallback"))
    _check_bound_classes(nlp, cb1)
    # the arrays of values of the instances, a column per instance
    batch_of(a) = BatchMatrix(repeat(a, 1, B))
    con_buffer, jac_buffer, grad_buffer, hess_buffer, con_scale, jac_scale =
        map(batch_of, (cb1.con_buffer, cb1.jac_buffer, cb1.grad_buffer, cb1.hess_buffer, cb1.con_scale, cb1.jac_scale))
    fh = cb1.fixed_handler
    fixed = fh isa MakeParameter
    x_full = fixed ? BatchMatrix(copy(nlp.meta.lvar)) : nothing
    g_full = fixed ? batch_of(fh.g_full) : nothing
    cols = map(1:B) do b
        handler = fixed ? MakeParameter(fh.free, fh.fixed, fh.ind_jac_free, fh.ind_hess_free, Ref(T(NaN)), column(x_full, b), column(g_full, b)) : fh
        model = b == 1 ? cb1.nlp : BatchColumnModel(nlp, b, cb1.nlp.meta)
        values = (;
            nlp = model, con_buffer = column(con_buffer, b), jac_buffer = column(jac_buffer, b), grad_buffer = column(grad_buffer, b),
            hess_buffer = column(hess_buffer, b), obj_scale = Ref(one(T)), con_scale = column(con_scale, b),
            jac_scale = column(jac_scale, b), fixed_handler = handler,
        )
        SparseCallback((haskey(values, f) ? values[f] : Base.inferencebarrier(getfield(cb1, f)) for f in fieldnames(SparseCallback))...)
    end
    obj = similar(nlp.meta.x0, B)
    # the free variables, and the rows of their gradient and their nonzeros
    free = fixed ? (
            variables = fh.free, ind_jac = fh.ind_jac_free, g = view(g_full, fh.free, :),
            jac = view(jac_buffer, fh.ind_jac_free, :), hess = view(hess_buffer, fh.ind_hess_free, :),
        ) : nothing
    evaluation = BatchEvaluation(
        nlp, con_buffer, jac_buffer, grad_buffer, hess_buffer, con_scale, jac_scale, BatchMatrix(fill!(similar(obj, 1, B), one(T))),
        x_full, g_full, free, obj, Vector{T}(undef, B), similar(obj), Vector{T}(undef, B),
    )
    return BatchCallback(cols, evaluation)
end

# The multipliers of the fixed variables of the instances of a batch model (update_z! of each
# instance), with one evaluation of the gradients and the Jacobians of the batch: an evaluation
# of the model of one instance evaluates the whole batch.
updates_z_together(cb) = false
updates_z_together(::BatchCallback{T, VT, <:MakeParameter, CB, <:BatchEvaluation}) where {T, VT, CB} = true
function update_z_together!(cb::BatchCallback{T}, stats) where {T}
    E = cb.evaluation
    X = E.x_full.data
    B = nbatch(cb)
    Y = similar(X, size(E.con_buffer, 1), B)
    for b in 1:B
        copyto!(view(X, :, b), stats[b].solution)
        copyto!(view(Y, :, b), stats[b].multipliers)
    end
    G = lagrangian_gradient!(cb, X, Y)
    ind_fixed, sign = cb.fixed_handler.fixed, cb.obj_sign
    for b in 1:B
        g_fixed = _column_rows(view(G, :, b), ind_fixed)
        _column_rows(stats[b].multipliers_L, ind_fixed) .= sign .* max.(zero(T), sign .* g_fixed)
        _column_rows(stats[b].multipliers_U, ind_fixed) .= sign .* max.(zero(T), .-sign .* g_fixed)
    end
    return
end

# The gradients of the Lagrangians of the instances of a batch model, ∇f + ∇cᵀy at the points `X`
# (in all variables) with the multipliers `Y`, in `cb.evaluation.g_full`
function lagrangian_gradient!(cb::BatchCallback{T}, X, Y) where {T}
    E = cb.evaluation
    G = E.g_full.data
    B, nvar = nbatch(cb), size(X, 1)
    NLPModels.grad!(E.nlp, X, G) # ∇f
    JTV = similar(G) # ∇cᵀ y
    if E.nlp.meta.jtprod_available
        NLPModels.jtprod!(E.nlp, X, Y, JTV)
    else
        # from the Jacobians, on the host
        rows, cols = NLPModels.jac_structure(column(cb, 1).nlp)
        values, yh = Array(NLPModels.jac_coord!(E.nlp, X, E.jac_buffer.data)), Array(Y)
        out = zeros(T, nvar, B)
        for b in 1:B, k in eachindex(rows)
            out[cols[k], b] += values[k, b] * yh[rows[k], b]
        end
        copyto!(JTV, out)
    end
    G .+= JTV
    return G
end

# The instances of a batch model have bounds of the same classes as instance 1: the index sets
# of its callback are those of every instance.
function _check_bound_classes(nlp::NLPModels.AbstractBatchNLPModel{T}, cb1) where {T}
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

# The point of the evaluation of the batch for the variables `X` of the instances: `X` itself, or
# all variables with the fixed ones, of which the callbacks of the instances keep no copy.
_full_point(E::BatchEvaluation, cb, X) = E.x_full === nothing ? X.data : _full_point!(E, cb, X)
function _full_point!(E::BatchEvaluation, cb, X)
    _rows(E.x_full.data, E.free.variables) .= X.data
    for b in 1:nbatch(cb)
        column(cb, b).fixed_handler.hash_x[] = NaN
    end
    return E.x_full.data
end

# The initialization of the instances of the mask `M`: each by its callback, or the constraints
# of all instances of a batch model in one evaluation
initialize!(cb::AbstractCallback, x, xl, xu, y, rhs, ind_ineq, M; kwargs...) =
    foreach_column(M, cb, x, xl, xu, y, rhs) do cb, x, xl, xu, y, rhs
    initialize!(cb, x, xl, xu, y, rhs, ind_ineq; kwargs...)
end
function initialize!(cb::BatchCallback{T, VT, FH, CB, <:BatchEvaluation}, x, xl, xu, y, rhs, ind_ineq, M; kwargs...) where {T, VT, FH, CB}
    foreach_column(M, cb, x, xl, xu, y) do cb, x, xl, xu, y
        initialize_point!(cb, x, xl, xu, y; kwargs...)
    end
    E = cb.evaluation
    NLPModels.cons!(E.nlp, _full_point(E, cb, variable(x)), E.con_buffer.data)
    E.con_buffer .*= E.con_scale
    foreach_column(M, cb, x, xl, xu, rhs) do cb, x, xl, xu, rhs
        initialize_slacks!(cb, x, xl, xu, rhs, ind_ineq; kwargs...)
    end
    return
end

# The scaling of the instances of the mask `M`: each by its callback, or from the Jacobian and the
# gradient of all instances of a batch model in one evaluation each
set_scaling!(cb::AbstractCallback, x, xl, xu, y, rhs, ind_ineq, nlp_scaling_max_gradient, M) =
    foreach_column(set_scaling!, M, cb, x, xl, xu, y, rhs, ind_ineq, nlp_scaling_max_gradient)
function set_scaling!(cb::BatchCallback{T, VT, FH, CB, <:BatchEvaluation}, x, xl, xu, y, rhs, ind_ineq, nlp_scaling_max_gradient, M) where {T, VT, FH, CB}
    E = cb.evaluation
    X = _full_point(E, cb, variable(x))
    NLPModels.jac_coord!(E.nlp, X, E.jac_buffer.data)
    NLPModels.grad!(E.nlp, X, (E.g_full === nothing ? E.grad_buffer : E.g_full).data)
    for b in M
        cb_b = column(cb, b)
        # as eval_jac_callback! and eval_grad_f_callback!, with the scaling of one
        jac = E.free === nothing ? copy(cb_b.jac_buffer) : cb_b.jac_buffer[E.free.ind_jac]
        E.free === nothing || (cb_b.grad_buffer .= view(column(E.g_full, b), E.free.variables))
        apply_scaling!(cb_b, column(x, b), column(xl, b), column(xu, b), column(y, b), column(rhs, b), ind_ineq, nlp_scaling_max_gradient, jac)
    end
    copyto!(E.obj_scale.data, [column(cb, b).obj_scale[] for b in 1:nbatch(cb)])
    return
end
