#=
    Batches of models

A batch solver takes its instances as one model, a `NLPModels.AbstractBatchNLPModel`: a vector of
models as `BatchedModels`, or a model of the batch API. The instances have one structure, and each
has a callback of its own (`SparseCallback`) with its scaling and buffers. The callback of a vector
of models evaluates each model in turn. A model of the batch API evaluates all instances in one
call (`BatchEvaluation`), also if there is only one.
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

nbatch(nlp::NLPModels.AbstractBatchNLPModel) = nlp.meta.nbatch
column(nlp::NLPModels.AbstractBatchNLPModel, b) = BatchColumnModel(nlp, b)
nbatch(nlp::BatchedModels) = length(nlp.models)
column(nlp::BatchedModels, b) = nlp.models[b]

BatchModelBarrier(nlp::BatchedModels) = nlp

"""
    BatchColumnModel(nlp, b)

Instance `b` of the batch model `nlp`: its data (starting point, bounds, multipliers), column `b` of
those of the batch, and its structure. It has no evaluations, as the solver evaluates the batch
model.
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
# Instance `b` with the index sets of the bounds of instance 1, whose meta is `meta1`: on a GPU,
# finding them takes a search and a copy each.
function BatchColumnModel(nlp::NLPModels.AbstractBatchNLPModel{T}, b::Integer, meta1::NLPModels.NLPModelMeta{T, VT}) where {T, VT}
    col(A) = _column_object(A, b)
    values = (;
        x0 = col(nlp.meta.x0), lvar = col(nlp.meta.lvar), uvar = col(nlp.meta.uvar), y0 = col(nlp.meta.y0), lcon = col(nlp.meta.lcon),
        ucon = col(nlp.meta.ucon), name = "$(nlp.meta.name), instance $b",
    )
    fields = (haskey(values, f) ? values[f] : getfield(meta1, f) for f in fieldnames(NLPModels.NLPModelMeta))
    return BatchColumnModel(nlp, Int(b), NLPModels.NLPModelMeta{T, VT}(fields...), NLPModels.Counters())
end

NLPModels.jac_structure!(m::BatchColumnModel, rows::AbstractVector, cols::AbstractVector) =
    NLPModels.jac_structure!(m.batch, rows, cols)
NLPModels.hess_structure!(m::BatchColumnModel, rows::AbstractVector, cols::AbstractVector) =
    NLPModels.hess_structure!(m.batch, rows, cols)

"""
    BatchEvaluation

The evaluation of all instances of a batch model in one call of its batch API. The columns of its
arrays are the arrays of the callbacks of the instances: the buffers (`con_buffer`, `jac_buffer`,
`grad_buffer`, `hess_buffer`), the scaling of the constraints and of the Jacobian (`con_scale`,
`jac_scale`), and, with fixed variables made parameters, the point and the gradient in all
variables (`x_full`, `g_full`). `obj_scale` is a row, the scaling of the objectives; `free` holds
the free variables, and the rows of their gradient and nonzeros.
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

"""
    BatchCallback(cols, evaluation = nothing)

The callback of a batch, `column(cb, b) = cols[b]` that of instance `b`. The instances are evaluated
each by its callback, or together by `evaluation`, a [`BatchEvaluation`](@ref). A field with the
values of the instances (`con_scale`) is that of `evaluation`; without one, only their callbacks have
it. The instances share the other fields (sizes, index sets), read from instance 1.
"""
struct BatchCallback{T, VT, FH, CB <: AbstractCallback{T, VT, FH}, E} <: AbstractCallback{T, VT, FH}
    cols::Vector{CB}
    evaluation::E
end
BatchCallback(cols::Vector) = BatchCallback(cols, nothing)
const TogetherCallback{T, VT, FH, CB, E <: BatchEvaluation} = BatchCallback{T, VT, FH, CB, E}
function Base.getproperty(cb::BatchCallback, name::Symbol)
    hasfield(BatchCallback, name) && return getfield(cb, name)
    if hasfield(BatchEvaluation, name)
        cb isa TogetherCallback && return getfield(getfield(cb, :evaluation), name)
        throw(ArgumentError("the instances of a vector of models have a `$name` each: that of `column(cb, b)`"))
    end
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

function create_callback(::Type{CB}, nlp::NLPModels.AbstractBatchNLPModel{T}; kwargs...) where {CB <: AbstractCallback, T}
    B = nbatch(nlp)
    cb1 = create_callback(CB, column(nlp, 1); kwargs...)
    cb1 isa SparseCallback || throw(ArgumentError("a batch model needs a SparseCallback"))
    _check_bound_classes(nlp)
    # the arrays of values of the instances, a column per instance
    con_buffer, jac_buffer, grad_buffer, hess_buffer, con_scale, jac_scale =
        map(a -> batch(a, B), (cb1.con_buffer, cb1.jac_buffer, cb1.grad_buffer, cb1.hess_buffer, cb1.con_scale, cb1.jac_scale))
    fh = cb1.fixed_handler
    fixed = fh isa MakeParameter
    x_full = fixed ? copyto!(batch(fh.x_full, B), nlp.meta.lvar) : nothing
    g_full = fixed ? batch(fh.g_full, B) : nothing
    cols = map(1:B) do b
        handler = fixed ? MakeParameter(fh.free, fh.fixed, fh.ind_jac_free, fh.ind_hess_free, Ref(T(NaN)), column(x_full, b), column(g_full, b)) : fh
        model = b == 1 ? cb1.nlp : BatchColumnModel(nlp, b, cb1.nlp.meta)
        values = (;
            nlp = model, con_buffer = column(con_buffer, b), jac_buffer = column(jac_buffer, b), grad_buffer = column(grad_buffer, b),
            hess_buffer = column(hess_buffer, b), obj_scale = Ref(one(T)), con_scale = column(con_scale, b),
            jac_scale = column(jac_scale, b), fixed_handler = handler,
        )
        # (read in a loop, a field of `cb1` has the union of all field types for Julia, whose inference
        # would go through the constructor with it: the barrier hides the union)
        SparseCallback((haskey(values, f) ? values[f] : Base.inferencebarrier(getfield(cb1, f)) for f in fieldnames(SparseCallback))...)
    end
    obj = similar(nlp.meta.x0, B)
    # the free variables, and the rows of their gradient and their nonzeros
    free = fixed ? (
            variables = fh.free, ind_jac = fh.ind_jac_free, g = view(g_full, fh.free, :),
            jac = view(jac_buffer, fh.ind_jac_free, :), hess = view(hess_buffer, fh.ind_hess_free, :),
        ) : nothing
    evaluation = BatchEvaluation(
        nlp, con_buffer, jac_buffer, grad_buffer, hess_buffer, con_scale, jac_scale, batch(fill!(similar(obj, 1), one(T)), B),
        x_full, g_full, free, obj, Vector{T}(undef, B), similar(obj), Vector{T}(undef, B),
    )
    return BatchCallback(cols, evaluation)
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

# The data of a batch as the batch API takes them: a matrix, also for one instance
_matrix(A::BatchMatrix) = A.data
_matrix(A::BatchOfOne) = reshape(A.data, :, 1)

# The point of the evaluation of the batch for the variables `x` of the instances: `x` itself, or
# all variables with the fixed ones
function _full_point(E::BatchEvaluation, x)
    E.x_full === nothing && return _matrix(x)
    _rows(E.x_full, E.free.variables) .= x.data
    return _matrix(E.x_full)
end

# The objective and the Hessian of one instance, as those of a minimization
_eval_f_signed(cb, x, sense) = sense * eval_f_callback(cb, x)
_eval_lag_hess!(cb, x, l, hess, scale) = eval_lag_hess_callback!(cb, x, l, hess; obj_weight = scale)

# The evaluations of a batch model: one call for all instances, as the batch API has no mask, and the
# results of the instances of `M`
@noinline function colmap!(f::AbstractVector, ::typeof(_eval_f_signed), M, cb::TogetherCallback, x, sense)
    E = cb.evaluation
    NLPModels.obj!(E.nlp, _full_point(E, x), E.obj)
    copyto!(E.obj_host, E.obj)
    for b in M
        f[b] = sense * (E.obj_host[b] * column(cb, b).obj_scale[])
    end
    return f
end
@noinline function foreach_column(::typeof(eval_grad_f_callback!), M, cb::TogetherCallback, x, g)
    E = cb.evaluation
    if E.g_full === nothing
        NLPModels.grad!(E.nlp, _matrix(x), _matrix(E.grad_buffer))
        @masked M g .= E.grad_buffer .* E.obj_scale
    else
        NLPModels.grad!(E.nlp, _full_point(E, x), _matrix(E.g_full))
        @masked M g .= E.free.g .* E.obj_scale
    end
    return
end
@noinline function foreach_column(::typeof(eval_cons_callback!), M, cb::TogetherCallback, x, c)
    E = cb.evaluation
    NLPModels.cons!(E.nlp, _full_point(E, x), _matrix(E.con_buffer))
    @masked M c .= E.con_buffer .* E.con_scale
    return
end
@noinline function foreach_column(::typeof(eval_jac_callback!), M, cb::TogetherCallback, x, jac)
    E = cb.evaluation
    NLPModels.jac_coord!(E.nlp, _full_point(E, x), _matrix(E.jac_buffer))
    if E.free === nothing
        @masked M jac .= E.jac_buffer .* E.jac_scale
    else
        @masked M jac .= E.free.jac .* E.jac_scale
    end
    return
end
@noinline function foreach_column(::typeof(_eval_lag_hess!), M, cb::TogetherCallback, x, l, hess, scale)
    E = cb.evaluation
    E.con_buffer .= l .* E.con_scale
    for b in 1:nbatch(cb)
        E.weights_host[b] = scale * column(cb, b).obj_scale[]
    end
    copyto!(E.weights, E.weights_host)
    NLPModels.hess_coord!(E.nlp, _full_point(E, x), _matrix(E.con_buffer), E.weights, _matrix(E.hess_buffer))
    if E.free === nothing
        @masked M hess .= E.hess_buffer
    else
        @masked M hess .= E.free.hess
    end
    return
end

# The starting point, the bounds and the scaling of the objective of a batch model
get_x0(cb::TogetherCallback{T, VT, <:MakeParameter}) where {T, VT} = _rows(get_x0(cb.nlp), cb.free.variables)
get_lvar(cb::TogetherCallback{T, VT, <:MakeParameter}) where {T, VT} = _rows(get_lvar(cb.nlp), cb.free.variables)
get_uvar(cb::TogetherCallback{T, VT, <:MakeParameter}) where {T, VT} = _rows(get_uvar(cb.nlp), cb.free.variables)
function set_obj_scale!(cb::TogetherCallback{T}, max_gradient, M) where {T}
    norms = colmap!(BatchVector{T}(nbatch(cb)), norm, M, cb.grad_buffer, Inf)
    for b in M
        column(cb, b).obj_scale[] = min(one(T), max_gradient / norms[b])
    end
    copyto!(cb.obj_scale.data, [column(cb, b).obj_scale[] for b in 1:nbatch(cb)])
    return
end

# and its results, matrices with a column per instance
_multiplier_scale(cb::TogetherCallback) = cb.obj_sign ./ cb.obj_scale
unpack_x!(x_full, cb::TogetherCallback{T, VT, <:MakeParameter}, x) where {T, VT} = copyto!(x_full, _full_point(cb.evaluation, x))
unpack_z!(z_full, cb::TogetherCallback{T, VT, <:MakeParameter}, z) where {T, VT} =
    _rows(z_full, cb.free.variables) .= z .* _multiplier_scale(cb)
# (without products, ∇cᵀ y is that of the fixed variables only)
function _lagrangian_gradient!(cb::TogetherCallback{T}, x, y) where {T}
    nlp, g_full = cb.nlp, _matrix(cb.g_full)
    NLPModels.grad!(nlp, _matrix(x), g_full) # ∇f
    jtv = similar(g_full) # ∇cᵀ y
    if nlp.meta.jtprod_available
        NLPModels.jtprod!(nlp, _matrix(x), _matrix(y), jtv)
    else
        # from the nonzeros of the Jacobians in the columns of the fixed variables, added on the host
        rows, cols = NLPModels.jac_structure(column(cb, 1).nlp)
        fixed = cb.fixed_handler.fixed
        ind = findall(in(Set(host_array(fixed))), cols)
        jac = NLPModels.jac_coord!(nlp, _matrix(x), _matrix(cb.jac_buffer))
        products = Array(_rows(jac, _to_index_vector(fixed, ind)) .* _rows(_matrix(y), _to_index_vector(fixed, rows[ind])))
        out = zeros(T, size(jtv))
        for b in axes(out, 2), k in eachindex(ind)
            out[cols[ind[k]], b] += products[k, b]
        end
        copyto!(jtv, out)
    end
    g_full .+= jtv
    return cb.g_full
end
