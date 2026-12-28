include("types.jl")
include("options.jl")

mutable struct MadNLPSolver{
        T,
        VT <: AbstractVector{T},
        VI <: AbstractVector{Int},
        KKTSystem <: AbstractKKTSystem{T},
        Model, # an AbstractNLPModel{T, VT}, or the batch of the models of the instances
        CB <: AbstractCallback{T, VT},
        Iterator <: AbstractIterator{T},
        IC <: AbstractInertiaCorrector,
        KKTVec <: AbstractKKTVector{T},
        PV <: PrimalVector{T},
        SV <: AbstractMatrix{T},
        BM <: AbstractMatrix{T},
        W <: NamedTuple,
        MK <: NamedTuple,
        ICB,
        BU <: AbstractBarrierUpdate{T},
        CNT <: MadNLPCounters,
        ICNT <: MadNLPCounters,
    } <: AbstractMadNLPSolver{T}

    nlp::Model
    cb::CB
    kkt::KKTSystem

    opt::MadNLPOptions{T}
    barrier::BU   # opt.barrier with its concrete type, so that the barrier update is dispatched statically
    cnt::CNT # the timers of the solver, and the counters of a solver of one instance
    icnt::BatchVector{ICNT} # the counters of each instance; for one instance, `cnt`
    logger::MadNLPLogger

    n::Int # number of variables (after reformulation)
    m::Int # number of cons
    nlb::Int
    nub::Int

    # The solver holds a batch of instances; that of one model, a batch of one. Its vectors have a
    # column per instance (`BatchMatrix`), and its numbers are `BatchVector`s: `column(x, b)` and
    # `mu[b]` are those of instance `b`.
    x::PV # primal (after reformulation)
    y::BM # dual
    zl::PV # dual (after reformulation)
    zu::PV # dual (after reformulation)
    xl::PV # primal lower bound (after reformulation)
    xu::PV # primal upper bound (after reformulation)

    obj_val::BatchVector{T}
    f::PV
    c::BM

    jacl::BM

    d::KKTVec
    p::KKTVec

    _w1::KKTVec
    _w2::KKTVec
    _w3::KKTVec
    _w4::KKTVec

    x_trial::PV
    c_trial::BM
    obj_val_trial::BatchVector{T}

    c_slk::SV
    rhs::BM

    ind_ineq::VI
    ind_fixed::VI
    ind_llb::VI
    ind_uub::VI

    x_lr::SV
    x_ur::SV
    xl_r::SV
    xu_r::SV
    zl_r::SV
    zu_r::SV
    dx_lr::SV
    dx_ur::SV
    x_trial_lr::SV
    x_trial_ur::SV

    iterator::Iterator

    inf_pr::BatchVector{T}
    inf_du::BatchVector{T}
    inf_compl::BatchVector{T}
    inf_compl_mu::BatchVector{T}

    theta_min::BatchVector{T}
    theta_max::BatchVector{T}
    mu::BatchVector{T}
    tau::BatchVector{T}

    alpha::BatchVector{T}
    alpha_z::BatchVector{T}
    ftype::BatchVector{String}

    del_w::BatchVector{T}
    del_w_last::BatchVector{T}
    del_c::BatchVector{T}

    filter::BatchVector{Vector{Tuple{T, T}}}

    inertia_corrector::IC
    RR::Union{Nothing, RobustRestorer{T, BM}}
    watchdog::Union{Nothing, WatchdogState{T, BM}}
    barrier_state::BatchVector{AdaptiveBarrierState}
    intermediate_callback::ICB
    status::BatchVector{Status}
    output::BatchVector{Dict}

    # The state of the phases between the sweeps of the solve loop (solver.jl)
    ended::BatchVector{Bool} # the iteration of this sweep is over: the later steps of the sweep skip it
    rescue::BatchVector{Status} # the status of the failed phase during its feasibility rescue, REGULAR otherwise
    resto_phase::BatchVector{Status} # RESTORE or ROBUST once the start of that phase has run, REGULAR otherwise
    resto_error::BatchVector{T} # the error of the soft restoration phase at its iterate (get_F)

    # The instance in each column, 0 for a column that is free for the next one of a queue, and the number
    # of instances that have started. (Without a queue, instance `b` is in column `b`.)
    instance_index::BatchVector{Int}
    n_started::Int

    _work::W # the work values of each instance (`WORK_VALUES`)
    _masks::MK # the instances of the steps of a sweep (`MASKS`)
end

# Fields of `MadNLPSolver` beyond `MadCore.SOLVER_FIELDS`, with their getters and setters.
const NLP_SOLVER_FIELDS = (
    :_w3, :_w4, :x_trial, :c_trial, :obj_val_trial, :c_slk, :x_trial_lr, :x_trial_ur,
    :iterator, :inf_compl_mu, :tau, :alpha, :alpha_z, :del_w_last, :inertia_corrector,
    :barrier, :barrier_state,
    :intermediate_callback, :output,
)

# Fields that only the solver reads, without getters and setters
const INTERNAL_FIELDS = (:icnt, :ended, :rescue, :resto_phase, :resto_error, :instance_index, :n_started, :_work, :_masks)

# The fields with a value per instance. Their getters and setters read and write the value of a
# solver of one instance; the solver itself reads the `BatchVector`s, `solver.mu[b]`.
const INSTANCE_FIELDS = (
    :obj_val, :inf_pr, :inf_du, :inf_compl, :mu, :del_w, :del_c, :status, :obj_val_trial,
    :inf_compl_mu, :tau, :alpha, :alpha_z, :del_w_last, :barrier_state, :output,
    :theta_min, :theta_max, :ftype, :filter,
)

# The work values of each instance (`MadNLPSolver._work`): the numbers and the flags that several
# functions of a step use, and `v1` to `v5` and `flag` for the locals of one function, which names
# what they hold. The next function of the solver may overwrite those. The values of the inertia
# correction, with `num_pos`, `num_zero`, `num_neg` and `max_iter_factor`, are more than scratch for an
# instance that waits in it for the next sweep (`held`). Until then nothing may change these values,
# its vectors `p` and `d`, its residual in `_w4`, its KKT system with the factorization, nor its
# refinement in the iterator (`is_unfinished`).
const WORK_VALUES = (
    :sc, :sd, :inf_pr_orig, # the termination tests
    :mu_prev, :mu_avg, :res_primal, :res_dual, :sigma, :phi, :phi_1, # the barrier update
    :del_w_prev, :del_c_prev, # the inertia correction
    :theta, :varphi, :varphi_d, :theta_trial, :varphi_trial, :alpha_max, :alpha_min, # the line search
    :norm_c, :step, # the feasibility rescue: ‖c‖ and the step lengths of its descent
    :v1, :v2, :v3, :v4, :v5,
)
const WORK_FLAGS = (
    :progress, # the barrier update
    :inertia_ok, :solved, :started_dw, :shifting, # the inertia correction
    :held, # whether it goes on in the next sweep
    :switching, :armijo, :small_search_norm, :unsuccessful, :soc_accepted, # the line search
    :flag,
)
work_values(::Type{T}, B) where {T} = (;
    NamedTuple{WORK_VALUES}(ntuple(_ -> BatchVector{T}(B), Val(length(WORK_VALUES))))...,
    NamedTuple{WORK_FLAGS}(ntuple(_ -> BatchVector{Bool}(B), Val(length(WORK_FLAGS))))...,
    # the inertia of the last factorization, and the limit of its refinement
    NamedTuple{(:num_pos, :num_zero, :num_neg, :max_iter_factor)}(ntuple(_ -> BatchVector{Int}(B), Val(4)))...,
    status = BatchVector{Status}(B), # the status of the line search, or with which a phase ends
    golden = BatchVector([GoldenSearch{T}() for _ in 1:B]), # the golden-section search of the barrier update
)

# The masks of the steps of a sweep (`MadNLPSolver._masks`): the instances that a step, or a
# round of the loop of a step, runs on, and `sub` for those of one operation. An instance that leaves
# the iteration of the sweep, or fails, leaves all of them (`leave!`, `fail!`).
const MASKS = (
    :init, # initialization
    :regular, :starting, # the stages of the regular iteration, and those that begin one
    :barrier, :monotone, :golden, # the barrier update
    :ic, :ic_round, # the inertia correction
    :line_search, :soc, :soc_round, :watchdog, # the line search, its second-order correction; the watchdog
    :restoration, :start, :back, # a restoration phase, the instances that start it, that return
    :rescue, :descent, :descent_round, :descent_sub, # the feasibility rescue and its descent
    :sub,
)
batch_masks(B) = NamedTuple{MASKS}(ntuple(_ -> Mask(B), Val(length(MASKS))))

"""
    instance(solver::MadNLPSolver, b = 1)

Instance `b` of the solver, or if they start from a queue, the instance in its column `b`. Its fields
(`instance(solver, b).mu`) and getters (`get_x(instance(solver, b))`) give the numbers and the vectors
of the instance; an assignment sets a number (`instance(solver, b).mu = 0.1`). The intermediate callback
is called with an instance. Its type is a subtype of `AbstractMadNLPSolver`, but not `MadNLPSolver`.

The vectors share the memory of the solver: the next iteration changes them, and in a batch of
several instances they are valid only as long as the solver exists. `copy` a vector to keep it.
"""
instance(solver::MadNLPSolver, b::Integer = 1) = InstanceView(solver, Int(b))

struct InstanceView{T, S <: MadNLPSolver{T}} <: AbstractMadNLPSolver{T}
    solver::S
    b::Int
end

@inline Base.getproperty(v::InstanceView, name::Symbol) =
    _instance_field(getfield(v, :solver), name, getfield(v, :b))
@inline _instance_field(solver::MadNLPSolver, name::Symbol, b) =
    name === :cnt ? solver.icnt[b] : name === :nlp ? _instance_nlp(solver.cb, solver.nlp, b) : column(getfield(solver, name), b)
# The model of instance `b`: in a batch, that of its callback, since `column(nlp, b)` may build it
_instance_nlp(cb::BatchCallback, nlp, b) = column(cb, b).nlp
_instance_nlp(cb, nlp, b) = column(nlp, b)
Base.propertynames(v::InstanceView) = fieldnames(typeof(getfield(v, :solver)))
@inline function Base.setproperty!(v::InstanceView, name::Symbol, x)
    values = getfield(getfield(v, :solver), name)
    values isa BatchVector || throw(ArgumentError("`$name` is not a number of the instance: change its entries, or the field of the solver"))
    return values[getfield(v, :b)] = x
end

"""
    instance_index(s)

The number of the instance `s` among those of its batch, for example in the intermediate callback. It is `b` for
`s = instance(solver, b)`, unless another instance of a queue has taken this column.
"""
instance_index(v::InstanceView) = v.instance_index

get_cnt(solver::MadNLPSolver, b) = solver.icnt[b]

include("kernels.jl")
for fields in (NLP_SOLVER_FIELDS, FILTER_FIELDS)
    define_solver_accessors(@__MODULE__, MadNLPSolver, filter(∉(INSTANCE_FIELDS), fields))
end
define_solver_accessors(@__MODULE__, MadNLPSolver, INSTANCE_FIELDS; per_instance = true)
for field in (MadCore.SOLVER_FIELDS..., NLP_SOLVER_FIELDS..., FILTER_FIELDS...)
    @eval @inline $(Symbol("get_", field))(v::InstanceView) = getproperty(v, $(QuoteNode(field)))
end
for field in INSTANCE_FIELDS
    @eval @inline $(Symbol("set_", field, "!"))(v::InstanceView, x) = setproperty!(v, $(QuoteNode(field)), x)
end
include("restoration.jl")
include("feasibility.jl")
include("inertiacorrector.jl")
include("barrier.jl")


"""
    MadNLPSolver(nlp::AbstractNLPModel{T, VT}; options...) where {T, VT}

Instantiate a new `MadNLPSolver` associated to the nonlinear program
`nlp::AbstractNLPModel`. The options are passed as optional arguments.

The constructor allocates all the memory required in the interior-point
algorithm, so the main algorithm remains allocation free.

The solver holds the state of a batch of instances, here of one: the fields with a number, a status
or a filter of each instance (`status`, `obj_val`, `mu`, ...) are vectors with an entry per instance,
and the fields with a vector (`x.values`, `y`, `c`, ...) are matrices with a column per instance.
[`instance`](@ref)`(solver)` has the numbers and the vectors of the one instance, as fields and through
the getters. Of the getters of the solver itself, those of a number (`get_status(solver)`) give that of
the one instance, and those of a vector (`get_y(solver)`) the matrix.

The functions of MadNLPCore run on this solver only: another interior-point solver takes the functions of
MadCore, with the getters, and brings its own iterations.

"""
function MadNLPSolver(nlp::AbstractNLPModel; kwargs...)
    return build_solver(nlp, load_options(nlp; kwargs...))
end

"""
    MadNLPSolver(models::AbstractVector{<:AbstractNLPModel}; max_running = nothing, options...)

Instantiate a `MadNLPSolver` of a batch of models of one structure (see [`madnlp`](@ref)), or of a
model of the batch API of NLPModels (`NLPModels.AbstractBatchNLPModel`). [`solve!`](@ref) returns a
vector of [`MadNLPExecutionStats`](@ref), the result of each model, and [`instance`](@ref)`(solver, b)`
is the solver of model `b`.

The instances run their iterations together: each sweep of the solve takes every instance one
iteration further, in its own phase, until it ends. (An instance whose step needs more solves than
those of the others takes several sweeps for an iteration.) An exception of the model or of the
linear solver of an instance ends that instance only, whatever `rethrow_error`. An exception of a
model of the batch API ends all the instances that it evaluates: such a model returns values that are
not finite where an instance cannot be evaluated. The batch needs a sparse KKT system with the exact
Hessian.

With `max_running`, or for a batch model with more instances than columns, the instances start from a queue in
`solve!`. Each column of the solver holds one of them at a time: `instance(solver, b)` is the instance in column
`b`, and [`instance_index`](@ref) gives its number. A second `solve!` starts with the first instance again.
"""
MadNLPSolver(models::AbstractVector{<:AbstractNLPModel}; max_running::Union{Nothing, Integer} = nothing, kwargs...) =
    MadNLPSolver(batch_model(models, max_running, false); kwargs...)
# (with the options of a solve of instance 1)
function MadNLPSolver(nlp::NLPModels.AbstractBatchNLPModel; kwargs...)
    B, N = nbatch(nlp), ninstances(nlp)
    B <= N || throw(ArgumentError("the batch model has $B columns for $N instances"))
    nlp1 = column(nlp, 1)
    options = load_options(nlp1; kwargs...)
    B == 1 && nlp isa BatchedModels && !has_queue(nlp) || check_batch_options(options)
    return build_solver(nlp, options)
end

# The batch of the models `models`, of which at most `max_running` run at a time. `barrier` hides their types.
function batch_model(@nospecialize(models::AbstractVector), max_running, barrier)
    max_running === nothing && return BatchedModels(barrier ? map(ModelBarrier, models) : models)
    max_running >= 1 || throw(ArgumentError("max_running = $max_running: at least one instance runs at a time"))
    isempty(models) && throw(ArgumentError("a batch needs at least one model"))
    # Instance 1 gives the structure and stands in all columns, until the instances of the queue take them. (Models
    # of several types fit into one column behind the barrier.)
    model = barrier || !isconcretetype(eltype(models)) ? ModelBarrier(first(models)) : first(models)
    return BatchedModels(fill(model, min(max_running, length(models))), models)
end

# A batch of several instances and a model of the batch API need a sparse KKT system with the exact
# Hessian.
function check_batch_options(options)
    opt = options.interior_point
    message = if !(opt.kkt_system <: MadCore.SparseBatchKKTSystem)
        "kkt_system = $(opt.kkt_system); it needs SparseKKTSystem, SparseCondensedKKTSystem, SparseUnreducedKKTSystem or ScaledSparseKKTSystem"
    elseif !(opt.hessian_approximation <: ExactHessian)
        "hessian_approximation = $(opt.hessian_approximation); it needs ExactHessian"
    end
    message === nothing && return
    finalize(options.logger)
    throw(ArgumentError("[options] a batch does not support $message"))
end

# The solver for loaded options. Separate from the keyword constructor so that it is
# compiled once per model and option types, not again for every set of keyword names and
# value types a caller passes. `nlp` is one model, or the batch of models of the instances.
function build_solver(nlp, options::NamedTuple)
    o = options.interior_point
    # The options store the types as run-time values, so what follows is inferred for partly known
    # types only. Through invokelatest, Julia does not infer it here, and does not look up the
    # constructors for such types again at each load of the compiled code.
    return Base.invokelatest(
        build_solver, nlp, options, o.callback, o.kkt_system, o.linear_solver, o.iterator, o.inertia_correction_method,
        o.hessian_approximation, o.fixed_variable_treatment, o.equality_treatment;
        kkt_options = (; o.kkt_options..., factorization_options(o)...),
        barrier = o.barrier,
    )
end

"""
    build_solver(nlp, options, callback, kkt_system, linear_solver, iterator, inertia_correction_method,
                 hessian_approximation, fixed_variable_treatment, equality_treatment;
                 kkt_options = (;), barrier = options.interior_point.barrier)

Build a [`MadNLPSolver`](@ref) from loaded `options`, with the component types passed as
arguments. When these types are known at compile time, the type of the solver and of `solve!`
are fully inferred, as `juliac --trim` requires. [`MadNLPSolver(nlp; options...)`](@ref) cannot
offer this, because the options store the types as run-time values. `nlp` is one model, or a
model of the batch API (for a vector of models, its `MadNLP.BatchedModels`), with the options of one
of its instances.

`kkt_options` are passed to the KKT system's constructor, replacing
`options.interior_point.kkt_options` and the factorization options (`kkt_scaler`,
`primal_shift`, `dual_shift`, `kkt_ordering`). `barrier` replaces the barrier update in the
options; passing it explicitly gives the solver its concrete type.
"""
function build_solver(
        nlp::Union{AbstractNLPModel{T}, NLPModels.AbstractBatchNLPModel{T}}, options::NamedTuple,
        ::Type{CB}, ::Type{KKT}, ::Type{LS}, ::Type{IT}, ::Type{ICM}, ::Type{HA}, ::Type{FVT}, ::Type{EQT};
        kkt_options::NamedTuple = (;),
        barrier::AbstractBarrierUpdate = options.interior_point.barrier,
    ) where {T, CB, KKT, LS, IT, ICM, HA, FVT, EQT}

    ipm_opt = options.interior_point
    logger = options.logger
    is_supported(LS, T) ||
        error("[options] The linear solver $(LS) does not support $T.\n"*
              "Please choose one that does, e.g. linear_solver = LDLSolver, which supports any AbstractFloat.")

    start_time = _now()
    cb = create_callback(CB, nlp, FVT, EQT)
    # The callback type depends on the model's data (whether it has fixed variables), so it is not
    # known at compile time. Building the rest in a separate function (a function barrier) lets
    # the compiler infer it for each possible callback type. The types of a vector of models also
    # depend on whether it has one instance or several: too many to infer, so the function is
    # compiled for those at run time.
    nlp isa AbstractNLPModel && return _build_solver(nlp, cb, Val(true), start_time, options, KKT, LS, IT, ICM, HA; kkt_options, barrier)
    return Base.invokelatest(
        _build_solver, nlp, cb, Val(nbatch(cb) == 1), start_time, options, KKT, LS, IT, ICM, HA; kkt_options, barrier,
    )
end

# `One`: whether the solver has one instance
function _build_solver(
        nlp, cb::AbstractCallback{T, VT}, ::Val{One}, start_time, options::NamedTuple,
        ::Type{KKT}, ::Type{LS}, ::Type{IT}, ::Type{ICM}, ::Type{HA};
        kkt_options::NamedTuple, barrier::AbstractBarrierUpdate,
    ) where {T, VT, One, KKT, LS, IT, ICM, HA}
    ipm_opt = options.interior_point
    logger = options.logger
    cnt = MadNLPCounters(; start_time, timer = create_timer(VT))

    # generic options
    ipm_opt.disable_garbage_collector &&
        (GC.enable(false); @warn(logger,"Julia garbage collector is temporarily disabled"))
    set_blas_num_threads(ipm_opt.blas_num_threads; permanent=true)
    @trace(logger,"Initializing variables.")

    # (the sizes and the index sets of a batch are those of instance 1)
    B = One ? 1 : nbatch(cb)
    batch_of_instances(x) = One ? batch(x) : BatchMatrix(repeat(x, 1, B))
    ind_lb = cb.ind_lb
    ind_ub = cb.ind_ub

    ns = length(cb.ind_ineq)
    nx = n_variables(cb)
    n = nx+ns
    n == 0 && has_queue(nlp) && throw(ArgumentError("a queue of instances needs a problem with a free variable"))
    m = n_constraints(cb)
    nlb = length(ind_lb)
    nub = length(ind_ub)

    @trace(logger,"Initializing KKT system.")
    batch_options = One ? (;) : (; batch_size = B)
    kkt = create_kkt_system(
        KKT, column(cb, 1), LS, HA, options.linear_solver, ipm_opt.quasi_newton_options; kkt_options..., batch_options...,
    )

    single = One && !has_queue(nlp)
    icnt = BatchVector(single ? [cnt] : [MadNLPCounters(start_time = cnt.start_time) for _ in 1:B])
    if hasproperty(kkt, :linear_solver)
        for b in 1:B
            attach_counters!(column(kkt.linear_solver, b), icnt[b])
        end
    end

    @trace(logger,"Initializing iterative solver.")
    # (the iterator of a batch of one, which may be that of another package, has no use for `icnt`; with a
    # queue it needs the constructor and the method for a batch, also if one instance runs at a time)
    counters = single ? (; cnt) : (; cnt, icnt)
    iterator = IT(kkt; counters..., logger = logger, opt = options.iterative_refinement)

    # (not inlined: compiled once for the vectors of a kind)
    zeros_of_instances(len) = batch_of_instances(fill!(VT(undef, len), zero(T)))
    @noinline primal_vector() = PrimalVector(zeros_of_instances(n), nx, ns, ind_lb, ind_ub)
    @noinline kkt_vector() = UnreducedKKTVector(zeros_of_instances(n + m + nlb + nub), n, m, nlb, nub, ind_lb, ind_ub)
    x = primal_vector()
    xl = primal_vector()
    xu = primal_vector()
    zl = primal_vector()
    zu = primal_vector()
    f = primal_vector()
    x_trial = primal_vector()

    d = kkt_vector()
    p = kkt_vector()
    _w1 = kkt_vector()
    _w2 = kkt_vector()
    _w3 = kkt_vector()
    _w4 = kkt_vector()

    jacl = batch_of_instances(VT(undef, n))
    c_trial = batch_of_instances(VT(undef, m))
    y = batch_of_instances(VT(undef, m))
    # (zero: the results of an instance whose first evaluation throws report them)
    c = zeros_of_instances(m)
    rhs = zeros_of_instances(m)

    c_slk = @inbounds(view(c, cb.ind_ineq, :))
    x_lr = @inbounds(view(full(x), cb.ind_lb, :))
    x_ur = @inbounds(view(full(x), cb.ind_ub, :))
    xl_r = @inbounds(view(full(xl), cb.ind_lb, :))
    xu_r = @inbounds(view(full(xu), cb.ind_ub, :))
    zl_r = @inbounds(view(full(zl), cb.ind_lb, :))
    zu_r = @inbounds(view(full(zu), cb.ind_ub, :))
    x_trial_lr = @inbounds(view(full(x_trial), cb.ind_lb, :))
    x_trial_ur = @inbounds(view(full(x_trial), cb.ind_ub, :))
    dx_lr = @inbounds(view(d.xp, cb.ind_lb, :)) # TODO
    dx_ur = @inbounds(view(d.xp, cb.ind_ub, :)) # TODO

    inertia_correction_method = if ICM == InertiaAuto
        is_inertia(kkt.linear_solver)::Bool ? InertiaBased : InertiaFree
    else
        ICM
    end

    inertia_corrector = build_inertia_corrector(inertia_correction_method, d, y)

    cnt.init_time = _now() - cnt.start_time

    # the values of the instances
    each(v) = BatchVector(fill(v, B))
    return MadNLPSolver(
        nlp, cb, kkt,
        ipm_opt, barrier, cnt, icnt, options.logger,
        n, m, nlb, nub,
        x, y, zl, zu, xl, xu,
        each(zero(T)), f, c,
        jacl,
        d, p,
        _w1, _w2, _w3, _w4,
        x_trial, c_trial, each(zero(T)), c_slk, rhs,
        cb.ind_ineq, cb.ind_fixed, cb.ind_llb, cb.ind_uub,
        x_lr, x_ur, xl_r, xu_r, zl_r, zu_r, dx_lr, dx_ur, x_trial_lr, x_trial_ur,
        iterator,
        each(zero(T)), each(zero(T)), each(zero(T)), each(zero(T)), each(zero(T)),
        each(zero(T)), each(zero(T)), each(zero(T)), each(zero(T)), each(zero(T)),
        each(" "),
        each(zero(T)), each(zero(T)), each(zero(T)),
        BatchVector([Tuple{T, T}[] for _ in 1:B]),
        inertia_corrector, nothing, nothing, BatchVector([AdaptiveBarrierState() for _ in 1:B]),
        options.intermediate_callback,
        each(INITIAL), BatchVector{Dict}([Dict() for _ in 1:B]),
        each(false), each(REGULAR), each(REGULAR), each(zero(T)),
        BatchVector(collect(1:B)), B,
        work_values(T, B), batch_masks(B),
    )

end

include("line_search.jl")
include("solver.jl")
