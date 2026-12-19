include("types.jl")
include("options.jl")

mutable struct MadNLPSolver{
    T,
    VT <: AbstractVector{T},
    VI <: AbstractVector{Int},
    KKTSystem <: AbstractKKTSystem{T},
    Model <: AbstractNLPModel{T,VT},
    CB <: AbstractCallback{T},
    Iterator <: AbstractIterator{T},
    IC <: AbstractInertiaCorrector,
        KKTVec <: AbstractKKTVector{T},
        PV <: PrimalVector{T},
        SV <: AbstractMatrix{T},
        BM <: AbstractMatrix{T},
        W <: NamedTuple,
        MK <: NamedTuple,
    ICB
    } <: AbstractMadNLPSolver{T}

    nlp::Model
    cb::CB
    kkt::KKTSystem

    opt::MadNLPOptions{T}
    cnt::MadNLPCounters # the counters and timers of the batch
    icnt::BatchVector{MadNLPCounters} # the counters of each instance; for a batch of one, `cnt`
    logger::MadNLPLogger

    n::Int # number of variables (after reformulation)
    m::Int # number of cons
    nlb::Int
    nub::Int

    # The vectors are batches (`BatchMatrix`, KKT vectors with `BatchMatrix` blocks) with a
    # column per instance, and the numbers, flags and small objects of the instances are
    # `BatchVector`s: `column(x, b)` and `mu[b]` are those of instance `b`.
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
    RR::RobustRestorer{T, BM} # its arrays are sized at their first use
    watchdog::WatchdogState{T, BM} # its vectors are sized at their first use
    barrier_state::BatchVector{AdaptiveBarrierState}
    intermediate_callback::ICB
    status::BatchVector{Status}
    output::BatchVector{Dict}

    # The state that the phases keep between the sweeps of the solve loop (solver.jl)
    ended::BatchVector{Bool} # the iteration of this sweep is over: the later steps of the sweep skip it
    rescue::BatchVector{Bool} # the regular phase failed in this sweep; the feasibility rescue follows
    resto_phase::BatchVector{Status} # RESTORE or ROBUST once the start of that phase has run, REGULAR otherwise
    resto_error::BatchVector{T} # the error of the soft restoration phase at its iterate (get_F)

    _work::W # scratch values of each instance (`WORK_VALUES`)
    _masks::MK # the instances of the steps of a sweep (`MASKS`)
end

# Fields of `MadNLPSolver` beyond `MadCore.SOLVER_FIELDS`, with their getters and setters.
const NLP_SOLVER_FIELDS = (
    :_w3, :_w4, :x_trial, :c_trial, :obj_val_trial, :c_slk, :x_trial_lr, :x_trial_ur,
    :iterator, :inf_compl_mu, :tau, :alpha, :alpha_z, :del_w_last, :inertia_corrector,
    :barrier_state,
    :intermediate_callback, :output, :icnt, :_work, :_masks,
)

# Fields of the phases of the solve loop.
const PHASE_FIELDS = (:ended, :rescue, :resto_phase, :resto_error)

# The fields with a value per instance (`BatchVector`s). Their getters and setters, like those of
# a solver of one instance, read and write the value of a batch of one; the solver reads the
# batch vectors (`solver.mu[b]`), and `instance(solver, b)` gives the values of instance `b`.
const INSTANCE_FIELDS = (
    :obj_val, :inf_pr, :inf_du, :inf_compl, :mu, :del_w, :del_c, :status, :obj_val_trial,
    :inf_compl_mu, :tau, :alpha, :alpha_z, :del_w_last, :barrier_state, :output, :icnt,
    :theta_min, :theta_max, :ftype, :filter, :ended, :rescue, :resto_phase, :resto_error,
)

# Scratch values of each instance (`MadNLPSolver._work`): the measures that a step of the iteration
# computes on the columns (`colmap!`) and then tests, instance by instance.
const WORK_VALUES = (
    :theta, :varphi, :varphi_d, :theta_trial, :varphi_trial, :alpha_max, :alpha_du, :alpha_soc,
    :theta_soc, :varphi_soc, :sc, :sd, :inf_pr_orig, :inf_compl_mu_R, :resto_error_trial,
    :mu_prev, :mu_avg, :min_compl, :res_primal, :res_dual, :varphi0, :varphi1, :varphi_d0,
    :varphi_d1, :norm, :norm_p, :norm_w, :norm_d, :alpha_min, :theta_soc_old, :del_w_prev,
    :del_c_prev, :dc, :old_mu,
)
# Flags of each instance, the locals of the loops of a step (`MadNLPSolver._work`)
const WORK_FLAGS = (
    :flag, :small_search_norm, :switching, :armijo, :unsuccessful, :soc_accepted, :solved,
    :inertia_ok, :started_dw, :corrected, :progress, :tiny,
)
work_values(::Type{T}, B) where {T} = (;
    NamedTuple{WORK_VALUES}(ntuple(_ -> BatchVector{T}(B), Val(length(WORK_VALUES))))...,
    NamedTuple{WORK_FLAGS}(ntuple(_ -> BatchVector{Bool}(B), Val(length(WORK_FLAGS))))...,
    # the inertia of the last factorization, and the trials of the inertia-free correction
    NamedTuple{(:num_pos, :num_zero, :num_neg, :n_trial)}(ntuple(_ -> BatchVector{Int}(B), Val(4)))...,
    status = BatchVector{Status}(B), # the status of the line search, or with which a phase ends
)

# The masks of the steps of a sweep (`MadNLPSolver._masks`): the instances that a step, or a
# round of the loop of a step, runs on. An instance that leaves the iteration of the sweep, or
# fails, leaves all of them (`leave!`, `fail!`).
const MASKS = (
    :init, # initialization
    :regular, :sub, # the stages of the regular iteration, and a subset of their instances
    :barrier, :monotone, :quality, # the barrier update
    :line_search, :soc, :soc_round, :watchdog, # the line search, its second-order correction; the watchdog
    :ic, :ic_round, :ic_solve, :ic_accurate, :accurate, # the inertia correction
    :restore, :robust, :start, :back, # the restoration phases, the instances that start one, that return
    :one, # one instance: the feasibility rescue
)
batch_masks(B) = NamedTuple{MASKS}(ntuple(_ -> Mask(B), Val(length(MASKS))))

"""
    instance(solver::MadNLPSolver, b = 1)

Instance `b` of the batch `solver`, as a solver of one instance: its fields
(`instance(solver, b).mu`) and its getters (`get_x(instance(solver, b))`) are the values and the
vectors of instance `b`, of the types of a solver of one instance (numbers, the columns of the
batches). The intermediate callback is called with the instance it is called for, and the
statistics and the summary of a solve are those of its instance.
"""
instance(solver::MadNLPSolver, b::Integer = 1) = InstanceView(solver, Int(b))

struct InstanceView{T, S <: MadNLPSolver{T}} <: AbstractMadNLPSolver{T}
    solver::S
    b::Int
end

@inline Base.getproperty(v::InstanceView, name::Symbol) =
    _instance_field(getfield(v, :solver), name, getfield(v, :b))
@inline _instance_field(solver::MadNLPSolver, name::Symbol, b) =
    name === :cnt ? solver.icnt[b] : column(getfield(solver, name), b)
Base.propertynames(v::InstanceView) = fieldnames(typeof(getfield(v, :solver)))

get_cnt(solver::MadNLPSolver, b) = solver.icnt[b]

include("kernels.jl")
for fields in (NLP_SOLVER_FIELDS, PHASE_FIELDS, FILTER_FIELDS)
    define_solver_accessors(@__MODULE__, MadNLPSolver, filter(∉(INSTANCE_FIELDS), fields))
end
define_solver_accessors(@__MODULE__, MadNLPSolver, INSTANCE_FIELDS; per_instance = true)
for field in (MadCore.SOLVER_FIELDS..., NLP_SOLVER_FIELDS..., PHASE_FIELDS..., FILTER_FIELDS...)
    @eval @inline $(Symbol("get_", field))(v::InstanceView) = getproperty(v, $(QuoteNode(field)))
end
for field in INSTANCE_FIELDS
    @eval @inline $(Symbol("set_", field, "!"))(v::InstanceView, x) =
        (getfield(getfield(v, :solver), $(QuoteNode(field)))[getfield(v, :b)] = x)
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

"""
function MadNLPSolver(nlp::AbstractNLPModel; kwargs...)
    return build_solver(nlp, load_options(nlp; kwargs...))
end

# The solver for loaded options. Separate from the keyword constructor so that it is
# compiled once per model and option types, not again for every set of keyword names and
# value types a caller passes.
function build_solver(nlp::AbstractNLPModel{T,VT}, options::NamedTuple) where {T, VT}

    ipm_opt = options.interior_point
    logger = options.logger
    @assert is_supported(ipm_opt.linear_solver, T)

    cnt = MadNLPCounters(start_time = _now(), timer = create_timer(VT))
    cb = create_callback(
        ipm_opt.callback,
        nlp;
        fixed_variable_treatment=ipm_opt.fixed_variable_treatment,
        equality_treatment=ipm_opt.equality_treatment,
    )

    # generic options
    ipm_opt.disable_garbage_collector &&
        (GC.enable(false); @warn(logger,"Julia garbage collector is temporarily disabled"))
    set_blas_num_threads(ipm_opt.blas_num_threads; permanent=true)
    @trace(logger,"Initializing variables.")

    ind_lb = cb.ind_lb
    ind_ub = cb.ind_ub

    ns = length(cb.ind_ineq)
    nx = n_variables(cb)
    n = nx+ns
    m = n_constraints(cb)
    nlb = length(ind_lb)
    nub = length(ind_ub)

    @trace(logger,"Initializing KKT system.")
    kkt = batch(
        create_kkt_system(
        ipm_opt.kkt_system,
        cb,
        ipm_opt.linear_solver;
        hessian_approximation=ipm_opt.hessian_approximation,
        opt_linear_solver=options.linear_solver,
        qn_options=ipm_opt.quasi_newton_options,
        # the top-level kkt_scaler, primal_shift, dual_shift and kkt_ordering take precedence over kkt_options
        (; ipm_opt.kkt_options..., factorization_options(ipm_opt)...)...,
        )
    )

    # the counters of each instance
    B = nbatch(kkt)
    icnt = BatchVector(B == 1 ? [cnt] : [MadNLPCounters(start_time = cnt.start_time) for _ in 1:B])
    hasproperty(kkt, :linear_solver) && attach_counters!(kkt.linear_solver, cnt)

    @trace(logger,"Initializing iterative solver.")
    iterator = ipm_opt.iterator(kkt; cnt, icnt, logger, opt = options.iterative_refinement)

    x = batch(PrimalVector(VT, nx, ns, ind_lb, ind_ub))
    xl = batch(PrimalVector(VT, nx, ns, ind_lb, ind_ub))
    xu = batch(PrimalVector(VT, nx, ns, ind_lb, ind_ub))
    zl = batch(PrimalVector(VT, nx, ns, ind_lb, ind_ub))
    zu = batch(PrimalVector(VT, nx, ns, ind_lb, ind_ub))
    f = batch(PrimalVector(VT, nx, ns, ind_lb, ind_ub))
    x_trial = batch(PrimalVector(VT, nx, ns, ind_lb, ind_ub))

    d = batch(UnreducedKKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub))
    p = batch(UnreducedKKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub))
    _w1 = batch(UnreducedKKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub))
    _w2 = batch(UnreducedKKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub))
    _w3 = batch(UnreducedKKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub))
    _w4 = batch(UnreducedKKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub))

    jacl = batch(VT(undef, n))
    c_trial = batch(VT(undef, m))
    y = batch(VT(undef, m))
    c = batch(VT(undef, m))
    rhs = batch(VT(undef, m))

    c_slk = view(c, cb.ind_ineq, :)
    x_lr = view(full(x), cb.ind_lb, :)
    x_ur = view(full(x), cb.ind_ub, :)
    xl_r = view(full(xl), cb.ind_lb, :)
    xu_r = view(full(xu), cb.ind_ub, :)
    zl_r = view(full(zl), cb.ind_lb, :)
    zu_r = view(full(zu), cb.ind_ub, :)
    x_trial_lr = view(full(x_trial), cb.ind_lb, :)
    x_trial_ur = view(full(x_trial), cb.ind_ub, :)
    dx_lr = view(d.xp, cb.ind_lb, :) # TODO
    dx_ur = view(d.xp, cb.ind_ub, :) # TODO

    inertia_correction_method = if ipm_opt.inertia_correction_method == InertiaAuto
        is_inertia(kkt.linear_solver)::Bool ? InertiaBased : InertiaFree
    else
        ipm_opt.inertia_correction_method
    end

    inertia_corrector = build_inertia_corrector(
        inertia_correction_method,
        VT,
        n, m, nlb, nub, ind_lb, ind_ub
    )

    cnt.init_time = _now() - cnt.start_time

    # the values of the instances
    each(v) = BatchVector(fill(v, B))
    return MadNLPSolver(
        nlp, cb, kkt,
        ipm_opt, cnt, icnt, options.logger,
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
        inertia_corrector, RobustRestorer(y), WatchdogState(y), BatchVector([AdaptiveBarrierState() for _ in 1:B]),
        options.intermediate_callback,
        each(INITIAL), BatchVector{Dict}([Dict() for _ in 1:B]),
        each(false), each(false), each(REGULAR), each(zero(T)),
        work_values(T, B), batch_masks(B),
    )

end

include("line_search.jl")
include("solver.jl")
