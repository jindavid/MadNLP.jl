"""
    madnlp(model::AbstractNLPModel; options...)

Build a [`MadNLPSolver`](@ref) and solve it using
the interior-point method. Return the solution
as a [`MadNLPExecutionStats`](@ref).

The model is wrapped in a `MadNLP.ModelBarrier`, so the solver code compiled for one
model is reused for any other model with the same element and vector types. Pass
`specialize_model = true` to compile the solver for the concrete model type instead
(needed for `juliac --trim`, which requires static dispatch).

"""
function madnlp(@nospecialize(model::AbstractNLPModel); specialize_model::Bool = false, kwargs...)
    # By default the model is wrapped in a ModelBarrier, so the solver's type does not
    # depend on the model type and its compiled code is shared across models. The
    # specialized path goes through invokelatest so that the default path never compiles
    # a solver for the concrete model type.
    specialize_model && return Base.invokelatest(_madnlp, model; kwargs...)
    # The barrier's element and vector types are not known here, so call through
    # invokelatest: this method then has no backedges to invalidate, and the call runs
    # the `_madnlp` compiled for the concrete barrier type.
    return Base.invokelatest(_madnlp, ModelBarrier(model); kwargs...)
end

"""
    madnlp(models::AbstractVector{<:AbstractNLPModel}; max_running = nothing, options...)

Solve the models `models` together, in one [`MadNLPSolver`](@ref) with the options `options`. Return
a vector of [`MadNLPExecutionStats`](@ref), the result of each model. On the CPU it is the result of
`madnlp(models[b]; options...)`, but for the times, which its counters do not keep.

The models must have one structure: the same numbers of variables and constraints, the same
sparsity patterns of the Jacobian and of the Hessian, the same sense of optimization, and bounds
of the same classes (the same variables and constraints have finite lower and upper bounds, and
the same ones are fixed or equalities). Their data (starting points, bounds, the values of their
functions) may differ. Each model is wrapped in a `MadNLP.ModelBarrier`, unless
`specialize_model = true`.

With `max_running`, the instances start from a queue. At most `max_running` of them run at a time, and the
solver has the memory for as many: when instances end, the next ones start in their place, beside those that
still run. With a queue,
- `models[k]` is read when instance `k` starts, so a vector may build its models. (`models[1]` gives the
  structure and is read once more before.) An instance other than the first one that cannot be read, or has
  another structure, ends alone with the status `INTERNAL_ERROR`;
- the vectors of the results are on the host, also those of models on a GPU;
- `max_iter` and `max_wall_time` are limits for each instance, from its start on.

After an exception that ends the solve, such as an interrupt, the results so far are those of
`solve!(solver, results)`, or of `madnlp` with `rethrow_error = false`. An instance that has not started
has the status `INITIAL`.
"""
function madnlp(@nospecialize(models::AbstractVector{<:AbstractNLPModel}); max_running::Union{Nothing, Integer} = nothing, specialize_model::Bool = false, kwargs...)
    return Base.invokelatest(_madnlp, batch_model(models, max_running, !specialize_model); kwargs...)
end

"""
    madnlp(nlp::NLPModels.AbstractBatchNLPModel; options...)

Solve the instances of the model `nlp` of the batch API of NLPModels as `madnlp(models)` does, with
evaluations of all instances in one call. The model is wrapped in a `MadNLP.BatchModelBarrier`,
unless `specialize_model = true`.

With fixed variables, the results can differ from those of the models, at times also the status: the
callback of one model takes a new point for the last one if their 2-norms are equal, and does not
evaluate it. That of a batch model evaluates each new point.

If the model has more instances ([`ninstances`](@ref)) than columns, they start from a queue, as those of a
vector of models with `max_running`: [`load_instances!`](@ref) puts them into the columns.
"""
function madnlp(@nospecialize(nlp::NLPModels.AbstractBatchNLPModel); specialize_model::Bool = false, kwargs...)
    return Base.invokelatest(_madnlp, specialize_model ? nlp : BatchModelBarrier(nlp); kwargs...)
end

function _madnlp(nlp::Union{AbstractNLPModel, NLPModels.AbstractBatchNLPModel}; kwargs...)
    solver = MadNLPSolver(nlp; kwargs...)
    # The solver type depends on runtime options, so it is not inferred here. A direct
    # call would make inference compile solve! for the abstract MadNLPSolver type, and
    # loading any package that adds methods reached from it would invalidate madnlp.
    # invokelatest is opaque to inference; solve! is compiled for the concrete type.
    return Base.invokelatest(solve!, solver)
end

# The start of the instances of the mask `M`, which an instance leaves whose first evaluation fails
function initialize!(solver::AbstractMadNLPSolver{T}, M = copy!(solver._masks.init, allcolumns(solver))) where {T}

    nlp = get_nlp(solver)
    opt = get_opt(solver)

    # Initializing variables
    @trace(get_logger(solver),"Initializing variables.")
    prepare_models!(
        solver,
        M,
        get_x(solver),
        get_xl(solver),
        get_xu(solver),
        get_y(solver),
        get_rhs(solver),
        get_ind_ineq(solver),
    ) do args...
        initialize!(args...; tol = opt.bound_relax_factor, bound_push = opt.bound_push, bound_fac = opt.bound_fac)
    end
    foreach_column(fill!, M, get_jacl(solver), zero(T))
    foreach_column(fill!, M, get_zl_r(solver), T(opt.bound_mult_init_val))
    foreach_column(fill!, M, get_zu_r(solver), T(opt.bound_mult_init_val))

    # Initializing scaling factors
    if opt.nlp_scaling
        prepare_models!(
            set_scaling!,
            solver,
            M,
            get_x(solver),
            get_xl(solver),
            get_xu(solver),
            get_y(solver),
            get_rhs(solver),
            get_ind_ineq(solver),
            opt.nlp_scaling_max_gradient,
        )
    end

    # Initializing KKT system
    initialize!(get_kkt(solver), M)

    # Initializing jacobian and gradient
    eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), M)
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), M)


    @trace(get_logger(solver),"Initializing constraint duals.")
    if !get_opt(solver).dual_initialized
        initialize_dual(solver, opt.dual_initialization_method, M)
    end

    # Initializing
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver), M)
    eval_cons_wrapper!(solver, get_c(solver), get_x(solver), M)
    eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver), M)

    theta = colmap!(solver._work.theta, get_theta, M, get_c(solver))
    for b in M
        solver.theta_max[b] = T(1.0e4) * max(one(T), theta[b])
        solver.theta_min[b] = T(1.0e-4) * max(one(T), theta[b])
        solver.mu[b] = get_barrier(solver).mu_init
        solver.tau[b] = max(get_opt(solver).tau_min, one(T) - get_barrier(solver).mu_init)
        push!(solver.filter[b], (solver.theta_max[b], -T(Inf)))
        solver.status[b] = REGULAR
        solver._work.held[b] = false
    end
    return
end

# The columns of the mask `M` as the constructor leaves them, for an instance that takes the place of another
# one: the vectors that it fills, the values of the instances, and what the KKT systems, their linear solvers
# and the refinement keep. (`initialize!` sets the other vectors before they are read.)
function reset!(solver::AbstractMadNLPSolver{T}, M) where {T}
    for x in (full(get_x(solver)), full(get_f(solver)), full(get_zl(solver)), full(get_zu(solver)), get_c(solver), get_rhs(solver))
        foreach_column(fill!, M, x, zero(T))
    end
    foreach(x -> reset_values!(x, M), (solver, get_inertia_corrector(solver), get_RR(solver), get_watchdog(solver)))
    reset!(get_iterator(solver), M)
    ls = get_kkt(solver).linear_solver
    for b in M
        reset!(column(get_kkt(solver), b))
        reset!(ls, b)
        attach_counters!(column(ls, b), solver.icnt[b])
    end
    return
end
# The values of the instances of `M` in the fields of `x` that have a value per instance
function reset_values!(x, M)
    for i in 1:nfields(x)
        v = getfield(x, i)
        v isa BatchVector && foreach(b -> v[b] = initial_value(eltype(v)), M)
    end
    return
end
# The value of an instance that starts: zero for a number, a count and a flag, an empty filter, ...
initial_value(::Type{T}) where {T} = T()
initial_value(::Type{T}) where {T <: Real} = zero(T)
initial_value(::Type{Tuple{T, T}}) where {T} = (zero(T), zero(T))
initial_value(::Type{String}) = " "
initial_value(::Type{Status}) = REGULAR
initial_value(::Type{<:MadNLPCounters}) = MadNLPCounters(start_time = _now())

abstract type DualInitializeOptions end
struct DualInitializeSetZero <: DualInitializeOptions end
struct DualInitializeLeastSquares <: DualInitializeOptions end

function initialize_dual(solver::AbstractMadNLPSolver{T}, ::Type{DualInitializeSetZero}, M) where {T}
    return foreach_column(fill!, M, get_y(solver), zero(T))
end
function initialize_dual(solver::AbstractMadNLPSolver{T}, ::Type{DualInitializeLeastSquares}, M) where {T}
    set_initial_rhs!(solver, get_kkt(solver), M)
    factorize_wrapper!(solver, M)
    is_solved = solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver), M
    )
    return set_multipliers!(solver, is_solved, M)
end

# The multipliers of the equality constraints from the least-squares estimate in `d`, or zero
# where the estimate is not finite, is too large, or its solve failed (`is_solved`).
function set_multipliers!(solver::AbstractMadNLPSolver{T}, is_solved, M) where {T}
    ny = colmap!(solver._work.v1, norm, M, dual(get_d(solver)), T(Inf))
    zero_y = solver._work.flag
    for b in M
        zero_y[b] = !is_solved[b] || !isfinite(ny[b]) || ny[b] > get_opt(solver).constr_mult_init_max
    end
    foreach_column(fill!, mask!(b -> zero_y[b], solver._masks.sub, M), get_y(solver), zero(T))
    foreach_column(copyto!, mask!(b -> !zero_y[b], solver._masks.sub, M), get_y(solver), dual(get_d(solver)))
    return
end

function reinitialize!(solver::AbstractMadNLPSolver{T}) where T
    M = copy!(solver._masks.init, allcolumns(solver))
    foreach_column(M, variable(get_x(solver)), get_cb(solver)) do x0, cb
        # The callback's x0: under MakeParameter it excludes the fixed variables, as get_x does.
        x0 .= get_x0(cb)
        # A callback that keeps the fixed variables (the dense one under MakeParameter) sets them to their
        # values, as initialize! does; the bounds it would relax are copies, as the solver's are already set.
        treat_fixed_variable_initialize!(cb, x0, copy(NLPModels.get_lvar(cb)), copy(NLPModels.get_uvar(cb)))
    end
    MadCore.forget_errors!(get_kkt(solver).linear_solver)
    MadCore.forget_unfinished!(get_iterator(solver))
    MadCore.forget_inertia_retry!(get_kkt(solver))

    eval_f_wrapper!(solver, solver.obj_val, get_x(solver), M)
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), M)
    eval_cons_wrapper!(solver, get_c(solver), get_x(solver), M)
    eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), M)
    eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver), M)

    theta = colmap!(solver._work.theta, get_theta, M, get_c(solver))
    RR = get_RR(solver)
    for b in M
        solver.theta_max[b] = T(1.0e4) * max(one(T), theta[b])
        solver.theta_min[b] = T(1.0e-4) * max(one(T), theta[b])
        solver.mu[b] = get_barrier(solver).mu_init
        solver.tau[b] = max(get_opt(solver).tau_min, one(T) - get_barrier(solver).mu_init)
        empty!(solver.filter[b])
        if RR !== nothing
            RR.n_feasible_returns[b] = 0
            RR.n_rescues[b] = 0
            RR.infeasible_seen[b] = false
        end
        solver.icnt[b].tiny_step = false
        # an earlier solve may have stopped inside a restoration phase, a rescue or an inertia correction
        solver.resto_phase[b] = solver.rescue[b] = REGULAR
        solver._work.held[b] = false
        push!(solver.filter[b], (solver.theta_max[b], -T(Inf)))
    end

    return
end

# major loops ---------------------------------------------------------
"""
    solve!(
        solver::AbstractMadNLPSolver,
        stats::MadNLPExecutionStats;
        kwargs...
    )

Solve the problem formulated inside `solver`. Return the solution
in `stats` by modifying inplace the values. The options are specified in `kwargs`.
A new `barrier` option is applied only if it has the same type as the solver's current
barrier update; otherwise it is ignored with a warning.

A second `solve!` starts from the starting point of the model, with the multipliers of the first one. The
instances of a queue start as in the first one.

The solver of a batch of models returns, and takes as `stats`, a vector of `MadNLPExecutionStats`.
Those of a model of the batch API get new vectors in each solve, which on a GPU are the columns of one
array for all instances: `copy` a vector to keep it without the others. With a queue, the vectors of the
results are on the host.
"""
solve!(solver::AbstractMadNLPSolver; kwargs...) = solve!(solver, execution_stats(solver, get_nlp(solver)); kwargs...)
function solve!(solver::AbstractMadNLPSolver, stats::Union{MadNLPExecutionStats, AbstractVector{<:MadNLPExecutionStats}}; kwargs...)
    if !isempty(kwargs)
        @warn(get_logger(solver),"The options set during resolve may not have an effect")
        ignored = set_options!(get_opt(solver), kwargs)
        isempty(ignored) || print_ignored_options(get_logger(solver), ignored)
        # The solver stores the barrier update with its concrete type, so only one of the same type
        # can replace it.
        barrier = get_opt(solver).barrier
        if barrier isa typeof(get_barrier(solver))
            set_barrier!(solver, barrier)
        else
            # keep the options consistent with the barrier update the solver uses
            get_opt(solver).barrier = get_barrier(solver)
            @warn(get_logger(solver), "The barrier update cannot change type during resolve; it is not changed")
        end
    end

    # If the problem has no free variable, do nothing
    if get_n(solver) == 0
        update_stats!(stats, solver)
        return stats
    end

    _reset_regions!(get_cnt(solver))
    sweeps = idle = 0
    single, queue = is_single(solver), has_queue(solver)
    # (instances that do not start keep the status INITIAL, not the result of another solve)
    queue && any(s -> s.status != INITIAL, stats) && copyto!(stats, execution_stats(solver, get_nlp(solver)))
    try
        if all(==(INITIAL), solver.status)
            @notice(get_logger(solver),"This is $(introduce()), running with $(introduce(get_kkt(solver).linear_solver))\n")
            single || @notice(get_logger(solver), @sprintf("Number of instances in the batch.....................: %8i", ninstances(solver)))
            queue && @notice(get_logger(solver), @sprintf("Number of instances that run at a time...............: %8i", nbatch(solver)))
            print_init(instance(solver))
            queue || @phase_region get_cnt(solver) :initialize_time initialize!(solver)
        elseif !queue # resolving the problem
            fill!(solver.status, REGULAR)
            reinitialize!(solver)
        end
        if queue # all columns are free, and the instances start from the first one on
            fill!(solver.rescue, REGULAR)
            fill!(solver.instance_index, 0)
            solver.n_started = 0
        end

        while any(b -> is_running(solver, b), allcolumns(solver)) || (queue && n_waiting(solver) > 0)
            # (through invokelatest, so that the code of the queue is compiled only for solvers that have one)
            queue && (idle = Base.invokelatest(refill!, solver, stats, idle)::Int)
            print_sweep(solver, sweeps; header = true)
            sweep!(solver)
            print_sweep(solver, sweeps)
            sweeps += 1
        end
    catch e
        # An exception that gets here ends every instance still running. (In a batch of several
        # instances, one of a model or of a linear solver ends its instance only: fail!.)
        status = exception_status(e)
        for b in allcolumns(solver)
            (is_running(solver, b) || solver.status[b] == INITIAL) && (solver.status[b] = status)
        end
        get_opt(solver).rethrow_error && !(e isa InvalidNumberException || e isa NotEnoughDegreesOfFreedomException) && rethrow(e)
    finally
        timer_flush!(get_cnt(solver).timer, get_cnt(solver))
        get_cnt(solver).total_time = _now() - get_cnt(solver).start_time
        if single
            s = instance(solver)
            if !(get_status(s) < SOLVE_SUCCEEDED)
                print_summary(s)
            end
            @notice(get_logger(solver), "$(Base.text_colors[color_status(get_status(s))])EXIT: $(get_status_output(get_status(s), get_opt(solver)))$(Base.text_colors[:normal])")
        else
            print_batch_summary(solver, stats, sweeps)
        end
        get_opt(solver).disable_garbage_collector &&
            (GC.enable(true); @warn(get_logger(solver),"Julia garbage collector is turned back on"))
        finalize(get_logger(solver))

        update_stats!(stats, solver)
    end


    return stats
end

#=
    The queue

A solver has a queue with the option `max_running`, or if its model has more instances than columns. The
instances start in their order, at first one in each column, and one that ends gives its column to the next
one. The steps of a sweep do not know of it: between two sweeps, `refill!` writes the results of instances
that have ended and starts others in their columns.
=#
n_waiting(solver::AbstractMadNLPSolver) = ninstances(solver) - solver.n_started

# The start of a few instances takes about as long as that of many on a GPU, and the running ones wait for it. Also, a
# sweep has the calls of its most demanding instance, so that instances at different points of their solves make
# all sweeps longer. So the free columns are filled together: once they have cost START_SWEEPS sweeps of all
# columns, or when they suffice for all instances that wait, or when no instance runs, or only instances in a
# feasibility rescue. Returns this cost so far, in columns times sweeps.
const START_SWEEPS = 24
function refill!(solver::AbstractMadNLPSolver, stats, idle)
    n = n_waiting(solver)
    slots = [b for b in allcolumns(solver) if !is_running(solver, b)]
    n > 0 && !isempty(slots) || return idle
    idle += length(slots)
    busy = any(b -> is_running(solver, b) && solver.rescue[b] == REGULAR, allcolumns(solver))
    busy && length(slots) < n && idle < START_SWEEPS * nbatch(solver) && return idle
    resize!(slots, min(n, length(slots)))
    update_stats!(stats, solver, slots)
    start!(solver, stats, slots, solver.n_started .+ (1:length(slots)))
    return 0
end

function start!(solver::AbstractMadNLPSolver, stats, slots, instances)
    # (0 until the data of the next instance are in place: an interrupt leaves no result of one to another)
    foreach(b -> solver.instance_index[b] = 0, slots)
    solver.n_started = last(instances)
    M = copy!(solver._masks.init, slots)
    @phase_region get_cnt(solver) :initialize_time begin
        reset!(solver, M)
        load!(solver, stats, slots, instances)
        initialize!(solver, filter!(b -> solver.instance_index[b] > 0, M))
    end
    return
end

# The data of the instances `instances` into the columns `slots`: those of a vector of models one by one, those of
# a model of the batch API in one call, or after an exception one by one. An instance that cannot be loaded ends with
# its exception, and its column stays free.
function load!(solver::AbstractMadNLPSolver, stats, slots, instances)
    nlp = get_nlp(solver)
    each_alone() = foreach((b, k) -> load!(solver, stats, [b], [k]), slots, instances)
    length(slots) > 1 && nlp isa BatchedModels && return each_alone()
    try
        load_instances!(nlp, slots, instances)
        set_cb!(solver, renew_callback(get_cb(solver), nlp, copy!(solver._masks.start, slots)))
        foreach((b, k) -> solver.instance_index[b] = k, slots, instances)
    catch e
        e isa InterruptException && rethrow()
        length(slots) > 1 && return each_alone()
        solver.status[only(slots)] = stats[only(instances)].status = exception_status(e)
        @warn(get_logger(solver), "Instance $(only(instances)) of the batch cannot be loaded: $(sprint(showerror, e))")
    end
    return
end

# The results of the solver of one model, or of a batch. With a queue they are on the host, since those of all
# instances may not fit on the device.
execution_stats(solver, nlp) = MadNLPExecutionStats(instance(solver))
function execution_stats(solver, nlp::NLPModels.AbstractBatchNLPModel)
    nlp1, queue = get_nlp(instance(solver)), has_queue(solver)
    x = queue ? similar(Array{eltype(get_x0(nlp1))}, 0) : get_x0(nlp1)
    # (without a queue, `update_stats!` sets the vectors of a model of the batch API)
    n, m = get_cb(solver) isa MadCore.TogetherCallback && !queue ? (0, 0) : (get_nvar(nlp1), get_ncon(nlp1))
    return [MadNLPExecutionStats(get_opt(solver), x, n, m) for _ in 1:ninstances(solver)]
end
update_stats!(stats::MadNLPExecutionStats, solver) = update!(stats, instance(solver))
# The results of the instances in the columns `slots`
function update_stats!(stats::AbstractVector{<:MadNLPExecutionStats}, solver, slots = allcolumns(solver))
    slots = filter(b -> solver.instance_index[b] > 0, slots)
    isempty(slots) && return stats
    results = [stats[solver.instance_index[b]] for b in slots]
    foreach((r, b) -> MadCore.update_values!(r, instance(solver, b)), results, slots)
    together, y = get_cb(solver) isa MadCore.TogetherCallback, get_y(solver)
    if !together && (!has_queue(solver) || column(y, 1) isa Array)
        foreach((r, b) -> _unpack_solution!(MadCore._vectors(r), instance(solver, b)), results, slots)
        return stats
    end
    # the vectors of all instances together: those of an instance are their columns
    nlp1 = get_nlp(instance(solver))
    n, m = get_nvar(nlp1), get_ncon(nlp1)
    vectors = map(len -> similar_batch(y, len), (n, m, n, n, m))
    if together
        _unpack_solution!(vectors, solver)
    else
        foreach(b -> _unpack_solution!(map(A -> column(A, b), vectors), instance(solver, b)), slots)
    end
    if has_queue(solver)
        hosts = map(A -> Array(MadCore._matrix(A)[:, slots]), vectors)
        for (j, r) in enumerate(results)
            foreach((v, A) -> copyto!(v, view(A, :, j)), MadCore._vectors(r), hosts)
        end
    else
        foreach((r, b) -> MadCore._set_vectors!(r, map(A -> owned_column(A, b), vectors)...), results, slots)
    end
    return stats
end
# In a batch, a model that throws at the evaluations for the multipliers of its fixed variables
# (`update_z!`, the last step) keeps its other results, and those of the other instances.
function _unpack_solution!(vectors, solver)
    try
        MadCore.unpack_solution!(vectors..., solver)
    catch e
        e isa InterruptException && rethrow()
        @warn(get_logger(solver), "The multipliers of the fixed variables are reported as zero: $(sprint(showerror, e))")
    end
    return
end

function exception_status(e)
    if e isa InvalidNumberException
        return e.callback == :obj ? INVALID_NUMBER_OBJECTIVE :
            e.callback == :grad ? INVALID_NUMBER_GRADIENT :
            e.callback == :cons ? INVALID_NUMBER_CONSTRAINTS :
            e.callback == :jac ? INVALID_NUMBER_JACOBIAN :
            e.callback == :hess ? INVALID_NUMBER_HESSIAN_LAGRANGIAN : INVALID_NUMBER_DETECTED
    elseif e isa NotEnoughDegreesOfFreedomException
        return NOT_ENOUGH_DEGREES_OF_FREEDOM
    elseif e isa LinearSolverException
        return ERROR_IN_STEP_COMPUTATION
    elseif e isa InterruptException
        return USER_REQUESTED_STOP
    end
    return INTERNAL_ERROR
end

# The iterate and the values of the instance stay as the failure left them.
function fail!(solver::MadNLPSolver, b, e::Exception)
    solver.status[b] = exception_status(e)
    solver.rescue[b] = REGULAR
    leave!(solver, b)
    # an objective that is not a number at the first point is not kept
    e isa InvalidNumberException && e.callback == :obj && (solver.obj_val[b] = 0)
    e isa InvalidNumberException ||
        @warn(get_logger(solver), "Instance $(solver.instance_index[b]) of the batch ends with an exception: $(sprint(showerror, e))")
    return
end
fail!(v::InstanceView, b, e::Exception) = fail!(getfield(v, :solver), getfield(v, :b), e)

# Instance `b` leaves the iteration of the sweep: the masks of the later steps drop it.
function leave!(solver::AbstractMadNLPSolver, b)
    solver.ended[b] = true
    masks = values(solver._masks)
    ntuple(i -> drop!(masks[i], b), Val(length(masks)))
    return
end

is_running(solver::AbstractMadNLPSolver, b) = solver.status[b] >= REGULAR || solver.rescue[b] != REGULAR

color_status(status::Status) =
    status <= SOLVE_SUCCEEDED ? :green :
    status <= SOLVED_TO_ACCEPTABLE_LEVEL ? :blue : :red


# One sweep of the solve loop takes each instance one iteration further: an iteration of the regular
# phase, in five stages, of the soft or of the robust restoration phase, or a step of the
# feasibility rescue of a phase that failed. An instance that ends its iteration (`ended`) skips the
# later steps of the sweep, so that a phase entered in a sweep starts in the next one. So does an
# instance that the direction stage has `held`. It takes up this stage in the next sweep.
function sweep!(solver::AbstractMadNLPSolver)
    fill!(solver.ended, false)
    # the stages of an iteration of the regular phase, for the instances `R` whose iteration goes on
    R = mask!(b -> solver.status[b] == REGULAR, solver._masks.regular, allcolumns(solver))
    N = mask!(b -> !solver._work.held[b], solver._masks.starting, R)
    any(N) && evaluate_stage!(solver, N)
    any(N) && setup_stage!(solver, N)
    any(R) && direction_stage!(solver, R)
    any(R) && step_stage!(solver, R)
    any(R) && update_stage!(solver, R)
    restoration_step!(solver, RESTORE, start_restore!, restore_iteration!)
    restoration_step!(solver, ROBUST, start_robust!, robust_iteration!)
    rescue_step!(solver)
    return
end

# A stage of the regular phase ends the iteration of an instance with a status: that of its next phase
# or of the end of its solve, or REGULAR (the second chance of the line search). A failure gets a rescue.
function end_regular!(solver::AbstractMadNLPSolver, b, status::Status)
    leave!(solver, b)
    solver.status[b] = status
    if status in (SEARCH_DIRECTION_BECOMES_TOO_SMALL, DIVERGING_ITERATES) && get_opt(solver).feasibility_fallback
        solver.rescue[b] = status
    end
    return
end

# An iteration of the restoration phase `phase`, RESTORE (soft) or ROBUST, of the instances in it, after
# the start of the phase in its first one
function restoration_step!(solver::AbstractMadNLPSolver, phase::Status, start!::F1, iteration!::F2) where {F1, F2}
    S = empty!(solver._masks.restoration)
    for b in allcolumns(solver)
        solver.status[b] == phase && solver.rescue[b] == REGULAR && !solver.ended[b] && push!(S, b)
    end
    any(S) || return
    @phase_region get_cnt(solver) :restoration_time begin
        start = empty!(solver._masks.start)
        for b in S
            solver.ended[b] = true
            if solver.resto_phase[b] != phase
                solver.icnt[b].restoration_cnt += 1
                push!(start, b)
            end
        end
        start!(solver, start)
        for b in start
            solver.resto_phase[b] = phase
        end
        iteration!(solver, S)
    end
    return
end

function end_phase!(solver::AbstractMadNLPSolver, b, status::Status)
    leave!(solver, b)
    solver.resto_phase[b] = REGULAR
    solver.status[b] = status
    return
end

function reached_limit(solver::AbstractMadNLPSolver, b)
    solver.icnt[b].k >= get_opt(solver).max_iter && return MAXIMUM_ITERATIONS_EXCEEDED
    _now() - solver.icnt[b].start_time >= get_opt(solver).max_wall_time && return MAXIMUM_WALLTIME_EXCEEDED
    return nothing
end

# The stages of an iteration of the regular phase

function evaluate_stage!(solver::AbstractMadNLPSolver, R)
    sub = solver._masks.sub
    if !get_opt(solver).jacobian_constant
        eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), mask!(b -> solver.icnt[b].k != 0, sub, R))
    end

    @phase_region get_cnt(solver) :convergence_time _check_convergence!(solver, R)

    # evaluate Hessian
    if !get_opt(solver).hessian_constant
        eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver), mask!(b -> solver.icnt[b].k != 0, sub, R))
    end
    return
end

# The barrier parameter and the KKT system of the Newton step
function setup_stage!(solver::AbstractMadNLPSolver, R)
    cnt = get_cnt(solver)
    # the scaling of the termination tests, which evaluate_stage! computed at the same multipliers
    @phase_region cnt :barrier_time _update_barrier_parameter!(solver, solver._work.sc, R)

    @phase_region cnt :step_setup_time begin
        set_aug_diagonal!(get_kkt(solver), solver, R)
        set_aug_rhs!(solver, get_kkt(solver), get_c(solver), solver.mu, R)
        dual_inf_perturbation!(primal(get_p(solver)), get_ind_llb(solver), get_ind_uub(solver), solver.mu, get_opt(solver).kappa_d, R)
    end
    return
end

# The Newton step: the KKT system factorized with the inertia correction, and solved. On a GPU, a
# solve for a few instances may take about as long as one for all. So the instances do not wait for the
# further solves of fewer than a quarter of them: these are held until the next sweep, where their
# solves are calls for the other instances too. (Up to four instances wait for one another.)
function direction_stage!(solver::AbstractMadNLPSolver, R)
    @trace(get_logger(solver), "Computing the Newton step.")
    waiting = (length(R) - 1) ÷ 4
    corrected = @phase_region get_cnt(solver) :inertia_time inertia_correction!(get_inertia_corrector(solver), solver, R, waiting)
    for b in R
        if !(b in corrected)
            end_regular!(solver, b, ROBUST)
        elseif solver._work.held[b]
            leave!(solver, b)
        end
    end
    return
end

function step_stage!(solver::AbstractMadNLPSolver, R)
    @phase_region get_cnt(solver) :line_search_time _line_search_step!(solver, R)
    status = solver._work.status
    for b in R
        status[b] == LINESEARCH_SUCCEEDED || end_regular!(solver, b, status[b])
    end
    return
end

function update_stage!(solver::AbstractMadNLPSolver, R)
    @phase_region get_cnt(solver) :update_time _update_iterate!(solver, R)

    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), R)

    wd = watchdog_state(solver)
    for b in R
        cnt = solver.icnt[b]
        # count consecutive shortened steps outside a watchdog
        if get_opt(solver).watchdog && wd !== nothing && !wd.in_watchdog[b]
            wd.shortened_iter[b] = cnt.l == 1 ? 0 : wd.shortened_iter[b] + 1
        end
        cnt.k += 1
    end
    @trace(get_logger(solver), "Proceeding to the next interior point iteration.")
    return
end

"""
    check_convergence!(solver, R)

Termination test of the regular phase, as in Ipopt, for the instances of the mask `R`. The solve
succeeds when the scaled KKT error is below `tol` and the dual infeasibility, constraint violation and
complementarity of the unscaled problem are below `dual_inf_tol`, `constr_viol_tol` and
`compl_inf_tol`. An iterate is acceptable under the `acceptable_*` counterparts of the same four
tolerances. The scaled measures are those that the convergence check has already computed; the
scaling is that of the callback of each instance. An instance that meets the test ends its iteration
with its status.
"""
function check_convergence!(solver::AbstractMadNLPSolver, R)
    opt = get_opt(solver)
    cb = get_cb(solver)
    w = solver._work
    inf_total, inf_du, constr_viol = w.v2, w.v3, w.v4
    # The unscaled measures cost one more reduction, so only an iterate that already meets a
    # scaled tolerance computes them.
    N = empty!(solver._masks.sub)
    for b in R
        # The test uses the measure inf_pr_orig in place of the slack residual; the filter and the
        # barrier sub-problem keep the slack residual.
        inf_total[b] = max(w.inf_pr_orig[b], solver.inf_du[b], solver.inf_compl[b])
        if inf_total[b] > max(opt.tol, opt.acceptable_tol)
            solver.icnt[b].acceptable_cnt = 0
        else
            push!(N, b)
        end
    end
    any(N) || return
    colmap!(
        (; inf_du, constr_viol), get_unscaled_values, N,
        full(get_f(solver)), full(get_zl(solver)), full(get_zu(solver)), get_jacl(solver), get_c(solver),
        full(get_x(solver)), full(get_xl(solver)), full(get_xu(solver)),
        cb.ind_eq, get_ind_ineq(solver), con_scales(cb), n_variables(cb),
    )
    for b in N
        status = convergence_status!(solver, b, inf_total[b], solver.inf_compl[b] * w.sc[b], inf_du[b], constr_viol[b])
        status === nothing || end_regular!(solver, b, status)
    end
    return
end

# The test of instance `b`, from the scaled KKT error `inf_total`, the complementarity `compl` at
# `mu = 0` (before the division by `sc`), and `inf_du` and `constr_viol` of get_unscaled_values.
# Returns the termination status, or `nothing` to continue.
function convergence_status!(solver::AbstractMadNLPSolver, b, inf_total, compl, inf_du, constr_viol)
    opt = get_opt(solver)
    cnt = solver.icnt[b]
    obj_scale = column(get_cb(solver), b).obj_scale[]
    inf_du /= obj_scale
    inf_compl = compl / obj_scale
    if inf_total <= opt.tol && inf_du <= opt.dual_inf_tol &&
            constr_viol <= opt.constr_viol_tol && inf_compl <= opt.compl_inf_tol
        return SOLVE_SUCCEEDED
    end
    if inf_total <= opt.acceptable_tol && inf_du <= opt.acceptable_dual_inf_tol &&
            constr_viol <= opt.acceptable_constr_viol_tol && inf_compl <= opt.acceptable_compl_inf_tol
        cnt.acceptable_cnt < opt.acceptable_iter || return SOLVED_TO_ACCEPTABLE_LEVEL
        cnt.acceptable_cnt += 1
    else
        cnt.acceptable_cnt = 0
    end
    return nothing
end

# The parts of the stages, each timed in its own field of the counters.

# The scaling and the termination measures, in one reduction on a GPU, as a map of `colmaps!`
residual_map(solver::AbstractMadNLPSolver{T}) where {T} = (
    (; solver._work.sd, solver._work.sc, solver.inf_pr, solver.inf_du, solver.inf_compl), get_convergence_values,
    get_y(solver), get_c(solver), complementarity_args(solver)...,
    full(get_f(solver)), full(get_zl(solver)), full(get_zu(solver)), get_jacl(solver), T(get_opt(solver).s_max),
)

# residuals, printing and termination tests, which end the solve of an instance or not
function _check_convergence!(solver::AbstractMadNLPSolver{T}, R) where {T}
    opt = get_opt(solver)
    inf_pr_orig, norm_x = solver._work.inf_pr_orig, solver._work.v1
    jtprod!(get_jacl(solver), get_kkt(solver), get_y(solver), R)
    colmaps!(
        R,
        residual_map(solver),
        # the measure of the convergence test, and the norm of the divergence test
        (inf_pr_orig, norm, inf_pr_orig_entries!(solver, R), Inf),
        (norm_x, norm, variable(get_x(solver)), Inf),
    )

    print_iter(solver, R)

    # evaluate termination criteria
    @trace(get_logger(solver), "Evaluating termination criteria.")
    for b in R
        !(get_intermediate_callback(solver)(instance(solver, b), UserCallbackRegular())::Bool) && end_regular!(solver, b, USER_REQUESTED_STOP)
    end
    check_convergence!(solver, R)
    # As in Ipopt, the iterates diverge when the primal variables grow past the tolerance.
    # A watchdog trial step may blow up the iterate before the rollback, so the test waits
    # until the watchdog ends.
    for b in R
        !watchdog_active(solver, b) && norm_x[b] > opt.diverging_iterates_tol && end_regular!(solver, b, DIVERGING_ITERATES)
    end
    for b in R
        limit = reached_limit(solver, b)
        limit === nothing || end_regular!(solver, b, limit)
    end
    return
end

function _update_barrier_parameter!(solver::AbstractMadNLPSolver{T}, sc, R) where {T}
    @trace(get_logger(solver), "Updating the barrier parameter.")
    mu_prev = copyto!(solver._work.mu_prev, solver.mu)
    update_barrier!(get_barrier(solver), solver, sc, R)
    for b in R
        # The tiny-step flag is about the last step only: clear it whichever barrier rule ran.
        solver.icnt[b].tiny_step = false
        # A change of the barrier parameter keeps a watchdog going, with the reference values
        # re-evaluated at the new μ: the barrier objective and its directional derivative are
        # affine in μ. This deviates from Ipopt, which resets the watchdog here. A later rollback
        # restores the direction computed for the old μ, which need not be a descent direction
        # for the new barrier objective; the filter and θ tests still guard acceptance.
        if watchdog_active(solver, b) && solver.mu[b] != mu_prev[b]
            update_watchdog_reference!(watchdog_state(solver), b, solver.mu[b])
        end
    end
    return
end

# the watchdog, the filter line search and the slack reset; the line search status
function _line_search_step!(solver::AbstractMadNLPSolver{T}, R) where {T}
    opt = get_opt(solver)
    status = solver._work.status
    # After watchdog_shortened_iter_trigger consecutive shortened steps, the watchdog saves the
    # iterate and takes up to watchdog_trial_iter_max full steps, as in Ipopt.
    if opt.watchdog
        get_watchdog(solver) === nothing && set_watchdog!(solver, WatchdogState(solver))
        wd::WatchdogState = get_watchdog(solver)
        W = mask!(solver._masks.watchdog, R) do b
            !wd.in_watchdog[b] && wd.shortened_iter[b] >= opt.watchdog_shortened_iter_trigger
        end
        save_watchdog_iterate!(solver, wd, W)
        for b in W
            wd.in_watchdog[b] = true
            wd.trial_iter[b] = 0
            wd.shortened_iter[b] = 0
        end
    end

    @trace(get_logger(solver), "Backtracking line search initiated.")
    filter_line_search!(solver, copy!(solver._masks.line_search, R))
    # the instances that roll back to the watchdog's reference and take the usual line search there
    W = empty!(solver._masks.watchdog)
    for b in R
        watchdog_active(solver, b) || continue
        state = watchdog_state(solver)
        if status[b] == LINESEARCH_SUCCEEDED && solver.ftype[b] != "w"
            # a step accepted relative to the reference ends the watchdog
            state.in_watchdog[b] = false
        elseif status[b] == LINESEARCH_SUCCEEDED
            # a tentative full step, not acceptable relative to the reference
            state.trial_iter[b] += 1
            # no progress: roll back. A second-order correction there solves with the KKT system
            # factorized at the tentative point; the filter still vets any step it produces.
            state.trial_iter[b] > opt.watchdog_trial_iter_max && push!(W, b)
        else
            # the watchdog failed: roll back
            push!(W, b)
        end
    end
    if any(W)
        state = watchdog_state(solver)
        restore_watchdog_iterate!(solver, state, W)
        for b in W
            state.in_watchdog[b] = false
        end
        filter_line_search!(solver, copy!(solver._masks.line_search, W))
    end
    # After the line search: the filter holds the trial point before the reset, which only
    # makes it more permissive.
    opt.slack_reset && reset_slacks!(solver, mask!(b -> status[b] == LINESEARCH_SUCCEEDED, solver._masks.sub, R))
    return
end

function _update_iterate!(solver::AbstractMadNLPSolver{T}, M) where {T}
    @trace(get_logger(solver), "Updating primal-dual variables.")
    foreach_column(copyto!, M, full(get_x(solver)), full(get_x_trial(solver)))
    foreach_column(copyto!, M, get_c(solver), get_c_trial(solver))
    for b in M
        solver.obj_val[b] = solver.obj_val_trial[b]
    end
    adjust_boundary!(get_x_lr(solver), get_xl_r(solver), get_x_ur(solver), get_xu_r(solver), solver.mu, M)

    foreach_column(axpy!, M, solver.alpha, dual(get_d(solver)), get_y(solver))

    @masked M begin
        get_zl_r(solver) .+= solver.alpha_z .* dual_lb(get_d(solver))
        get_zu_r(solver) .+= solver.alpha_z .* dual_ub(get_d(solver))
    end
    reset_bound_dual!(
        primal(get_zl(solver)),
        primal(get_x(solver)),
        primal(get_xl(solver)),
        solver.mu, get_opt(solver).kappa_sigma, M,
    )
    reset_bound_dual!(
        primal(get_zu(solver)),
        primal(get_xu(solver)),
        primal(get_x(solver)),
        solver.mu, get_opt(solver).kappa_sigma, M,
    )
    return
end

# A restoration phase of the instances of a solver from their current points, in sweeps as in a
# solve: the soft phase, or the robust phase with the feasibility rescue after a failure. Returns
# the status after it: that of the one instance, or of each instance of a batch.
restore!(solver::AbstractMadNLPSolver) = run_phase!(solver, RESTORE)
robust!(solver::AbstractMadNLPSolver) = run_phase!(solver, ROBUST)
function run_phase!(solver::AbstractMadNLPSolver, phase::Status)
    fill!(solver.status, phase)
    while any(==(phase), solver.status)
        sweep!(solver)
    end
    return nbatch(solver) == 1 ? get_status(solver) : solver.status
end

# The start of the soft restoration phase: the backup of the iterate, and the error there.
function start_restore!(solver::AbstractMadNLPSolver{T}, M) where {T}
    # Backup the previous primal iterate
    foreach_column(copyto!, M, primal(get__w1(solver)), full(get_x(solver)))
    foreach_column(copyto!, M, dual(get__w1(solver)), get_y(solver))
    foreach_column(copyto!, M, dual(get__w2(solver)), get_c(solver))

    colmap!(
        solver.resto_error,
        get_F,
        M,
        get_c(solver),
        primal(get_f(solver)),
        primal(get_zl(solver)),
        primal(get_zu(solver)),
        get_jacl(solver),
        complementarity_args(solver)...,
        solver.mu,
    )
    for b in M
        solver.del_w[b] = zero(T)
        solver.alpha_z[b] = zero(T)
        solver.ftype[b] = "R"
    end
    return
end

# One iteration of the soft restoration phase: the step along the last direction, the tests at the
# new iterate, and the next direction. The error of the phase at the iterate is in `resto_error`.
function restore_iteration!(solver::AbstractMadNLPSolver{T}, S) where {T}
    w = solver._work
    opt = get_opt(solver)
    alpha_max, alpha_du = w.alpha_max, w.v1
    colmaps!(
        S,
        (alpha_max, get_alpha_max, primal(get_x(solver)), primal(get_xl(solver)), primal(get_xu(solver)), primal(get_d(solver)), solver.tau),
        (alpha_du, get_alpha_z, get_zl_r(solver), get_zu_r(solver), dual_lb(get_d(solver)), dual_ub(get_d(solver)), solver.tau),
    )
    for b in S
        solver.alpha[b] = min(alpha_max[b], alpha_du[b])
    end

    foreach_column(axpy!, S, solver.alpha, primal(get_d(solver)), full(get_x(solver)))
    foreach_column(axpy!, S, solver.alpha, dual(get_d(solver)), get_y(solver))
    @masked S begin
        get_zl_r(solver) .+= solver.alpha .* dual_lb(get_d(solver))
        get_zu_r(solver) .+= solver.alpha .* dual_ub(get_d(solver))
    end

    eval_cons_wrapper!(solver, get_c(solver), get_x(solver), S)
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), S)
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver), S)

    !opt.jacobian_constant && eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), S)
    jtprod!(get_jacl(solver), get_kkt(solver), get_y(solver), S)

    F_trial = colmap!(
        w.v1,
        get_F,
        S,
        get_c(solver),
        primal(get_f(solver)),
        primal(get_zl(solver)),
        primal(get_zu(solver)),
        get_jacl(solver),
        complementarity_args(solver)...,
        solver.mu,
    )
    # a trial point whose error is not finite (an evaluation at it failed) falls back too
    for b in S
        if !(F_trial[b] <= opt.soft_resto_pderror_reduction_factor * solver.resto_error[b])
            copyto!(column(primal(get_x(solver)), b), column(primal(get__w1(solver)), b))
            copyto!(column(get_y(solver), b), column(dual(get__w1(solver)), b))
            copyto!(column(get_c(solver), b), column(dual(get__w2(solver)), b)) # restore the previous primal iterate
            end_phase!(solver, b, ROBUST)
        end
    end

    adjust_boundary!(get_x_lr(solver), get_xl_r(solver), get_x_ur(solver), get_xu_r(solver), solver.mu, S)

    for b in S
        solver.resto_error[b] = F_trial[b]
    end

    theta, varphi = w.theta, w.varphi
    colmap!(
        (; theta, varphi), get_trial_values, S,
        solver.obj_val, get_c(solver), get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu,
    )

    for b in S
        cnt = solver.icnt[b]
        cnt.k += 1
        if !(get_intermediate_callback(solver)(instance(solver, b), UserCallbackRestore())::Bool)
            end_phase!(solver, b, USER_REQUESTED_STOP)
        elseif is_filter_acceptable(solver.filter[b], theta[b], varphi[b])
            end_phase!(solver, b, REGULAR)
        else
            cnt.t += 1
            limit = reached_limit(solver, b)
            limit === nothing || end_phase!(solver, b, limit)
        end
    end


    colmaps!(
        S,
        residual_map(solver),
        (solver.inf_compl_mu, get_inf_compl, complementarity_args(solver)..., solver.mu, w.sc),
    )
    print_iter(solver, S)

    !opt.hessian_constant && eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver), S)
    set_aug_diagonal!(get_kkt(solver), solver, S)
    set_aug_rhs!(solver, get_kkt(solver), get_c(solver), solver.mu, S)

    dual_inf_perturbation!(primal(get_p(solver)), get_ind_llb(solver), get_ind_uub(solver), solver.mu, opt.kappa_d, S)
    factorize_wrapper!(solver, S)
    # a failed refinement or a non-finite step (a failed Cholesky factorization of a nonconvex
    # problem) goes to the robust restoration phase
    solved = solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver), S
    )
    finite = colmap!(w.flag, is_valid, mask!(b -> solved[b], solver._masks.sub, S), full(get_d(solver)))
    for b in S
        if solved[b] && finite[b]
            solver.ftype[b] = "f"
        else
            end_phase!(solver, b, ROBUST)
        end
    end
    return
end

# Largest number of times one solve returns from a restoration phase that converged at a
# feasible point; after that, such a phase ends the solve as infeasible.
const MAX_FEASIBLE_RETURNS = 5

function return_to_regular!(solver::AbstractMadNLPSolver{T}, M = allcolumns(solver)) where {T}
    @trace(get_logger(solver), "Going back to the regular phase.")
    set_initial_rhs!(solver, get_kkt(solver), M)
    initialize!(get_kkt(solver), M)

    factorize_wrapper!(solver, M)
    is_solved = solve_refine_wrapper!(
        get_d(solver), solver, get_p(solver), get__w4(solver), M
    )
    set_multipliers!(solver, is_solved, M)

    for b in M
        solver.icnt[b].k += 1
        solver.icnt[b].t += 1
    end
    return
end

function start_robust!(solver::AbstractMadNLPSolver, M)
    # The watchdog belongs to the regular phase. Restoration entered from a tentative point
    # starts from the reference instead.
    wd = watchdog_state(solver)
    if wd !== nothing
        restore_watchdog_iterate!(solver, wd, mask!(b -> wd.in_watchdog[b], solver._masks.watchdog, M))
        for b in M
            wd.in_watchdog[b] = false
            wd.shortened_iter[b] = 0
            wd.trial_iter[b] = 0
        end
    end
    initialize_robust_restorer!(solver, M)
    return
end

# After a failure of the robust phase, a feasibility rescue follows, from the point where the phase
# started, and the verdict on the phase comes after it: until then, the status is ROBUST. (Called in
# many places, and run once per phase: not inlined.)
@noinline function end_robust!(solver::AbstractMadNLPSolver, b, status::Status)
    if get_opt(solver).feasibility_fallback && status in (RESTORATION_FAILED, SEARCH_DIRECTION_BECOMES_TOO_SMALL, INFEASIBLE_PROBLEM_DETECTED)
        RR::RobustRestorer = get_RR(solver)
        status == INFEASIBLE_PROBLEM_DETECTED && (RR.infeasible_seen[b] = true)
        solver.rescue[b] = status
        status = ROBUST
    end
    return end_phase!(solver, b, status)
end

function robust_iteration!(solver::AbstractMadNLPSolver{T}, U) where {T}
    RR::RobustRestorer = get_RR(solver)
    w = solver._work
    opt = get_opt(solver)
    if !opt.jacobian_constant
        eval_jac_wrapper!(solver, get_kkt(solver), get_x(solver), U)
    end
    jtprod!(get_jacl(solver), get_kkt(solver), get_y(solver), U)

    # evaluate termination criteria
    @trace(get_logger(solver), "Evaluating restoration phase termination criteria.")
    colmaps!(
        U,
        residual_map(solver),
        # Robust restoration phase error
        (RR.inf_pr_R, get_inf_pr_R, get_c(solver), RR.pp, RR.nn),
        (RR.inf_du_R, get_inf_du_R, RR.f_R, get_y(solver), primal(get_zl(solver)), primal(get_zu(solver)), get_jacl(solver), RR.zp, RR.zn, opt.rho, w.sd),
        (RR.inf_compl_R, get_inf_compl_R, complementarity_args(solver)..., RR.pp, RR.zp, RR.nn, RR.zn, zero(T), w.sc),
    )

    print_iter(solver, U; is_resto = true)
    for b in U
        !(get_intermediate_callback(solver)(instance(solver, b), UserCallbackRobust())::Bool) && end_robust!(solver, b, USER_REQUESTED_STOP)
    end

    # the instances that go back to the regular phase
    back = empty!(solver._masks.back)
    for b in U
        if max(RR.inf_pr_R[b], RR.inf_du_R[b], RR.inf_compl_R[b]) <= opt.tol
            # A feasible point is not evidence of infeasibility: the regular phase takes over,
            # with a filter that no longer blocks the point.
            if solver.inf_pr[b] <= opt.tol && RR.n_feasible_returns[b] < MAX_FEASIBLE_RETURNS
                RR.n_feasible_returns[b] += 1
                empty!(solver.filter[b])
                push!(solver.filter[b], (solver.theta_max[b], -T(Inf)))
                push!(back, b)
            else
                end_robust!(solver, b, INFEASIBLE_PROBLEM_DETECTED)
            end
        end
    end
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver), back)
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), back)
    leave_robust!(solver, back)

    for b in U
        limit = reached_limit(solver, b)
        limit === nothing || end_robust!(solver, b, limit)
    end

    # update the barrier parameter
    @trace(get_logger(solver), "Updating restoration phase barrier parameter.")
    _update_monotone_RR!(get_barrier(solver), solver, w.sc, U)

    # compute the Newton step
    if !opt.hessian_constant
        eval_lag_hess_wrapper!(solver, get_kkt(solver), get_x(solver), get_y(solver), U; is_resto = true)
    end

    # solve the restoration phase primal-dual system with inertia correction
    @trace(get_logger(solver), "Solving restoration phase primal-dual system.")
    set_aug_RR!(get_kkt(solver), solver, RR, U)
    set_aug_rhs_RR!(solver, get_kkt(solver), RR, opt.rho, U)
    corrected = inertia_correction!(get_inertia_corrector(solver), solver, U)
    for b in U
        b in corrected || end_robust!(solver, b, RESTORATION_FAILED)
    end
    finish_aug_solve_RR!(
        RR.dpp, RR.dnn, RR.dzp, RR.dzn, get_y(solver), dual(get_d(solver)),
        RR.pp, RR.nn, RR.zp, RR.zn, RR.mu_R, opt.rho, U,
    )

    # filter start
    @trace(get_logger(solver), "Backtracking line search initiated.")
    filter_line_search_RR!(solver, copy!(solver._masks.line_search, U))
    status = w.status
    for b in U
        status[b] == LINESEARCH_SUCCEEDED || end_robust!(solver, b, status[b])
    end

    @trace(get_logger(solver), "Updating primal-dual variables.")
    foreach_column(copyto!, U, full(get_x(solver)), full(get_x_trial(solver)))
    foreach_column(copyto!, U, get_c(solver), get_c_trial(solver))
    foreach_column(copyto!, U, RR.pp, RR.pp_trial)
    foreach_column(copyto!, U, RR.nn, RR.nn_trial)

    for b in U
        RR.obj_val_R[b] = RR.obj_val_R_trial[b]
    end
    set_f_RR!(solver, RR, U)

    foreach_column(axpy!, U, solver.alpha, dual(get_d(solver)), get_y(solver))
    foreach_column(axpy!, U, solver.alpha_z, RR.dzp, RR.zp)
    foreach_column(axpy!, U, solver.alpha_z, RR.dzn, RR.zn)

    @masked U begin
        get_zl_r(solver) .+= solver.alpha_z .* dual_lb(get_d(solver))
        get_zu_r(solver) .+= solver.alpha_z .* dual_ub(get_d(solver))
    end

    reset_bound_dual!(
        primal(get_zl(solver)),
        primal(get_x(solver)),
        primal(get_xl(solver)),
        RR.mu_R, opt.kappa_sigma, U,
    )
    reset_bound_dual!(
        primal(get_zu(solver)),
        primal(get_xu(solver)),
        primal(get_x(solver)),
        RR.mu_R, opt.kappa_sigma, U,
    )
    reset_bound_dual!(RR.zp, RR.pp, RR.mu_R, opt.kappa_sigma, U)
    reset_bound_dual!(RR.zn, RR.nn, RR.mu_R, opt.kappa_sigma, U)

    adjust_boundary!(get_x_lr(solver), get_xl_r(solver), get_x_ur(solver), get_xu_r(solver), solver.mu, U)

    # check if going back to regular phase
    @trace(get_logger(solver), "Checking if going back to regular phase.")
    eval_f_wrapper!(solver, solver.obj_val, get_x(solver), U)
    eval_grad_f_wrapper!(solver, get_f(solver), get_x(solver), U)
    theta, varphi = w.theta, w.varphi
    colmap!(
        (; theta, varphi), get_trial_values, U,
        solver.obj_val, get_c(solver), get_x_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_ur(solver), solver.mu,
    )

    back = mask!(solver._masks.back, U) do b
        is_filter_acceptable(solver.filter[b], theta[b], varphi[b]) &&
            theta[b] <= opt.required_infeasibility_reduction * RR.theta_ref[b]
    end
    leave_robust!(solver, back)

    for b in U
        limit = reached_limit(solver, b)
        if limit !== nothing
            end_robust!(solver, b, limit)
        else
            @trace(get_logger(solver), "Proceeding to the next restoration phase iteration.")
            solver.icnt[b].k += 1
            solver.icnt[b].t += 1
        end
    end
    return
end

function leave_robust!(solver::AbstractMadNLPSolver, back)
    any(back) || return
    return_to_regular!(solver, back)
    for b in back
        end_robust!(solver, b, REGULAR)
    end
    return
end

# The second-order correction of the instances `S`, whose full step the line search rejected, with the
# values of the line search. Returns whether the correction gives the step of each instance.
function second_order_correction(
        solver::AbstractMadNLPSolver{T}, S, alpha_max, theta, varphi, theta_trial, varphi_d, switching_condition,
    ) where {T}
    @trace(get_logger(solver),"Second-order correction started.")
    w = solver._work
    opt = get_opt(solver)
    accepted, theta_soc_old = w.soc_accepted, w.v1
    # the instances whose correction goes on
    P = copy!(solver._masks.soc_round, S)

    # The correction step is solved into _w1; c_soc lives in _w2, which the solve does not overwrite.
    wx = primal(get__w1(solver))
    c_soc = dual(get__w2(solver))
    foreach_column(copyto!, P, c_soc, get_c_trial(solver))
    foreach_column(axpy!, P, alpha_max, get_c(solver), c_soc)

    for b in P
        accepted[b] = false
        theta_soc_old[b] = theta_trial[b]
    end
    for p in 1:opt.max_soc
        any(P) || break
        # compute second order correction
        set_aug_rhs!(solver, get_kkt(solver), c_soc, solver.mu, P)
        dual_inf_perturbation!(
            primal(get_p(solver)),
            get_ind_llb(solver), get_ind_uub(solver), solver.mu, opt.kappa_d, P,
        )
        solve_refine_wrapper!(
            get__w1(solver), solver, get_p(solver), get__w4(solver), P
        )
        alpha_soc = colmap!(
            w.v2,
            get_alpha_max,
            P,
            primal(get_x(solver)),
            primal(get_xl(solver)),
            primal(get_xu(solver)),
            wx, solver.tau
        )

        foreach_column(copyto!, P, primal(get_x_trial(solver)), primal(get_x(solver)))
        foreach_column(axpy!, P, alpha_soc, wx, primal(get_x_trial(solver)))
        eval_cons_wrapper!(solver, get_c_trial(solver), get_x_trial(solver), P)
        eval_f_wrapper!(solver, solver.obj_val_trial, get_x_trial(solver), P)

        theta_soc, varphi_soc = w.v3, w.v4
        colmap!(
            (; theta = theta_soc, varphi = varphi_soc), get_trial_values, P,
            solver.obj_val_trial, get_c_trial(solver),
            get_x_trial_lr(solver), get_xl_r(solver), get_xu_r(solver), get_x_trial_ur(solver), solver.mu,
        )

        for b in P
            if !is_filter_acceptable(solver.filter[b], theta_soc[b], varphi_soc[b])
                drop!(P, b)
            elseif theta[b] <= solver.theta_min[b] && switching_condition[b]
                # Case I
                if is_armijo(varphi_soc[b], varphi[b], opt.eta_phi, solver.alpha[b], varphi_d[b])
                    @trace(get_logger(solver), "Step in second order correction accepted by armijo condition.")
                    solver.ftype[b] = "F"
                    solver.alpha[b] = alpha_soc[b]
                    accepted[b] = true
                    drop!(P, b)
                end
            else
                # Case II
                if is_sufficient_progress(theta_soc[b], theta[b], opt.gamma_theta, varphi_soc[b], varphi[b], opt.gamma_phi, has_constraints(solver))
                    @trace(get_logger(solver), "Step in second order correction accepted by sufficient progress.")
                    solver.ftype[b] = "H"
                    solver.alpha[b] = alpha_soc[b]
                    accepted[b] = true
                    drop!(P, b)
                end
            end
            b in P || continue
            if theta_soc[b] > opt.kappa_soc * theta_soc_old[b]
                drop!(P, b)
            else
                theta_soc_old[b] = theta_soc[b]
            end
        end
        # c_soc <- alpha_soc * c_soc + c(x_soc), as in Ipopt
        @masked P c_soc .= alpha_soc .* c_soc .+ get_c_trial(solver)
    end
    @trace(get_logger(solver),"Second-order correction terminated.")

    return accepted
end


# Consecutive iterations that need δ_c before the Jacobian is taken as degenerate (Ipopt's
# degen_iters_max). The determination then holds for the rest of the solver's life, as in Ipopt
# within one solve.
const DEGEN_ITERS_MAX = 3

# A solve with δ_c alone is kept only if iterative refinement reached its target accuracy
# (richardson_tol). The weaker acceptable level is left to the joint δ_w + δ_c schedule. For the
# instances `A`, whose solve succeeded, `solved` is then whether it is accurate.
function accurate_solve!(solver::AbstractMadNLPSolver{T}, A) where {T}
    any(A) || return
    iterator = get_iterator(solver)
    iterator isa RichardsonIterator || return
    w = solver._work
    d, p, w3 = get_d(solver), get_p(solver), get__w3(solver)
    foreach_column(copyto!, A, full(w3), full(p))
    mul!(w3, get_kkt(solver), d, -one(T), one(T), A)
    norm_p, norm_w, norm_d = w.v1, w.v2, w.v3
    colmaps!(A, (norm_p, norm, full(p), Inf), (norm_w, norm, full(w3), Inf), (norm_d, norm, full(d), Inf))
    for b in A
        norm_p[b] == zero(T) && continue
        ratio = norm_w[b] / (min(norm_d[b], T(1.0e6) * norm_p[b]) + norm_p[b])
        w.solved[b] = ratio < iterator.opt.richardson_tol
    end
    return
end

# The parts that the methods of inertia_correction! share. It returns the mask of the instances whose
# correction succeeded. The method for InertiaBased stops when at most `waiting` instances have no
# step yet. They are in the mask too, but `held`, and the next call for them goes on with theirs.

# The start of the correction of the instances `N`, without regularization
function _start_correction!(solver::AbstractMadNLPSolver{T}, N) where {T}
    w = solver._work
    for b in N
        w.del_w_prev[b] = zero(T)
        w.del_c_prev[b] = zero(T)
        solver.del_w[b] = zero(T)
        solver.del_c[b] = zero(T)
        w.started_dw[b] = false
    end
    return N
end

_dual_perturbation(solver::AbstractMadNLPSolver, b) =
    get_opt(solver).jacobian_regularization_value * solver.mu[b]^(get_opt(solver).jacobian_regularization_exponent)

# The next δ_w of instance `b`. Returns false if it is too big: the correction failed.
function _increase_perturbation!(solver::AbstractMadNLPSolver{T}, b) where {T}
    opt = get_opt(solver)
    del_w, del_w_last, started_dw = solver.del_w, solver.del_w_last, solver._work.started_dw
    if !started_dw[b]
        del_w[b] = del_w_last[b] == zero(T) ? opt.first_hessian_perturbation :
            max(opt.min_hessian_perturbation, opt.perturb_dec_fact * del_w_last[b])
        started_dw[b] = true
    else
        del_w[b] *= del_w_last[b] == zero(T) ? opt.perturb_inc_fact_first : opt.perturb_inc_fact
        if del_w[b] > opt.max_hessian_perturbation
            solver.icnt[b].k += 1
            @debug(get_logger(solver), "Primal regularization is too big. Switching to restoration phase.")
            return false
        end
    end
    return true
end

# The regularization (`del_w`, `del_c`) into the KKT systems
function _regularize_kkt!(solver::AbstractMadNLPSolver, P)
    w = solver._work
    primal, dual = w.v1, w.v2
    for b in P
        primal[b], dual[b] = solver.del_w[b] - w.del_w_prev[b], solver.del_c[b] - w.del_c_prev[b]
        w.del_w_prev[b] = solver.del_w[b]
        w.del_c_prev[b] = solver.del_c[b]
    end
    regularize_diagonal!(get_kkt(solver), primal, dual, P)
    return
end

function _end_correction!(solver::AbstractMadNLPSolver, IC)
    for b in IC
        solver.del_w[b] != 0 && !solver._work.held[b] && (solver.del_w_last[b] = solver.del_w[b])
    end
    return IC
end

# The inertia `(num_pos, num_zero, num_neg)` of a factorization, as integers. (A function barrier:
# the linear solver, behind its barrier, is not inferred. Only the inertia passes through the
# dynamic call, not the work arrays of the solver, which it would copy to the heap.)
_inertia_ints((num_pos, num_zero, num_neg)) = (Int(num_pos), Int(num_zero), Int(num_neg))

# The inertia of the factorizations of the instances `P`, and whether it is correct (`inertia_ok`)
function _check_inertia!(solver::AbstractMadNLPSolver, P)
    ls = get_kkt(solver).linear_solver
    w = solver._work
    for b in P
        w.num_pos[b], w.num_zero[b], w.num_neg[b] = _inertia_ints(inertia(ls, b))::NTuple{3, Int}
        w.inertia_ok[b] = is_inertia_correct(column(get_kkt(solver), b), w.num_pos[b], w.num_zero[b], w.num_neg[b])
    end
    return
end

# The next matrix of the instances `P`, whose factorization has the wrong inertia or whose refinement
# failed. An instance that has none leaves `P` and `IC`: its correction failed.
function _perturb_kkt!(solver::AbstractMadNLPSolver{T}, P, IC) where {T}
    opt = get_opt(solver)
    w = solver._work
    del_c = solver.del_c
    # Before the Hessian is perturbed, the KKT system may refactorize its matrix with a larger shift
    # (SparseCondensedKKTSystem: a larger equality shift), which makes the condensed matrix better
    # conditioned. This follows a factorization of the wrong inertia, and with
    # equality_shift_retry_on_refinement also one of the right inertia on which the refinement failed.
    # The retried factorization is further from the unshifted system the refinement targets, so the
    # refinement contracts more slowly and gets equality_shift_retry_refinement times the steps.
    for b in P
        w.shifting[b] = w.shifting[b] && (!w.inertia_ok[b] || opt.equality_shift_retry_on_refinement) &&
            inertia_retry!(column(get_kkt(solver), b), solver.icnt[b].k, solver.inf_pr[b], opt.tol)
        w.max_iter_factor[b] = w.shifting[b] ? opt.equality_shift_retry_refinement : 1
        w.inertia_ok[b] = false
    end
    H = mask!(b -> !w.shifting[b], solver._masks.sub, P)
    any(H) && @debug(get_logger(solver), "Primal-dual perturbed.")
    for b in H
        kkt = column(get_kkt(solver), b)
        num_pos, num_zero, num_neg = w.num_pos[b], w.num_zero[b], w.num_neg[b]
        regularize_dual = should_regularize_dual(kkt, num_pos, num_zero, num_neg)
        # The dual block alone is singular when the primal block has its full positive inertia
        # and zero eigenvalues remain. A failed Cholesky-type factorization also reports zero
        # eigenvalues, but not with the primal inertia intact, so it takes the joint schedule.
        n_primal, n_dual = block_structure(kkt)
        dual_singular = num_zero != 0 && n_dual > 0 && num_pos == n_primal
        if dual_singular && regularize_dual && del_c[b] == zero(T)
            # Singular system (rank-deficient Jacobian): regularize the dual block only; do NOT
            # perturb the Hessian (matches Ipopt's separate delta_c path).
            del_c[b] = _dual_perturbation(solver, b)
        else
            # KKT systems that always want δ_c with a perturbation (condensed, Schur) keep it.
            regularize_dual && (del_c[b] = _dual_perturbation(solver, b))
            # Wrong inertia (Hessian), or delta_c alone was insufficient: advance the delta_w schedule.
            _increase_perturbation!(solver, b) || (drop!(H, b); drop!(P, b); drop!(IC, b))
        end
    end
    _regularize_kkt!(solver, H)
    return
end

function inertia_correction!(
        inertia_corrector::InertiaBased,
        solver::AbstractMadNLPSolver{T},
        M, waiting = 0,
    ) where {T}

    w = solver._work
    del_c, started_dw, solved = solver.del_c, w.started_dw, w.solved
    iterator = get_iterator(solver)

    @trace(get_logger(solver), "Inertia-based regularization started.")
    # The instances that start. The held ones go on.
    N = _start_correction!(solver, mask!(b -> !w.held[b], solver._masks.sub, M))
    for b in N
        w.inertia_ok[b] = solved[b] = false
        w.shifting[b] = true
        w.max_iter_factor[b] = 1
    end

    # Proactive dual regularization once the Jacobian is determined degenerate: apply delta_c from
    # the first factorization WITHOUT perturbing the Hessian (Ipopt IpPDPerturbationHandler).
    D = mask!(b -> inertia_corrector.jac_degenerate[b], solver._masks.ic_round, N)
    for b in D
        del_c[b] = _dual_perturbation(solver, b)
    end
    _regularize_kkt!(solver, D)

    IC = copy!(solver._masks.ic, M)
    foreach(b -> w.held[b] = false, IC)
    # The instances to factorize. The Newton steps are solved together, once the inertia of every
    # instance is correct: on a GPU, the refinement of a few may take about as long as that of all. An
    # instance whose refinement fails is factorized again. Each has the sequence of a solve of its own.
    P = mask!(b -> !w.inertia_ok[b], solver._masks.ic_round, IC)
    while true
        while any(P)
            factorize_wrapper!(solver, P)
            _check_inertia!(solver, P)
            _perturb_kkt!(solver, filter!(b -> !w.inertia_ok[b], P), IC)
        end
        S = mask!(b -> !solved[b], solver._masks.sub, IC)
        # If a factorization has failed, solve_refine_wrapper returns false.
        refined = solve_refine_wrapper!(
            get_d(solver), solver, get_p(solver), get__w4(solver), S; w.max_iter_factor, waiting,
        )
        for b in S
            solved[b] = refined[b] && !is_unfinished(iterator, b)
            solved[b] && (w.shifting[b] = false)
        end
        # δ_c alone must give an accurate solve; otherwise the joint schedule takes over
        accurate_solve!(solver, filter!(b -> solved[b] && del_c[b] != zero(T) && !started_dw[b], S))
        _perturb_kkt!(solver, mask!(b -> !solved[b] && !is_unfinished(iterator, b), P, IC), IC)
        count(b -> !solved[b], IC) <= waiting && break
    end
    for b in IC
        w.held[b] = !solved[b]
        w.held[b] && continue
        # The Jacobian counts as degenerate in this iteration when δ_c alone was enough.
        needed_dc = del_c[b] != zero(T) && !started_dw[b]

        # Update the Jacobian-degeneracy determination (Ipopt degen_iters_max = 3).
        if needed_dc
            inertia_corrector.degen_iters[b] += 1
            inertia_corrector.degen_iters[b] >= DEGEN_ITERS_MAX && (inertia_corrector.jac_degenerate[b] = true)
        else
            inertia_corrector.degen_iters[b] = 0
        end
    end
    return _end_correction!(solver, IC)
end

function inertia_correction!(
        inertia_corrector::InertiaFree,
        solver::AbstractMadNLPSolver{T},
        M, waiting = 0,
    ) where T
    opt = get_opt(solver)
    w = solver._work
    solved, curved = w.solved, w.flag
    IC = _start_correction!(solver, copy!(solver._masks.ic, M))

    @trace(get_logger(solver), "Inertia-free regularization started.")
    p0 = inertia_corrector.p0
    d0 = inertia_corrector.d0
    t = inertia_corrector.t
    n = primal(d0)
    wx= inertia_corrector.wx
    g = inertia_corrector.g

    set_g_ifr!(solver, g, IC)
    set_aug_rhs_ifr!(solver, get_kkt(solver), p0, IC)

    factorize_wrapper!(solver, IC)
    _inertia_free_solve!(solver, IC)

    curv_test!(curved, w, IC, t, n, g, get_kkt(solver), wx, opt.inertia_free_tol)
    P = mask!(b -> !curved[b] || !solved[b], solver._masks.ic_round, IC)
    while any(P)
        @debug(get_logger(solver),"Primal-dual perturbed.")
        for b in P
            _increase_perturbation!(solver, b) || (drop!(P, b); drop!(IC, b); continue)
            solver.del_c[b] = _dual_perturbation(solver, b)
        end
        _regularize_kkt!(solver, P)

        factorize_wrapper!(solver, P)
        _inertia_free_solve!(solver, P)

        curv_test!(curved, w, P, t, n, g, get_kkt(solver), wx, opt.inertia_free_tol)
        filter!(b -> !curved[b] || !solved[b], P)
    end

    return _end_correction!(solver, IC)
end

# The solves of the inertia-free correction: the direction `d0` of the constraints, then, where it
# succeeded, the Newton step (`solved`); and `t = dx - n` with `n` the primal part of `d0`
function _inertia_free_solve!(solver::AbstractMadNLPSolver{T}, N) where {T}
    inertia_corrector = get_inertia_corrector(solver)
    w = solver._work
    d0, p0, t = inertia_corrector.d0, inertia_corrector.p0, inertia_corrector.t
    solved0 = solve_refine_wrapper!(d0, solver, p0, get__w3(solver), N)
    for b in N
        w.solved[b] = solved0[b]
    end
    S = mask!(b -> w.solved[b], solver._masks.sub, N)
    solved = solve_refine_wrapper!(get_d(solver), solver, get_p(solver), get__w4(solver), S)
    for b in S
        w.solved[b] = solved[b]
    end
    foreach_column(copyto!, N, t, primal(get_d(solver)))
    foreach_column(axpy!, N, -one(T), primal(d0), t)
    return
end

function inertia_correction!(
        inertia_corrector::InertiaIgnore,
        solver::AbstractMadNLPSolver{T},
        M, waiting = 0,
    ) where T

    solved = solver._work.solved
    IC = _start_correction!(solver, copy!(solver._masks.ic, M))

    @trace(get_logger(solver),"Inertia-based regularization started.")

    factorize_wrapper!(solver, IC)

    _solve_step!(solver, IC)
    P = mask!(b -> !solved[b], solver._masks.ic_round, IC)
    while any(P)
        @debug(get_logger(solver),"Primal-dual perturbed.")
        for b in P
            _increase_perturbation!(solver, b) || (drop!(P, b); drop!(IC, b); continue)
            solver.del_c[b] = _dual_perturbation(solver, b)
        end
        _regularize_kkt!(solver, P)

        factorize_wrapper!(solver, P)
        _solve_step!(solver, P)
        filter!(b -> !solved[b], P)
    end
    return _end_correction!(solver, IC)
end

function _solve_step!(solver::AbstractMadNLPSolver, N)
    solved = solve_refine_wrapper!(get_d(solver), solver, get_p(solver), get__w4(solver), N)
    for b in N
        solver._work.solved[b] = solved[b]
    end
    return
end

# The curvature tests, into `curved`, with the scratch values `w`
function curv_test!(curved, w, M, t, n, g, kkt, wx, inertia_free_tol)
    mul_hess_blk!(wx, kkt, t, M)
    wx_t, wx_n, g_n, t_t = w.v1, w.v2, w.v3, w.v4
    colmaps!(M, (wx_t, dot, wx, t), (wx_n, dot, wx, n), (g_n, dot, g, n), (t_t, dot, t, t))
    for b in M
        curved[b] = wx_t[b] + max(wx_n[b] - g_n[b], 0) - inertia_free_tol * t_t[b] >= 0
    end
    return curved
end
