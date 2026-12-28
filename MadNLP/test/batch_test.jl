# Batches of several instances: the iterations of each instance, read by the intermediate callback, and
# its result are those of the solve of its model alone, bit for bit, whatever the other instances do:
# another phase in the same sweep, second-order corrections, the watchdog, feasibility rescues,
# failing evaluations and factorizations, more or fewer iterations.

import SparseArrays

# The state of an instance at each call of the intermediate callback
struct TraceCallback <: MadNLP.AbstractUserCallback
    traces::Vector{Vector{Any}}
end
function (cb::TraceCallback)(s::MadNLP.AbstractMadNLPSolver, mode)
    push!(
        cb.traces[MadNLP.instance_index(s)], (
            nameof(typeof(mode)), s.cnt.k, s.cnt.l, s.cnt.t, s.cnt.ir, s.obj_val, s.inf_pr, s.inf_du, s.inf_compl,
            s.mu, s.alpha, s.alpha_z, s.del_w, s.del_c, s.ftype, copy(MadNLP.full(s.x)), copy(s.y),
            copy(MadNLP.full(s.zl)), copy(MadNLP.full(s.zu)), copy(s.c),
        ),
    )
    return true
end

# The result of an instance: its statistics and its counters, without the timings
outcome(s::MadNLP.AbstractMadNLPSolver) = outcome(MadNLP.update!(MadNLP.MadNLPExecutionStats(s), s))
function outcome(stats::MadNLP.MadNLPExecutionStats)
    c = stats.counters
    return (
        stats.status, stats.iter, stats.objective, stats.solution, stats.constraints, stats.multipliers,
        stats.multipliers_L, stats.multipliers_U, stats.dual_feas, stats.primal_feas,
        (
            c.k, c.t, c.obj_cnt, c.obj_grad_cnt, c.con_cnt, c.con_jac_cnt, c.lag_hess_cnt, c.factorization_cnt,
            c.backsolve_cnt, c.kkt_mul_cnt, c.restoration_cnt, c.acceptable_cnt,
        ),
    )
end

# The `WrappedSolver` of instance `b`, under ShiftedPreset behind its shifts
function wrapped(solver, b)
    ls = MadNLP.column(solver.kkt.linear_solver, b).wrapped
    return ls isa MadNLPTests.WrappedSolver ? ls : ls.inner
end

# Solve each model alone and the models as a batch, with `max_running` from a queue; return the batch
# solver, whether the trace and the result of each instance are those of its model alone (`isequal`), the
# traces, and the results. The models are behind a `ModelBarrier`, so that the solvers of all families have
# one type for each preset. With `linear_solver = WrappedSolver`, `shapes[k]` changes the solutions of the
# linear solver of model `k`. `solve!` solves the batch.
function fidelity(models; max_running = nothing, shapes = nothing, solve! = MadNLP.solve!, options...)
    singles = map(eachindex(models)) do b
        reset_evals!(models[b])
        cb = TraceCallback([Any[]])
        solver = MadNLP.MadNLPSolver(MadNLP.ModelBarrier(models[b]); print_level = MadNLP.ERROR, rethrow_error = false, intermediate_callback = cb, options...)
        shapes === nothing || (wrapped(solver, 1).shape = shapes[b])
        (only(cb.traces), outcome(MadNLP.solve!(solver)))
    end
    foreach(reset_evals!, models)
    cb = TraceCallback([Any[] for _ in models])
    batch = MadNLP.MadNLPSolver(map(MadNLP.ModelBarrier, models); max_running, print_level = MadNLP.ERROR, rethrow_error = false, intermediate_callback = cb, options...)
    shapes === nothing || foreach(b -> wrapped(batch, b).shape = x -> shapes[batch.instance_index[b]](x), 1:MadNLP.nbatch(batch))
    results = solve!(batch)
    same = [isequal(cb.traces[k], singles[k][1]) && isequal(outcome(results[k]), singles[k][2]) for k in eachindex(models)]
    return batch, same, first.(singles), results
end

# Nonconvex: the inertia correction perturbs the Hessian
function nonconvex_model(x0)
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x[i = 1:2], start = x0[i])
    MadNLPTests.@constraint(m, x[1]^2 + x[2]^2 <= 2.0)
    MadNLPTests.@objective(m, Min, -x[1]^2 - 2 * x[2]^2 + x[1])
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

# The branches of the line search: accepted steps, rejected full steps, a trial point that is
# not finite (log of a negative x3), tiny steps (from the solution), and a line search that
# fails (c = 3: the restoration phase)
function line_search_model(c, x0)
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x[i = 1:4], start = x0[i])
    MadNLPTests.@constraint(m, x[1] - x[2] == 0)
    MadNLPTests.@constraint(m, x[4] <= 1)
    MadNLPTests.@constraint(m, x[4] >= c)
    MadNLPTests.@objective(m, Min, sqrt(1 + x[1]^2) + sqrt(1 + x[2]^2) + x[3] - log(x[3]) + 0.5 * x[4]^2)
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end
const LINE_SEARCH_CASES = (
    (-1.0, [0.5, 0.50005, 1.0, 0.0]), (-1.0, [1.2, 1.20005, 1.0, 0.0]), (-1.0, [2.0, 2.00005, 1.0, 0.0]),
    (-1.0, [3.0, 3.00005, 1.0, 0.0]), (-1.0, [3.0, 3.0, 1.0, 0.0]), (-1.0, [0.5, 0.50005, 3.0, 0.0]),
    (-1.0, [0.0, 0.0, 1.0, 0.0]), (3.0, [0.5, 0.50005, 1.0, 0.0]), (-1.0, [0.6, 0.60005, 1.0, 0.0]),
)

# A model whose evaluations fail. `throws` holds the evaluations that throw `exception` (`:obj`, `:grad`, `:cons`,
# `:jac`, `:hess`, `:jtprod`), each from its given count on; `nans` those with a value that is not a
# number: the objective, the constraints and the Jacobian at the given count, the Hessian from it on.
struct FailingModel{T, M <: NLPModels.AbstractNLPModel{T, Vector{T}}} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    inner::M
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
    throws::Dict{Symbol, Int}
    nans::Dict{Symbol, Int}
    evals::Dict{Symbol, Int}
    exception::Exception
end
FailingModel(inner; throws = (;), nans = (;), exception = ErrorException("this evaluation of the model is not available")) =
    FailingModel(inner, inner.meta, NLPModels.Counters(), Dict{Symbol, Int}(pairs(throws)), Dict{Symbol, Int}(pairs(nans)), Dict{Symbol, Int}(), exception)
# the counts of the evaluations of a model, from zero for each solve
reset_evals!(m) = nothing
reset_evals!(m::FailingModel) = empty!(m.evals)
# the count of an evaluation, which throws or not, and its result
function evaluate(f, m::FailingModel, name)
    k = m.evals[name] = get(m.evals, name, 0) + 1
    k >= get(m.throws, name, typemax(Int)) && throw(m.exception)
    y = f()
    nan = get(m.nans, name, 0)
    (k == nan || name === :hess && 0 < nan < k) || return y
    y isa Number && return oftype(y, NaN)
    y[1] = NaN
    return y
end
NLPModels.obj(m::FailingModel, x::AbstractVector) = evaluate(() -> NLPModels.obj(m.inner, x), m, :obj)
NLPModels.grad!(m::FailingModel, x::AbstractVector, g::AbstractVector) = evaluate(() -> NLPModels.grad!(m.inner, x, g), m, :grad)
NLPModels.cons!(m::FailingModel, x::AbstractVector, c::AbstractVector) = evaluate(() -> NLPModels.cons!(m.inner, x, c), m, :cons)
NLPModels.jac_structure!(m::FailingModel, I::AbstractVector{T}, J::AbstractVector{T}) where {T} = NLPModels.jac_structure!(m.inner, I, J)
NLPModels.jac_coord!(m::FailingModel, x::AbstractVector, J::AbstractVector) = evaluate(() -> NLPModels.jac_coord!(m.inner, x, J), m, :jac)
NLPModels.jtprod!(m::FailingModel, x::AbstractVector, y::AbstractVector, v::AbstractVector) =
    evaluate(() -> NLPModels.jtprod!(m.inner, x, y, v), m, :jtprod)
NLPModels.hess_structure!(m::FailingModel, I::AbstractVector{T}, J::AbstractVector{T}) where {T} = NLPModels.hess_structure!(m.inner, I, J)
NLPModels.hess_coord!(m::FailingModel{T}, x, y, H::AbstractVector; obj_weight = one(T)) where {T} =
    evaluate(() -> NLPModels.hess_coord!(m.inner, x, y, H; obj_weight), m, :hess)

const PRESETS = ((;), (; preset = MadNLP.CondensedPreset), (; preset = MadNLP.ShiftedPreset))
const FAMILIES = (
    "different finishing sweeps" => () -> [MadNLPTests.HS15Model(; x0, dense = false) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0], [3.0, -1.0])],
    "soft restoration and robust phase beside regular iterations" => MadNLPTests.restoration_models,
    "infeasible instances: robust phase and feasibility rescue" => MadNLPTests.disk_models,
    "second-order corrections" => MadNLPTests.maratos_models,
    "inertia correction" => () -> [nonconvex_model(x0) for x0 in ([0.1, 0.1], [0.5, -0.3], [-0.2, 0.4], [1.2, 0.1])],
    "fixed variable, maximization" => MadNLPTests.fixed_max_models,
    "line search branches" => () -> [line_search_model(c, x0) for (c, x0) in LINE_SEARCH_CASES],
)

# The modes of the calls of the intermediate callback in the traces of the instances, and the
# types of their steps
modes(traces) = Set(t[1] for trace in traces for t in trace)
ftypes(traces) = Set(t[15] for trace in traces for t in trace)
statuses(batch) = [MadNLP.instance(batch, b).status for b in 1:MadNLP.nbatch(batch)]

@testset "Batches of several instances follow their single solves" begin
    # what the instances go through, under the default options
    events = Dict(
        "different finishing sweeps" => (batch, traces) -> length(unique(length.(traces))) > 1,
        "soft restoration and robust phase beside regular iterations" =>
            (batch, traces) -> :UserCallbackRobust in modes(traces) && any(t -> modes([t]) == Set([:UserCallbackRegular]), traces),
        "infeasible instances: robust phase and feasibility rescue" =>
            (batch, traces) -> issubset((:UserCallbackRestore, :UserCallbackRobust), modes(traces)) &&
            MadNLP.INFEASIBLE_PROBLEM_DETECTED in statuses(batch) && "w" in ftypes(traces),
        "second-order corrections" => (batch, traces) -> issubset(("F", "H"), ftypes(traces)),
        "line search branches" => (batch, traces) -> any(t -> ftypes([t]) == Set([" "]), traces),
    )
    for (name, family) in FAMILIES, options in PRESETS
        @testset "$name $options" begin
            batch, same, traces = fidelity(family(); options...)
            @test all(same)
            isempty(options) && haskey(events, name) && @test events[name](batch, traces)
        end
    end
    @testset "watchdog at every line search $options" for options in PRESETS
        batch, same, traces = fidelity([line_search_model(c, x0) for (c, x0) in LINE_SEARCH_CASES]; watchdog_shortened_iter_trigger = 0, options...)
        @test all(same)
        @test "w" in ftypes(traces)
    end
    @testset "barrier rule $(nameof(typeof(barrier)))" for barrier in (MadNLP.QualityFunctionUpdate(), MadNLP.LOQOUpdate())
        for family in (last(FAMILIES[1]), last(FAMILIES[3]), last(FAMILIES[7]))
            batch, same, _ = fidelity(family(); barrier)
            @test all(same)
        end
    end
    @testset "$kkt_system" for kkt_system in (MadNLP.SparseUnreducedKKTSystem, MadNLP.ScaledSparseKKTSystem)
        batch, same, _ = fidelity(last(FAMILIES[3])(); kkt_system)
        @test all(same)
    end
    @testset "$name" for (name, options) in (
            "inertia-free correction" => (; inertia_correction_method = MadNLP.InertiaFree),
            "no inertia" => (; inertia_correction_method = MadNLP.InertiaIgnore),
            "Gauss-Newton rescue" => (; feasibility_fallback_method = :gauss_newton),
        )
        for family in (last(FAMILIES[2]), last(FAMILIES[3]), last(FAMILIES[5]))
            batch, same, _ = fidelity(family(); options...)
            @test all(same)
        end
    end
end

# Under a loose `tol`, an instance meets the tolerance of the scaled problem before those of the unscaled
# one, above all where the scaling of the first constraint is small. Each instance ends by its own test:
# it follows the iterates that it has without the unscaled tolerances, and some instances go on.
@testset "The unscaled tolerances of each instance $options" for options in PRESETS
    scaled_only = (; dual_inf_tol = Inf, constr_viol_tol = Inf, compl_inf_tol = Inf)
    for models in (MadNLPTests.restoration_models([1.0, 1.0e6, 1.0e6, 1.0e6]), MadNLPTests.disk_models([1.0e6, 1.0, 1.0e6, 1.0]))
        batch, same, traces = fidelity(models; tol = 1.0e-2, max_iter = 300, options...)
        @test all(same)
        _, same, scaled_traces = fidelity(models; tol = 1.0e-2, max_iter = 300, scaled_only..., options...)
        @test all(same)
        @test all(b -> isequal(first(traces[b], length(scaled_traces[b])), scaled_traces[b]), eachindex(models))
        goes_on = length.(traces) .> length.(scaled_traces)
        @test any(goes_on) && !all(goes_on)
    end
    # the violation alone: it is divided by the scaling of the constraints of its own instance
    models = MadNLPTests.restoration_models([1.0, 1.0e6, 1.0e6, 1.0e6])
    _, same, _ = fidelity(models; tol = 1.0e-2, max_iter = 300, scaled_only..., constr_viol_tol = 1.0e-4, options...)
    @test all(same)
    # each instance counts its own iterations at the acceptable level
    batch, same, _ = fidelity(
        MadNLPTests.disk_models([1.0e6, 1.0, 1.0, 1.0])[[1, 3, 1]];
        tol = 1.0e-13, acceptable_tol = 1.0e-2, acceptable_iter = 3, max_iter = 300, options...
    )
    @test all(same)
    @test MadNLP.SOLVED_TO_ACCEPTABLE_LEVEL in statuses(batch)
end

# The instance of each call of the intermediate callback in a feasibility rescue
struct RescueCallback <: MadNLP.AbstractUserCallback
    calls::Vector{Int}
end
function (cb::RescueCallback)(s::MadNLP.AbstractMadNLPSolver, mode)
    s.rescue == MadNLP.REGULAR || push!(cb.calls, MadNLP.instance_index(s))
    return true
end

@testset "A feasibility rescue does not hold the other instances" begin
    models = MadNLPTests.disk_models()[[1, 2, 4]]
    cb = RescueCallback(Int[])
    solver = MadNLP.MadNLPSolver(models; print_level = MadNLP.ERROR, intermediate_callback = cb)
    MadNLP.initialize!(solver)
    in_phase() = [solver.status[b] >= MadNLP.REGULAR && solver.rescue[b] == MadNLP.REGULAR for b in 1:3]
    beside = 0 # iterations of the rescue of instance 2 in sweeps that take instance 3 further in a phase
    while any(b -> MadNLP.MadNLPCore.is_running(solver, b), 1:3)
        empty!(cb.calls)
        before = in_phase()
        MadNLP.sweep!(solver)
        # the iterations of a rescue in a sweep that another instance waits for
        if any(before .& in_phase())
            @test all(b -> count(==(b), cb.calls) <= MadNLP.MadNLPCore.MAX_RESCUE_ROUNDS, 1:3)
            beside += count(==(2), cb.calls)
        end
    end
    @test beside > MadNLP.MadNLPCore.MAX_RESCUE_ROUNDS
end

# Slow refinements: the linear solver of some instances is inexact, and a run of GMRES has 2 steps, so that
# these instances need several runs for a step, or another factorization after a refinement that fails.
@testset "The further solves of a few instances wait for the next sweep" begin
    options = (; preset = MadNLP.ShiftedPreset, linear_solver = MadNLPTests.WrappedSolver, krylov_max_iter = 2)
    inexact(x) = (x .*= 1 .+ 0.3 .* sin.(1:length(x)))
    families = (
        "restoration" => repeat(MadNLPTests.restoration_models(), 3),
        "infeasible instances" => repeat(MadNLPTests.disk_models(), 3),
        "inertia correction" => [nonconvex_model(x0) for x0 in ([0.1, 0.1], [0.5, -0.3], [-0.2, 0.4], [1.2, 0.1], [0.3, 0.3], [-1.0, 0.2], [0.7, 0.7], [0.0, -0.4])],
        "line search branches" => [line_search_model(c, x0) for (c, x0) in LINE_SEARCH_CASES],
    )
    @testset "each instance as alone, in any order and batch: $name" for (name, models) in families
        B = length(models)
        shapes = [b % 3 == 2 ? inexact : identity for b in 1:B]
        for order in (1:B, B:-1:1, [2:2:B; 1:2:B], 2:7), krylov_max_cycles in (5, 20)
            batch, same, _ = fidelity(models[order]; shapes = shapes[order], krylov_max_cycles, options...)
            @test all(same)
        end
    end

    # 8 instances, the third one slow
    models = [line_search_model(-1.0, [a, a, 1.0, 0.0]) for a in range(0.5, 2.0; length = 8)]
    others = [1:2; 4:8]
    function slow_solver(; kwargs...)
        solver = MadNLP.MadNLPSolver(models; print_level = MadNLP.ERROR, krylov_max_cycles = 20, options..., kwargs...)
        wrapped(solver, 3).shape = inexact
        MadNLP.initialize!(solver)
        return solver
    end
    function sweep_while!(f, solver)
        while f(solver)
            MadNLP.sweep!(solver)
        end
        return solver
    end
    solver_with_held() = sweep_while!(solver -> !solver._work.held[3], slow_solver())
    finish!(solver) = sweep_while!(solver -> any(b -> MadNLP.MadNLPCore.is_running(solver, b), 1:8), solver)
    # further runs of GMRES (at most 20), or further factorizations after refinements of one run that fail
    @testset "the others do not wait, krylov_max_cycles = $krylov_max_cycles" for krylov_max_cycles in (20, 1)
        cb = TraceCallback([Any[] for _ in models])
        solver = slow_solver(; krylov_max_cycles, intermediate_callback = cb)
        counts() = [[wrapped(solver, b).solves for b in 1:8] [solver.icnt[b].factorization_cnt for b in 1:8]]
        held = 0
        while true
            calls, before = length.(cb.traces), counts()
            MadNLP.sweep!(solver)
            all(b -> MadNLP.MadNLPCore.is_running(solver, b), others) || break
            # a sweep takes every other instance an iteration further, with at most one run of GMRES
            # (3 solves) and no factorization that serves the slow one only
            @test all(b -> length(cb.traces[b]) == calls[b] + 1, others)
            solves, factorizations = eachcol(counts() - before)
            @test solves[3] <= maximum(solves[others]) + 3
            @test factorizations[3] <= maximum(factorizations[others])
            held += solver._work.held[3]
        end
        @test held > 4
    end
    @testset "limits, exceptions and the next solve of an instance that waits" begin
        solver = solver_with_held()
        k = [solver.icnt[b].k for b in 1:8]
        solver.opt.max_wall_time = 0.0
        finish!(solver)
        @test all(==(MadNLP.MAXIMUM_WALLTIME_EXCEEDED), statuses(solver))
        @test [solver.icnt[b].k for b in 1:8] == k .+ (1:8 .== 3) # it ends its iteration

        solver = solver_with_held()
        wrapped(solver, 3).shape = _ -> throw(MadNLP.MadCore.SolveException())
        MadNLP.sweep!(solver)
        @test statuses(solver) == [b == 3 ? MadNLP.ERROR_IN_STEP_COMPUTATION : MadNLP.REGULAR for b in 1:8]
        finish!(solver)
        @test all(==(MadNLP.SOLVE_SUCCEEDED), statuses(solver)[others])

        solver = solver_with_held()
        wrapped(solver, 3).shape = identity
        results = MadNLP.solve!(solver)
        @test all(r -> r.status == MadNLP.SOLVE_SUCCEEDED, results)
        @test !any(solver._work.held)

        # the measure of the termination test of an instance that waits, which writes into a work vector
        solvers = [solver_with_held() for _ in 1:2]
        MadNLP.get_inf_pr_orig(MadNLP.instance(solvers[1], 3))
        @test isequal(outcome.(MadNLP.instance.(finish!.(solvers), 3))...)

        # a larger equality shift that waits for its factorization is not one of the next solve
        solver = MadNLP.MadNLPSolver(
            repeat(MadNLPTests.restoration_models()[2:3], 4); print_level = MadNLP.ERROR,
            preset = MadNLP.CondensedPreset, linear_solver = MadNLPTests.WrappedSolver, equality_shift_retry_on_refinement = true,
        )
        wrapped(solver, 3).shape = x -> (x .*= 1 .+ 0.9 .* sin.(1:length(x)))
        MadNLP.initialize!(solver)
        shift = MadNLP.column(solver.kkt, 3).eq_shift
        sweep_while!(solver -> !(solver._work.held[3] && shift.override > 0), solver)
        MadNLP.MadNLPCore.reinitialize!(solver)
        @test shift.override == 0
    end
end

@testset "Failures of instances of a batch" begin
    # the disk models of these data, the second one with the failures `options`
    failing(; options...) = [
        FailingModel(MadNLPTests.disk_model(1.0, [0.5, 0.5])), FailingModel(MadNLPTests.disk_model(1.0, [0.2, -0.3]); options...),
        FailingModel(MadNLPTests.disk_model(1.2, [0.2, -0.3])),
    ]
    @testset "$name fails at the first point $options" for options in PRESETS, (name, failure, status) in (
                ("the objective", (; nans = (; obj = 1)), MadNLP.INVALID_NUMBER_OBJECTIVE),
                ((string(f), (; throws = (; f => 1)), MadNLP.INTERNAL_ERROR) for f in (:obj, :grad, :cons, :jac, :hess))...,
            )
        batch, same, _ = fidelity(failing(; failure...); options...)
        @test all(same)
        @test statuses(batch) == [MadNLP.SOLVE_SUCCEEDED, status, MadNLP.SOLVE_SUCCEEDED]
        @test name != "the objective" || iszero(batch.obj_val[2])
    end
    @testset "failing evaluations $options" for options in PRESETS
        models = [
            FailingModel(MadNLPTests.disk_model(1.0, [0.5, 0.5]); nans = (; cons = 3)),
            FailingModel(MadNLPTests.disk_model(1.0, [0.2, -0.3]); throws = (; hess = 4)),
            FailingModel(MadNLPTests.disk_model(1.2, [0.2, -0.3]); nans = (; hess = 3)),
            FailingModel(MadNLPTests.disk_model(3.0, [1.0, 1.0])),
        ]
        batch, same, _ = fidelity(models; options...)
        @test all(same)
        @test statuses(batch)[2] == MadNLP.INTERNAL_ERROR
    end
    @testset "failing factorizations $options" for options in ((;), (; preset = MadNLP.ShiftedPreset))
        models = [
            FailingModel(MadNLPTests.disk_model(1.0, [0.5, 0.5])),
            FailingModel(MadNLPTests.disk_model(1.0, [0.2, -0.3]); nans = (; hess = 4)),
            FailingModel(MadNLPTests.disk_model(3.0, [1.0, 1.0])),
        ]
        batch, same, _ = fidelity(models; linear_solver = MadNLPTests.WrappedSolver, options...)
        @test all(same)
        @test statuses(batch)[2] == MadNLP.ERROR_IN_STEP_COMPUTATION
        @test statuses(batch)[1] == MadNLP.SOLVE_SUCCEEDED
    end
    # the multipliers of the fixed variables take evaluations of the gradient and of `jtprod!` at the end
    @testset "$f fails with fixed variables" for f in (:grad, :jtprod)
        models = MadNLPTests.fixed_max_models()
        singles = [madnlp(model; print_level = MadNLP.ERROR) for model in models]
        failing = [FailingModel(model; throws = b == 2 ? (; f => f === :grad ? 5 : 1) : (;)) for (b, model) in enumerate(models)]
        results = madnlp(failing; print_level = MadNLP.ERROR)
        @test results[2].status == (f === :grad ? MadNLP.INTERNAL_ERROR : MadNLP.SOLVE_SUCCEEDED)
        @test results[2].multipliers_L[2] == results[2].multipliers_U[2] == 0
        @test f === :grad || results[2].solution == singles[2].solution
        for b in (1, 3), field in (:status, :iter, :solution, :multipliers_L, :multipliers_U)
            @test getfield(results[b], field) == getfield(singles[b], field)
        end
    end
end

@testset "The KKT system of a batch of several instances" begin
    models = [MadNLPTests.HS15Model(; x0, dense = false) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])]
    for options in ((;), (; preset = MadNLP.CondensedPreset))
        solver = MadNLP.MadNLPSolver(MadNLP.BatchedModels(models); print_level = MadNLP.ERROR, options...)
        kkt = solver.kkt
        @test MadNLP.nbatch(kkt) == 3
        cols = [MadNLP.column(kkt, b) for b in 1:3]
        # each instance has a KKT system of the type of a single solve, with its own linear solver
        single = MadNLP.MadNLPSolver(models[1]; print_level = MadNLP.ERROR, options...).kkt
        @test all(c -> typeof(c) == typeof(MadNLP.column(single, 1)), cols)
        @test allunique(c.linear_solver for c in cols) && all(b -> MadNLP.column(kkt.linear_solver, b) === cols[b].linear_solver, 1:3)
        # over column b of the values of the batch, a part of an array a part of its column
        cols[2].pr_diag[1] = 5.0
        @test kkt.pr_diag[1, 2] == 5.0 && kkt.pr_diag[1, 1] != 5.0
        if kkt isa MadNLP.SparseKKTSystem
            @test all(c -> pointer(c.pr_diag) == pointer(c.aug_raw.V), cols)
        end
        # the values of the matrix of each instance are a column of those of the batch
        V = SparseArrays.nonzeros(kkt.aug_com)
        @test all(b -> pointer(SparseArrays.nonzeros(cols[b].aug_com)) == pointer(view(V, :, b)), 1:3)
        @test !hasproperty(kkt, :eq_shift) || cols[1].eq_shift !== cols[2].eq_shift
    end
end

# Two results are the same, but for their options and counters
function same_results(a::MadNLP.MadNLPExecutionStats, b::MadNLP.MadNLPExecutionStats)
    fields = (:status, :solution, :objective, :constraints, :dual_feas, :primal_feas, :multipliers, :multipliers_L, :multipliers_U, :iter)
    return all(f -> isequal(getfield(a, f), getfield(b, f)), fields)
end
# and their counts, the counters without the state of the timers
function same_stats(a::MadNLP.MadNLPExecutionStats, b::MadNLP.MadNLPExecutionStats)
    counts = filter(f -> fieldtype(MadNLP.MadNLPCounters, f) == Int && f !== :region_depth, fieldnames(MadNLP.MadNLPCounters))
    return same_results(a, b) && all(f -> getfield(a.counters, f) == getfield(b.counters, f), counts)
end

@testset "A second solve of a solver" begin
    solver_of(models; options...) = MadNLP.MadNLPSolver(models; print_level = MadNLP.ERROR, rethrow_error = false, options...)
    second_solve(models; options...) = (solver = solver_of(models; options...); MadNLP.solve!(solver); MadNLP.solve!(solver))
    @testset "$family $options" for options in PRESETS, family in (:disk_models, :restoration_models, :fixed_max_models)
        models = getfield(MadNLPTests, family)()
        singles = [second_solve(model; options...) for model in models]
        @test all(r -> r.status in (MadNLP.SOLVE_SUCCEEDED, MadNLP.INFEASIBLE_PROBLEM_DETECTED), singles)
        @test all(same_stats.(second_solve(models; options...), singles))
        @test all(same_stats.(second_solve(MadNLPTests.StackedModels(models); options...), singles))
    end
    # HS15 from a point outside its bounds, where a second solve starts and these KKT systems take
    # the square root of a negative number
    @testset "$kkt_system" for kkt_system in (MadNLP.SparseUnreducedKKTSystem, MadNLP.ScaledSparseKKTSystem)
        models = [MadNLPTests.HS15Model(; x0, dense = false) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.3, 3.0])]
        results = second_solve(models; kkt_system)
        @test all(same_stats.(results, [second_solve(model; kkt_system) for model in models]))
        @test [r.status for r in results] == [MadNLP.INTERNAL_ERROR, MadNLP.SOLVE_SUCCEEDED, MadNLP.SOLVE_SUCCEEDED]
    end
    # the exception of a solve is that of its solve: the barrier update of ShiftedPreset starts the next
    # solve with the last factorization
    @testset "after an exception of the linear solver of instance 2" begin
        function solves(models, b)
            solver = solver_of(models; preset = MadNLP.ShiftedPreset, linear_solver = MadNLPTests.WrappedSolver)
            wrapped(solver, b).shape = _ -> throw(MadNLP.MadCore.SolveException())
            first_results = deepcopy(MadNLP.solve!(solver))
            wrapped(solver, b).shape = identity
            return first_results, MadNLP.solve!(solver)
        end
        models = MadNLPTests.disk_models()[[1, 3, 1]]
        (first_batch, second_batch), (first_single, second_single) = solves(models, 2), solves(models[2], 1)
        @test first_batch[2].status == first_single.status == MadNLP.ERROR_IN_STEP_COMPUTATION
        @test second_batch[2].status == second_single.status == MadNLP.SOLVE_SUCCEEDED
        @test same_results(second_batch[2], second_single)
    end
end

# The lines of the log of the solve of `models` but the first one, which has the versions, with the
# digits of the decimal numbers masked, since they depend on the platform and on the run
function masked_log(models; options...)
    path = tempname()
    madnlp(models; print_level = MadNLP.ERROR, output_file = path, options...)
    return [replace(line, r"\d+\.\d+(e[-+]\d+)?" => m -> replace(m, r"\d" => "#")) for line in readlines(path)[2:end]]
end

# A linear solver of all instances, as a package may bring it (`factorizes_batches`), with public names
# only: here an LDLᵀ factorization of each matrix behind the methods of the interface, which are counted.
struct TogetherSolver{T} <: MadNLP.AbstractLinearSolver{T}
    A::MadNLP.BatchCSC{T}
    matrices::Vector{SparseArrays.SparseMatrixCSC{T, Int32}} # the matrix of each instance, with a copy of its values
    members::Vector{MadNLP.AbstractLinearSolver{T}}
    calls::Vector{Tuple{Symbol, Int}} # the instances of each factorization and of each solve
end
MadNLP.default_options(::Type{TogetherSolver}) = MadNLP.default_options(LDLSolver)
MadNLP.input_type(::Type{TogetherSolver}) = :csc
MadNLP.is_supported(::Type{TogetherSolver}, ::Type{Float64}) = true
MadNLP.factorizes_batches(::Type{TogetherSolver}, opt) = true
function MadNLP.create_linear_solver(::Type{TogetherSolver}, A::MadNLP.BatchCSC{T}; kwargs...) where {T}
    matrices = [
        SparseArrays.SparseMatrixCSC{T, Int32}(size(A)..., SparseArrays.getcolptr(A), SparseArrays.rowvals(A), zeros(T, SparseArrays.nnz(A)))
            for _ in 1:MadNLP.nbatch(A)
    ]
    return TogetherSolver{T}(A, matrices, [MadNLP.create_linear_solver(LDLSolver, matrix; kwargs...) for matrix in matrices], Tuple{Symbol, Int}[])
end
MadNLP.nbatch(ls::TogetherSolver) = length(ls.members)
function MadNLP.factorize!(ls::TogetherSolver, M)
    push!(ls.calls, (:factorize, length(M)))
    for b in M
        copyto!(SparseArrays.nonzeros(ls.matrices[b]), view(SparseArrays.nonzeros(ls.A), :, b))
        MadNLP.factorize!(ls.members[b])
    end
    return ls
end
function MadNLP.solve!(ls::TogetherSolver, X, M)
    push!(ls.calls, (:solve, length(M)))
    for b in M
        X[:, b] = MadNLP.solve_linear_system!(ls.members[b], X[:, b])
    end
    return X
end
MadNLP.is_factorized(ls::TogetherSolver, b) = MadNLP.is_factorized(ls.members[b])
MadNLP.inertia(ls::TogetherSolver, b) = MadNLP.inertia(ls.members[b])
MadNLP.improve!(::TogetherSolver, b) = false
MadNLP.is_inertia(ls::TogetherSolver) = MadNLP.is_inertia(ls.members[1])
MadNLP.introduce(::TogetherSolver) = "LDL, all instances together"

@testset "The interface for batches" begin
    models = MadNLPTests.disk_models()[1:3]
    singles = [madnlp(model; print_level = MadNLP.ERROR) for model in models]
    @testset "a vector of $n models" for n in (3, 1)
        results = madnlp(models[1:n]; print_level = MadNLP.ERROR)
        @test results isa Vector{<:MadNLP.MadNLPExecutionStats}
        @test length(results) == n && all(same_stats.(results, singles[1:n]))
        # each instance ends with its status
        @test [r.status for r in results] == [MadNLP.SOLVE_SUCCEEDED, MadNLP.INFEASIBLE_PROBLEM_DETECTED, MadNLP.SOLVE_SUCCEEDED][1:n]
        solver = MadNLP.MadNLPSolver(models[1:n]; print_level = MadNLP.ERROR)
        @test MadNLP.nbatch(solver) == n
        @test all(same_stats.(MadNLP.solve!(solver), results))
        @test MadNLP.get_obj_val(MadNLP.instance(solver, n)) == MadNLP.instance(solver, n).obj_val == solver.obj_val[n]
    end
    @testset "a linear solver of all instances, $options" for options in (
            (;), (; primal_shift = 1.0e-9, dual_shift = 1.0e-9), (; preset = MadNLP.ShiftedPreset),
            ((; kkt_scaler) for kkt_scaler in (MadNLP.JacobiScaler(), MadNLP.MaxNormScaler(), MadNLP.RuizScaler()))...,
        )
        # each instance as with a linear solver of its own, bit for bit
        options = (; print_level = MadNLP.ERROR, kkt_system = MadNLP.SparseKKTSystem, options...)
        nonconvex = [nonconvex_model(x0) for x0 in ([0.5, 0.5], [-1.0, 0.3], [1.2, -0.4])]
        solver = MadNLPSolver(nonconvex; linear_solver = TogetherSolver, options...)
        results = MadNLP.solve!(solver)
        @test all(r -> r.status == MadNLP.SOLVE_SUCCEEDED, results)
        @test all(same_stats.(results, madnlp(nonconvex; linear_solver = LDLSolver, options...)))
        ls = solver.kkt.linear_solver.together
        ls = ls isa TogetherSolver ? ls : ls.inner # (behind the scaling and the shifts)
        @test ls isa TogetherSolver && maximum(last, ls.calls) == 3
        # the factorizations of an inertia correction follow one another, the retries for fewer
        # instances, and then one solve serves all instances of the correction
        names = first.(ls.calls)
        starts = filter(k -> names[k] == :factorize && (k == 1 || names[k - 1] == :solve), eachindex(names))
        solves = [findnext(==(:solve), names, k) for k in starts]
        @test any(solves .> starts .+ 1)
        @test last.(ls.calls[solves]) == last.(ls.calls[starts])
    end

    # a model of the batch API, evaluated in one call: the solves of its instances, bit for bit
    # (`jtprod!` gives the multipliers of fixed variables only)
    @testset "$n instances of a model of the batch API" for n in (3, 1)
        fixed = MadNLPTests.fixed_max_models()
        for options in ((;), (; preset = MadNLP.CondensedPreset)), (family, jtprod_available) in ((models, true), (fixed, true), (fixed, false))
            results = madnlp(MadNLPTests.StackedModels(family[1:n]; jtprod_available); print_level = MadNLP.ERROR, options...)
            @test all(same_stats.(results, [madnlp(model; print_level = MadNLP.ERROR, options...) for model in family[1:n]]))
        end
    end
    # the starting multipliers get the scaling and the sign of the objective of each instance, and the
    # unscaled tolerances read the scaling of its constraints
    @testset "scaling of a model of the batch API" begin
        family = MadNLPTests.fixed_max_models()
        options = (; nlp_scaling_max_gradient = 0.1, print_level = MadNLP.ERROR)
        foreach(model -> model.meta.y0 .= madnlp(model; options...).multipliers, family)
        singles = [madnlp(model; dual_initialized = true, options...) for model in family]
        @test all(same_stats.(madnlp(MadNLPTests.StackedModels(family); dual_initialized = true, options...), singles))
        family = MadNLPTests.restoration_models([1.0, 1.0e6, 1.0e6, 1.0e6])
        singles = [madnlp(model; tol = 1.0e-2, print_level = MadNLP.ERROR) for model in family]
        @test all(same_stats.(madnlp(MadNLPTests.StackedModels(family); tol = 1.0e-2, print_level = MadNLP.ERROR), singles))
    end
    # A value that is not finite concerns its instance: at the first point it ends this instance, and in
    # the line search the step gets shorter.
    @testset "invalid numbers of an instance of a model of the batch API" begin
        failing() = [FailingModel(model; nans = b == 2 ? (; obj = 1) : (;)) for (b, model) in enumerate(models)]
        results = madnlp(MadNLPTests.StackedModels(failing()); print_level = MadNLP.ERROR)
        @test [r.status for r in results] == [MadNLP.SOLVE_SUCCEEDED, MadNLP.INVALID_NUMBER_OBJECTIVE, MadNLP.SOLVE_SUCCEEDED]
        @test all(same_stats.(results, madnlp(failing(); print_level = MadNLP.ERROR)))
        logs = [line_search_model(c, x0) for (c, x0) in LINE_SEARCH_CASES]
        @test all(same_stats.(madnlp(MadNLPTests.StackedModels(logs); print_level = MadNLP.ERROR), [madnlp(model; print_level = MadNLP.ERROR) for model in logs]))
    end
    # An exception ends all instances that are evaluated; those that have finished keep their results.
    @testset "an exception of a model of the batch API" begin
        family(; options...) = [FailingModel(MadNLPTests.HS15Model(; x0, dense = false); options...) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0], [3.0, -1.0])]
        singles = [madnlp(model; print_level = MadNLP.ERROR) for model in family()]
        sweeps = minimum(r -> r.iter, singles) # the first instance finishes in the sweep whose Hessian throws
        results = madnlp(MadNLPTests.StackedModels(family(; throws = (; hess = sweeps + 1))); print_level = MadNLP.ERROR)
        for (r, s) in zip(results, singles)
            @test s.iter == sweeps ? same_stats(r, s) : r.status == MadNLP.INTERNAL_ERROR
        end
        @test count(r -> r.status == MadNLP.SOLVE_SUCCEEDED, results) in 1:3
    end
    @testset "options and models that a batch does not take" begin
        @test_throws ArgumentError madnlp(models; kkt_system = MadNLP.DenseKKTSystem, linear_solver = MadNLP.LapackCPUSolver, print_level = MadNLP.ERROR)
        @test_throws ArgumentError madnlp(models; hessian_approximation = MadNLP.CompactLBFGS, print_level = MadNLP.ERROR)
        @test_throws ArgumentError madnlp(MadNLPTests.StackedModels(models[1:1]); hessian_approximation = MadNLP.CompactLBFGS, print_level = MadNLP.ERROR)
        # dense models: a dense KKT system
        @test_throws ArgumentError madnlp([MadNLPTests.HS15Model(), MadNLPTests.HS15Model()]; print_level = MadNLP.ERROR)
        # models of two structures
        @test_throws ArgumentError madnlp([models[1], line_search_model(-1.0, zeros(4))]; print_level = MadNLP.ERROR)
        # bounds of different classes: HS15 with and without its upper bound on x1
        hs15 = MadNLPTests.HS15Model(; dense = false)
        m = hs15.meta
        meta = NLPModels.NLPModelMeta(2; ncon = 2, nnzj = 4, nnzh = 3, x0 = m.x0, lvar = m.lvar, uvar = [Inf, Inf], lcon = m.lcon, ucon = m.ucon)
        @test_throws ArgumentError madnlp([hs15, typeof(hs15)(meta, NLPModels.Counters())]; print_level = MadNLP.ERROR)
    end
    @testset "log" begin
        # a batch of one logs its iterations and its summary, as the solve of its model
        hs15 = MadNLPTests.HS15Model(; x0 = [1.0, 1.0], dense = false)
        log = masked_log(hs15)
        @test masked_log([hs15]) == log
        for line in ("iter    objective    inf_pr   inf_du", r"^   9  +#", "Number of Iterations....: 9", "EXIT: Optimal Solution Found")
            @test any(contains(line), log)
        end
        # a batch of several instances: a line per sweep, the iteration lines of the instances
        # at DEBUG level, a line per instance in the summary
        log = masked_log(models)
        sweeps = parse(Int, last(split(only(filter(startswith("Number of sweeps"), log)))))
        @test count(startswith("sweep  regular"), log) == cld(sweeps, 10)
        @test count(l -> occursin(r"^ {0,4}\d+  +\d+  +\d+  +\d+  ", l), log) == sweeps
        @test !any(startswith("iter    objective"), log)
        @test any(startswith("instance  iter"), log)
        debug = masked_log(models; file_print_level = MadNLP.DEBUG)
        @test any(startswith("inst iter    objective"), debug)
        @test any(l -> occursin(r"^   2 +\d+r", l), debug)
    end
end

# A vector of models that calls `on_read(k)` when model `k` is read
struct HookedVector{M} <: AbstractVector{M}
    models::Vector{M}
    on_read::Any
end
Base.size(v::HookedVector) = size(v.models)
Base.getindex(v::HookedVector, k::Int) = (v.on_read(k); v.models[k])

# The batch model `inner` with `n` instances, whatever the number of its columns, and no method to load them
struct Columns{T, MT, M <: NLPModels.AbstractBatchNLPModel{T, MT}} <: NLPModels.AbstractBatchNLPModel{T, MT}
    inner::M
    n::Int
    meta::NLPModels.BatchNLPModelMeta{T, MT}
end
Columns(inner, n) = Columns(inner, n, inner.meta)
MadNLP.ninstances(c::Columns) = c.n
for f in (:obj!, :grad!, :cons!, :jac_coord!)
    @eval NLPModels.$f(c::Columns, X::AbstractMatrix, out::$(f == :obj! ? AbstractVector : AbstractMatrix)) = NLPModels.$f(c.inner, X, out)
end
NLPModels.hess_coord!(c::Columns, X::AbstractMatrix, Y::AbstractMatrix, w::AbstractVector, H::AbstractMatrix) = NLPModels.hess_coord!(c.inner, X, Y, w, H)
NLPModels.jac_structure!(c::Columns, rows::AbstractVector, cols::AbstractVector) = NLPModels.jac_structure!(c.inner, rows, cols)
NLPModels.hess_structure!(c::Columns, rows::AbstractVector, cols::AbstractVector) = NLPModels.hess_structure!(c.inner, rows, cols)

# A callback that calls `on_iteration(k, iter)` at iteration `iter` of instance `k`
struct HookCallback <: MadNLP.AbstractUserCallback
    on_iteration::Any
end
(cb::HookCallback)(s::MadNLP.AbstractMadNLPSolver, mode) = (cb.on_iteration(MadNLP.instance_index(s), s.cnt.k); true)

# Fill what the columns of a solver hold between two solves with values that the start of an instance must not read.
spoiled(::Type{T}) where {T <: AbstractFloat} = T(NaN)
spoiled(::Type{T}) where {T <: Integer} = T(10^6)
spoiled(::Type{Bool}) = true
spoiled(::Type{Tuple{T, T}}) where {T} = (T(NaN), T(NaN))
function spoil!(x)
    for i in 1:nfields(x)
        v = getfield(x, i)
        if v isa MadNLP.BatchMatrix
            fill!(v, NaN)
        elseif v isa MadNLP.AbstractKKTVector
            fill!(MadNLP.full(v), NaN)
        elseif v isa MadNLP.BatchCSC
            fill!(SparseArrays.nonzeros(v), NaN)
        elseif v isa MadNLP.BatchVector && eltype(v) <: Union{Real, Tuple}
            fill!(v, spoiled(eltype(v)))
        end
    end
    return
end
function spoil_columns!(solver)
    index = copy(solver.instance_index)
    foreach(spoil!, (solver, solver._work, solver.kkt, solver.iterator, solver.inertia_corrector, solver.RR, solver.watchdog))
    copyto!(solver.instance_index, index)
    solver.cb isa MadNLP.TogetherCallback && spoil!(solver.cb.evaluation)
    for b in 1:MadNLP.nbatch(solver)
        MadNLP.improve!(solver.kkt.linear_solver, b)
        push!(solver.filter[b], (-Inf, -Inf))
        solver.barrier_state[b] = MadNLP.AdaptiveBarrierState(false, 10, 0.0)
        solver.resto_phase[b] = MadNLP.ROBUST
        hasproperty(solver.kkt, :eq_shift) || continue
        shift = solver.kkt.eq_shift[b]
        shift.current = shift.override = shift.window_inf_pr = 1.0
        shift.retries = shift.backoff = shift.backoff_until = shift.window_retries = shift.hold_until = 10^6
    end
    return
end

# Models of one structure for `(i, j) = (1, 2)`, `n = 3` and the default bounds
function structured_model(start; i = 1, j = 2, n = 3, upper = 2.0)
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, 0 <= x[1:n] <= upper, start = start)
    MadNLPTests.@constraint(m, x[i] * x[j] >= 1)
    MadNLPTests.@objective(m, Min, sum((x[k] - 0.5)^2 for k in 1:n))
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

# The options and numbers of instances at a time of the queues below, and the two kinds of batches with a queue
const QUEUES = ((PRESETS[1], 1), (PRESETS[1], 2), (PRESETS[1], 3), (PRESETS[2], 2), (PRESETS[3], 2))
stacked(models, B) = MadNLP.BatchModelBarrier(MadNLPTests.StackedModels(models, B))
queues(models, max_running) = ((models, (; max_running)), (stacked(models, max_running), (;)))

# The instances of a queue take the columns of others, whatever these went through.
@testset "A queue of instances" begin
    orders(N) = (1:N, N:-1:1, [2:2:N; 1:2:N])
    @testset "each instance as alone, $max_running at a time: $name $options" for (name, family) in FAMILIES, (options, max_running) in QUEUES
        models = family()
        for order in orders(length(models))
            batch, same, _ = fidelity(models[order]; max_running, options...)
            @test MadNLP.nbatch(batch) == max_running && all(same)
        end
    end
    inexact(x) = (x .*= 1 .+ 0.3 .* sin.(1:length(x)))
    variants = (
        (; watchdog_shortened_iter_trigger = 0), (; barrier = MadNLP.QualityFunctionUpdate()), (; barrier = MadNLP.LOQOUpdate()),
        (; kkt_system = MadNLP.SparseUnreducedKKTSystem), (; kkt_system = MadNLP.ScaledSparseKKTSystem),
        (; inertia_correction_method = MadNLP.InertiaFree), (; inertia_correction_method = MadNLP.InertiaIgnore),
        (; feasibility_fallback_method = :gauss_newton), (; nlp_scaling = false), (; nlp_scaling_max_gradient = 1.0e-2), (; dual_initialized = true),
        (; linear_solver = MadNLP.UmfpackSolver), (; linear_solver = LDLSolver),
        # solves that fail and factorizations that are improved
        (; linear_solver = MadNLPTests.WrappedSolver, shapes = fill(inexact, 5), max_iter = 50, feasibility_fallback = false),
        (; linear_solver = MadNLPTests.WrappedSolver, shapes = fill(inexact, 5), max_iter = 50, preset = MadNLP.ShiftedPreset, krylov_max_iter = 2),
    )
    @testset "each instance as alone, $options" for options in variants
        for (name, family) in FAMILIES[[2, 3, 5]]
            _, same, _ = fidelity(reverse(family()); max_running = 3, options...)
            @test all(same)
        end
    end
    # Each instance starts as soon as a column is free, beside others in any phase. Of more than four, a few whose
    # refinements are slow wait for further solves until the next sweep (`held`).
    @testset "starts at once, beside instances that wait for further solves" begin
        held_at_starts = 0
        function solve_at_once!(solver)
            stats = MadNLP.MadNLPCore.execution_stats(solver, solver.nlp)
            solver.n_started = 0
            fill!(solver.instance_index, 0)
            while solver.n_started < length(stats) || any(b -> MadNLP.MadNLPCore.is_running(solver, b), 1:MadNLP.nbatch(solver))
                n = solver.n_started
                MadNLP.MadNLPCore.refill!(solver, stats, typemax(Int) ÷ 2)
                solver.n_started > n && (held_at_starts += count(solver._work.held))
                MadNLP.sweep!(solver)
            end
            return MadNLP.MadNLPCore.update_stats!(stats, solver)
        end
        for (_, family) in FAMILIES[[2, 3, 5, 7]], max_running in (3, 5, 8), krylov_max_cycles in (5, 20)
            models = repeat(family(), 8)
            shapes = [k % 7 == 3 ? inexact : identity for k in eachindex(models)]
            _, same, _ = fidelity(
                models; shapes, max_running, solve! = solve_at_once!, max_iter = 60, preset = MadNLP.ShiftedPreset,
                linear_solver = MadNLPTests.WrappedSolver, krylov_max_iter = 2, krylov_max_cycles,
            )
            @test all(same)
        end
        @test held_at_starts > 10
    end

    # (behind the barriers, so that the solvers of the test sets below have few types)
    models = [MadNLP.ModelBarrier(MadNLPTests.HS15Model(; x0, dense = false)) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0], [3.0, -1.0], [0.1, 0.1], [2.0, 2.0], [-1.0, -1.0], [0.0, 1.0])]
    options = (; print_level = MadNLP.ERROR)
    singles = [madnlp(model; options...) for model in models]
    @testset "the results have the order of the models, $max_running at a time" for max_running in (1, 3, 8, 100)
        solver = MadNLPSolver(models; max_running, options...)
        @test MadNLP.nbatch(solver) == min(max_running, 8)
        results = MadNLP.solve!(solver)
        @test all(same_stats.(results, singles))
        @test all(same_stats.(MadNLP.solve!(solver), singles))
        @test all(same_stats.(madnlp(models; max_running, options...), singles))
        @test all(same_stats.(madnlp(MadNLPTests.StackedModels(models, max_running); options...), singles))
        @test all(same_stats.(MadNLP.solve!(MadNLPSolver(stacked(models, max_running); options...)), singles))
    end
    @testset "a model of the batch API, jtprod! $jtprod_available, $B at a time $options" for jtprod_available in (true, false), (options, B) in QUEUES
        for family in (MadNLPTests.fixed_max_models, MadNLPTests.disk_models)
            results = madnlp(MadNLPTests.StackedModels(family(), B; jtprod_available); print_level = MadNLP.ERROR, options...)
            @test all(same_stats.(results, [madnlp(model; print_level = MadNLP.ERROR, options...) for model in family()]))
        end
    end
    # the starting multipliers and the unscaled tolerances have the scaling of the instance in the column
    @testset "scaling of an instance, $max_running at a time" for max_running in 1:2
        scaled = (; nlp_scaling_max_gradient = 0.1, options...)
        family = MadNLPTests.fixed_max_models()
        foreach(model -> model.meta.y0 .= madnlp(model; scaled...).multipliers, family)
        for (family, scaled) in (
                (family, (; dual_initialized = true, scaled...)),
                (MadNLPTests.restoration_models([1.0, 1.0e6, 1.0e6, 1.0e6]), (; tol = 1.0e-2, options...)),
            )
            alone = [madnlp(model; scaled...) for model in family]
            for (batch, queue) in queues(family, max_running)
                @test all(same_stats.(madnlp(batch; queue..., scaled...), alone))
            end
        end
    end
    @testset "a start reads nothing that the column holds, $name $preset" for preset in PRESETS, name in (:restoration_models, :disk_models, :fixed_max_models)
        family = getfield(MadNLPTests, name)()
        family = [family; family[end:-1:1]]
        alone = [madnlp(model; options..., preset...) for model in family]
        for (batch, queue) in queues(map(MadNLP.ModelBarrier, family), 2)
            solver = MadNLPSolver(batch; queue..., options..., preset...)
            MadNLP.solve!(solver)
            spoil_columns!(solver)
            @test all(same_stats.(MadNLP.solve!(solver), alone))
        end
    end

    # an instance that fails leaves its column to the next one
    data = ((1.0, [0.5, 0.5]), (1.0, [0.2, -0.3]), (1.2, [0.2, -0.3]), (3.0, [1.0, 1.0]))
    failures = (
        (; nans = (; obj = 1)), (; nans = (; cons = 3)), (; nans = (; hess = 4)), (; throws = (; obj = 1)), (; throws = (; grad = 1)),
        (; throws = (; cons = 1)), (; throws = (; jac = 1)), (; throws = (; hess = 1)), (; throws = (; hess = 4)),
    )
    @testset "failure of instance $p, $max_running at a time $preset" for p in 1:4, (preset, max_running) in QUEUES
        for failure in failures, linear_solver in (isempty(preset) ? (; linear_solver = MadNLPTests.WrappedSolver) : (;), (;))
            family = [FailingModel(MadNLPTests.disk_model(c, x0); (k == p ? failure : (;))...) for (k, (c, x0)) in enumerate(data)]
            _, same, _ = fidelity(family; max_running, preset..., linear_solver...)
            @test all(same)
        end
    end
    # an instance of another structure than the first one ends alone, wherever it is
    @testset "$name of instance $p, $max_running at a time" for p in 2:4, max_running in (1, 2, 4), (name, other) in (
                "other sizes" => (; n = 4), "another pattern" => (; j = 3), "bounds of other classes" => (; upper = Inf),
            )
        family = [structured_model(0.8 + 0.1 * k; (k == p ? other : (;))...) for k in 1:4]
        alone = [madnlp(model; options...) for model in family]
        # (of the instances of a model of the batch API, only the bounds can differ in structure, and without a
        # queue the constructor throws)
        both = name == "bounds of other classes" && max_running < 4
        for (batch, queue) in (both ? queues(family, max_running) : ((family, (; max_running)),))
            results = madnlp(batch; queue..., options...)
            @test all(k -> same_stats(results[k], alone[k]), filter(!=(p), 1:4))
            @test results[p].status == MadNLP.INTERNAL_ERROR && results[p].iter == 0 && iszero(results[p].solution)
        end
    end
    @testset "instance $p cannot be read, $max_running at a time" for p in (2, 3, 6), max_running in (1, 3, 8)
        reads = Int[]
        results = madnlp(HookedVector(models, k -> (push!(reads, k); k == p && error("no data"))); max_running, options...)
        @test all(k -> same_stats(results[k], singles[k]), filter(!=(p), 1:8))
        @test results[p].status == MadNLP.INTERNAL_ERROR && results[p].iter == 0 && iszero(results[p].solution)
        @test reads == [1; 1:8]
    end
    @testset "models of several types, $max_running at a time" for max_running in (1, 3, 8)
        family = [isodd(k) ? model : FailingModel(model) for (k, model) in enumerate(models)]
        @test !isconcretetype(eltype(family))
        for batch in (family, HookedVector(family, identity))
            @test all(same_stats.(MadNLP.solve!(MadNLPSolver(batch; max_running, options...)), singles))
            @test all(same_stats.(madnlp(batch; max_running, options...), singles))
        end
    end
    @testset "an exception of a model of the batch API ends the instances of the call" begin
        family = [FailingModel(model; throws = k == 4 ? (; hess = 5) : (;)) for (k, model) in enumerate(models)]
        results = madnlp(MadNLPTests.StackedModels(family, 2); options...)
        failed = [r.status != MadNLP.SOLVE_SUCCEEDED for r in results]
        @test failed[4] && count(failed) == 2 && results[4].status == MadNLP.INTERNAL_ERROR
        @test all(same_stats.(results, singles) .| failed)
    end

    # the results of a solve that is stopped: those of the instances that finished, and none of the others
    function check_stopped(results, status)
        finished = [r.status == MadNLP.SOLVE_SUCCEEDED for r in results]
        @test 0 < count(finished) < 8
        @test all(same_stats.(results, singles) .| .!finished)
        @test MadNLP.INITIAL in [r.status for r in results] && all(r -> r.status in (status, MadNLP.INITIAL), results[.!finished])
        @test all(r -> r.status != MadNLP.INITIAL || r.iter == 0 && iszero(r.solution), results)
        return
    end
    @testset "a solve that is stopped, $max_running at a time" for max_running in 1:3
        stopping(e) = HookCallback((k, iter) -> k == 5 && iter == 3 && throw(e))
        for (batch, queue) in queues(models, max_running), (e, status) in (
                    (InterruptException(), MadNLP.USER_REQUESTED_STOP), (ErrorException("stop"), MadNLP.INTERNAL_ERROR),
                )
            stopped = (; queue..., intermediate_callback = stopping(e), options...)
            check_stopped(madnlp(batch; rethrow_error = false, stopped...), status)
            # the exception is thrown as by a solve without a queue, and `results` has the results so far
            @test_throws typeof(e) madnlp(batch; stopped...)
            solver = MadNLPSolver(batch; stopped...)
            results = MadNLP.MadNLPCore.execution_stats(solver, solver.nlp)
            @test_throws typeof(e) MadNLP.solve!(solver, results)
            check_stopped(results, status)
        end
        # while instances are loaded, in the first solve and in the third one, whose results are not those of the second
        stop = Ref(true)
        hooked = HookedVector(models, k -> stop[] && k == 6 && throw(InterruptException()))
        solver = MadNLPSolver(hooked; max_running, rethrow_error = false, options...)
        check_stopped(MadNLP.solve!(solver), MadNLP.USER_REQUESTED_STOP)
        stop[] = false
        results = MadNLP.solve!(solver)
        @test all(same_stats.(results, singles))
        stop[] = true
        check_stopped(MadNLP.solve!(solver, results), MadNLP.USER_REQUESTED_STOP)
    end
    @testset "an interrupt while the last results are written leaves the garbage collector on" begin
        # (the only product with Jᵀ of a solve is that for the multipliers of the fixed variables)
        family = [FailingModel(model; throws = k == 3 ? (; jtprod = 1) : (;), exception = InterruptException()) for (k, model) in enumerate(MadNLPTests.fixed_max_models())]
        @test_throws InterruptException madnlp(family; max_running = 2, disable_garbage_collector = true, options...)
        @test GC.enable(true)
    end

    @testset "when instances start" begin
        solver = MadNLPSolver(models; max_running = 4, options...)
        stats = MadNLP.MadNLPCore.execution_stats(solver, solver.nlp)
        solver.n_started = 0
        refill!(idle) = MadNLP.MadNLPCore.refill!(solver, stats, idle)
        limit = 4 * MadNLP.MadNLPCore.START_SWEEPS
        @test refill!(0) == 0 && solver.instance_index == 1:4
        solver.status[2] = MadNLP.SOLVE_SUCCEEDED
        @test refill!(3) == 4 && solver.n_started == 4 # a free column is counted
        @test refill!(limit - 1) == 0 && solver.instance_index == [1, 5, 3, 4]
        @test stats[2].status == MadNLP.SOLVE_SUCCEEDED && solver.status[2] == MadNLP.REGULAR
        solver.status[[1, 3, 4]] .= MadNLP.SOLVE_SUCCEEDED
        @test refill!(0) == 0 && solver.instance_index == [6, 5, 7, 8] # a column for each instance that waits
        solver.status .= MadNLP.SOLVE_SUCCEEDED
        @test refill!(0) == 0 && solver.instance_index == [6, 5, 7, 8]
    end
    @testset "instances start beside a feasibility rescue" begin
        solver = MadNLPSolver(MadNLPTests.disk_models()[[2, 1, 4]]; max_running = 2, options...)
        stats = MadNLP.MadNLPCore.execution_stats(solver, solver.nlp)
        solver.n_started = 0
        MadNLP.MadNLPCore.refill!(solver, stats, 0)
        while MadNLP.MadNLPCore.is_running(solver, 1) && solver.rescue[1] == MadNLP.REGULAR
            MadNLP.sweep!(solver)
        end
        # instance 2 has ended, and the rescue of instance 1 leaves the sweep before its end
        @test statuses(solver)[2] == MadNLP.SOLVE_SUCCEEDED && solver.rescue[1] != MadNLP.REGULAR
        @test MadNLP.MadNLPCore.refill!(solver, stats, 0) == 0 && solver.instance_index == [1, 3]
    end
    @testset "the time limit of an instance counts from its start" begin
        slow = HookCallback((k, iter) -> k == 2 && iter == 0 && sleep(2.1))
        results = madnlp(models; max_running = 1, max_wall_time = 2.0, intermediate_callback = slow, options...)
        @test results[2].status == MadNLP.MAXIMUM_WALLTIME_EXCEEDED && all(r -> r.status == MadNLP.SOLVE_SUCCEEDED, results[3:8])
    end
    @testset "arguments" begin
        @test_throws ArgumentError madnlp(models; max_running = 0, options...)
        @test_throws ArgumentError madnlp(MadNLP.ModelBarrier{Float64, Vector{Float64}}[]; max_running = 3, options...)
        @test_throws ArgumentError madnlp(models; max_running = 1, hessian_approximation = MadNLP.CompactLBFGS, options...)
        # a queue of one instance is a batch too
        @test_throws ArgumentError madnlp(models[1:1]; max_running = 3, hessian_approximation = MadNLP.CompactLBFGS, options...)
        @test same_stats(only(madnlp(models[1:1]; max_running = 3, options...)), singles[1])
        # more columns than instances, and more instances than columns without a method to load them
        @test_throws ArgumentError madnlp(Columns(MadNLPTests.StackedModels(models), 5); options...)
        results = madnlp(Columns(MadNLPTests.StackedModels(models[1:3]), 5); options...)
        @test length(results) == 5 && all(r -> r.status == MadNLP.INTERNAL_ERROR, results)
    end
    @testset "log" begin
        log = masked_log(models; max_running = 3)
        @test any(l -> contains(l, "Number of instances in the batch") && endswith(l, " 8"), log)
        @test any(l -> contains(l, "Number of instances that run at a time") && endswith(l, " 3"), log)
        @test any(l -> occursin(r"^ +8  .*Optimal Solution Found", l), log)
        lines = [parse.(Int, split(l)[2:4]) for l in log if occursin(r"^ {0,4}\d+  +\d+  +\d+  +\d+  ", l)]
        @test all(l -> l[1] + l[2] <= 3, lines) && issorted(last.(lines)) && last(last(lines)) == 8
        # the numbers of the instances that are not solved
        failing = [k == 6 ? FailingModel(model; nans = (; obj = 1)) : FailingModel(model) for (k, model) in enumerate(models)]
        log = masked_log(failing; max_running = 3)
        @test any(l -> occursin(r"^ +1  .*Invalid number in NLP objective.* \(6\)", l), log)
    end
end
