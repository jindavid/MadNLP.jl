# Batches of several instances (MadNLPSolver(BatchedModels(models))): each instance runs as its
# single solve. Its iterations, read by the intermediate callback, and its result are those of
# its single solve, bit for bit, whatever the other instances of the batch do: phases in the same
# sweep (regular, soft restoration, robust), second-order corrections, watchdog, feasibility
# rescue, failing evaluations and factorizations, different finishing sweeps.

import SparseArrays

# The state of an instance at each call of the intermediate callback
struct TraceCallback <: MadNLP.AbstractUserCallback
    traces::Vector{Vector{Any}}
end
function (cb::TraceCallback)(s::MadNLP.AbstractMadNLPSolver, mode)
    push!(
        cb.traces[getfield(s, :b)], (
            nameof(typeof(mode)), s.cnt.k, s.cnt.l, s.cnt.t, s.cnt.ir, s.obj_val, s.inf_pr, s.inf_du, s.inf_compl,
            s.mu, s.alpha, s.alpha_z, s.del_w, s.del_c, s.ftype, copy(MadNLP.full(s.x)), copy(s.y),
            copy(MadNLP.full(s.zl)), copy(MadNLP.full(s.zu)), copy(s.c),
        ),
    )
    return true
end

# The result of an instance: its statistics and its counters, without the timings
function outcome(s::MadNLP.AbstractMadNLPSolver)
    stats = MadNLP.update!(MadNLP.MadNLPExecutionStats(s), s)
    c = s.cnt
    return (
        stats.status, stats.iter, stats.objective, stats.solution, stats.constraints, stats.multipliers,
        stats.multipliers_L, stats.multipliers_U, stats.dual_feas, stats.primal_feas,
        (
            c.k, c.t, c.obj_cnt, c.obj_grad_cnt, c.con_cnt, c.con_jac_cnt, c.lag_hess_cnt, c.factorization_cnt,
            c.backsolve_cnt, c.kkt_mul_cnt, c.restoration_cnt, c.acceptable_cnt,
        ),
    )
end

# Solve each model alone and the models as a batch; return the batch solver, whether each
# instance follows its single solve, trace and result, bit for bit (`isequal`), and the traces.
# The models are behind a `ModelBarrier`, as `madnlp` solves them, so that the solvers of all the
# families have one type for each set of options.
function fidelity(models; options...)
    singles = map(models) do model
        reset_evals!(model)
        cb = TraceCallback([Any[]])
        solver = MadNLP.MadNLPSolver(MadNLP.ModelBarrier(model); print_level = MadNLP.ERROR, rethrow_error = false, intermediate_callback = cb, options...)
        MadNLP.solve!(solver)
        (only(cb.traces), outcome(MadNLP.instance(solver)))
    end
    foreach(reset_evals!, models)
    cb = TraceCallback([Any[] for _ in models])
    batch = MadNLP.MadNLPSolver(MadNLP.BatchedModels(map(MadNLP.ModelBarrier, models)); print_level = MadNLP.ERROR, rethrow_error = false, intermediate_callback = cb, options...)
    MadNLP.solve!(batch)
    same = [
        isequal(cb.traces[b], singles[b][1]) && isequal(outcome(MadNLP.instance(batch, b)), singles[b][2])
            for b in eachindex(models)
    ]
    return batch, same, first.(singles)
end

# Families of models of one structure, from the tests of madnlp_test.jl and the stack.

# The example of Wächter and Biegler (2000): minimize x1 subject to x1^2 - x2 + a = 0,
# x1 - x3 - b = 0, x2, x3 >= 0. From x0 = (-2, 1, 1), with a = -1 and b = 1/2, the regular phase
# is stuck at an infeasible point and enters the restoration phase.
function wachbieg_model(a, b, x0)
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x1, start = x0[1])
    MadNLPTests.@variable(m, x2 >= 0, start = x0[2])
    MadNLPTests.@variable(m, x3 >= 0, start = x0[3])
    MadNLPTests.@constraint(m, x1^2 - x2 + a == 0)
    MadNLPTests.@constraint(m, x1 - x3 - b == 0)
    MadNLPTests.@objective(m, Min, x1)
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

# Feasible for c <= sqrt(2); otherwise infeasible: the robust phase, then the feasibility rescue
function disk_model(c, x0)
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x[i = 1:2], start = x0[i])
    MadNLPTests.@constraint(m, x[1]^2 + x[2]^2 <= 1.0)
    MadNLPTests.@constraint(m, x[1] + x[2] >= c)
    MadNLPTests.@objective(m, Min, x[1]^2 - x[2]^2 + 0.1 * x[1] * x[2] / (x[1]^2 + x[2]^2))
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

# The Maratos example: from a point of the circle the full step is rejected, and the
# second-order correction takes it
function maratos_model(t; a = 2.0, r = 1.0)
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x[i = 1:2], start = (r * cos(t), r * sin(t))[i])
    MadNLPTests.@constraint(m, x[1]^2 + x[2]^2 == 1)
    MadNLPTests.@objective(m, Min, a * (x[1]^2 + x[2]^2 - 1) - x[1])
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

# Nonconvex: the inertia correction perturbs the Hessian
function nonconvex_model(x0)
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x[i = 1:2], start = x0[i])
    MadNLPTests.@constraint(m, x[1]^2 + x[2]^2 <= 2.0)
    MadNLPTests.@objective(m, Min, -x[1]^2 - 2 * x[2]^2 + x[1])
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

# A maximization with a fixed variable
function fixed_max_model(x0)
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, -2 <= x[i = 1:4] <= 2, start = x0[i])
    MadNLPTests.fix(x[2], 0.7; force = true)
    MadNLPTests.@constraint(m, x[1]^2 + x[2] * x[3] + x[4] <= 2.0)
    MadNLPTests.@constraint(m, x[1] * x[4] + x[3] == 0.5)
    MadNLPTests.@objective(m, Max, x[1] * x[2] - (x[1] - 1)^2 - x[2] * x[3]^2 - (x[4] - 0.3)^4)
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

# A model whose evaluations fail: the objective is not finite at its evaluation `obj_nan`, the
# constraints at their evaluation `cons_nan`, the Hessian throws from its evaluation `hess_throw`
# on, and its values are not finite from evaluation `hess_nan` on (0: never)
struct FailingModel{T, M <: NLPModels.AbstractNLPModel{T, Vector{T}}} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    inner::M
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
    obj_nan::Int
    cons_nan::Int
    hess_throw::Int
    hess_nan::Int
    evals::Vector{Int} # objective, constraints, Hessian
end
FailingModel(inner; obj_nan = 0, cons_nan = 0, hess_throw = 0, hess_nan = 0) =
    FailingModel(inner, inner.meta, NLPModels.Counters(), obj_nan, cons_nan, hess_throw, hess_nan, [0, 0, 0])
# the counts of the evaluations of a model, from zero for each solve
reset_evals!(m) = nothing
reset_evals!(m::FailingModel) = fill!(m.evals, 0)
NLPModels.obj(m::FailingModel{T}, x::AbstractVector) where {T} =
    (m.evals[1] += 1) == m.obj_nan ? T(NaN) : NLPModels.obj(m.inner, x)
NLPModels.grad!(m::FailingModel, x::AbstractVector, g::AbstractVector) = NLPModels.grad!(m.inner, x, g)
function NLPModels.cons!(m::FailingModel, x::AbstractVector, c::AbstractVector)
    NLPModels.cons!(m.inner, x, c)
    (m.evals[2] += 1) == m.cons_nan && (c[1] = NaN)
    return c
end
NLPModels.jac_structure!(m::FailingModel, I::AbstractVector{T}, J::AbstractVector{T}) where {T} = NLPModels.jac_structure!(m.inner, I, J)
NLPModels.jac_coord!(m::FailingModel, x::AbstractVector, J::AbstractVector) = NLPModels.jac_coord!(m.inner, x, J)
NLPModels.hess_structure!(m::FailingModel, I::AbstractVector{T}, J::AbstractVector{T}) where {T} = NLPModels.hess_structure!(m.inner, I, J)
function NLPModels.hess_coord!(m::FailingModel{T}, x, y, H::AbstractVector; obj_weight = one(T)) where {T}
    k = (m.evals[3] += 1)
    m.hess_throw != 0 && k >= m.hess_throw && error("the Hessian of this model is not available")
    NLPModels.hess_coord!(m.inner, x, y, H; obj_weight)
    m.hess_nan != 0 && k >= m.hess_nan && (H[1] = NaN)
    return H
end

# The default linear solver, which throws when its matrix is not finite
struct FaultySolver{T, S <: MadNLP.AbstractLinearSolver{T}, MT} <: MadNLP.AbstractLinearSolver{T}
    inner::S
    A::MT
end
FaultySolver(A; opt = MadNLP.default_options(MadNLP.MumpsSolver), logger = MadNLP.MadNLPLogger()) =
    FaultySolver(MadNLP.MadCore.create_linear_solver(MadNLP.MumpsSolver, A; opt, logger), A)
MadNLP.MadCore.create_linear_solver(::Type{FaultySolver}, A; kwargs...) = FaultySolver(A; kwargs...)
MadNLP.default_options(::Type{FaultySolver}) = MadNLP.default_options(MadNLP.MumpsSolver)
MadNLP.MadCore.input_type(::Type{FaultySolver}) = MadNLP.MadCore.input_type(MadNLP.MumpsSolver)
MadNLP.is_supported(::Type{FaultySolver}, ::Type{Float64}) = true
MadNLP.introduce(::FaultySolver) = "a solver that fails on numbers that are not finite"
function MadNLP.factorize!(s::FaultySolver)
    all(isfinite, SparseArrays.nonzeros(s.A)) || throw(MadNLP.MadCore.FactorizationException())
    MadNLP.factorize!(s.inner)
    return s
end
MadNLP.is_inertia(s::FaultySolver) = MadNLP.is_inertia(s.inner)
MadNLP.inertia(s::FaultySolver) = MadNLP.inertia(s.inner)
MadNLP.is_factorized(s::FaultySolver) = MadNLP.is_factorized(s.inner)
MadNLP.MadCore.improve!(s::FaultySolver) = MadNLP.MadCore.improve!(s.inner)
MadNLP.solve_linear_system!(s::FaultySolver, x::AbstractVector) = MadNLP.solve_linear_system!(s.inner, x)

# The modes of the calls of the intermediate callback in the traces of the instances, and the
# types of their steps
modes(traces) = Set(t[1] for trace in traces for t in trace)
ftypes(traces) = Set(t[15] for trace in traces for t in trace)
statuses(batch) = [MadNLP.instance(batch, b).status for b in 1:MadNLP.nbatch(batch)]

@testset "Batches of several instances follow their single solves" begin
    presets = ((;), (; preset = MadNLP.CondensedPreset), (; preset = MadNLP.ShiftedPreset))
    families = (
        "different finishing sweeps" => () -> [MadNLPTests.HS15Model(; x0, dense = false) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0], [3.0, -1.0])],
        "soft restoration and robust phase beside regular iterations" => () -> [
            wachbieg_model(a, b, x0) for (a, b, x0) in ((-1.0, 0.5, [-2.0, 1.0, 1.0]), (1.0, 0.5, [-2.0, 1.0, 1.0]), (-1.0, 0.5, [3.0, 1.0, 1.0]), (-2.0, 1.0, [-2.0, 2.0, 1.0]))
        ],
        "infeasible instances: robust phase and feasibility rescue" => () -> [
            disk_model(c, x0) for (c, x0) in ((1.0, [0.5, 0.5]), (3.0, [1.0, 1.0]), (1.2, [0.2, -0.3]), (3.0, [0.5, 2.0]))
        ],
        "second-order corrections" => () -> [maratos_model(t) for t in range(0.2, 6.0; length = 5)],
        "inertia correction" => () -> [nonconvex_model(x0) for x0 in ([0.1, 0.1], [0.5, -0.3], [-0.2, 0.4], [1.2, 0.1])],
        "fixed variable, maximization" => () -> [fixed_max_model(x0) for x0 in ([0.5, 0.5, 0.5, 0.5], [1.5, 0.0, -1.0, 0.2], [-1.0, 0.0, 1.0, 1.0])],
        "line search branches" => () -> [line_search_model(c, x0) for (c, x0) in LINE_SEARCH_CASES],
    )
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
    for (name, family) in families, options in presets
        @testset "$name $options" begin
            batch, same, traces = fidelity(family(); options...)
            @test all(same)
            isempty(options) && haskey(events, name) && @test events[name](batch, traces)
        end
    end
    @testset "watchdog at every line search $options" for options in presets
        batch, same, traces = fidelity([line_search_model(c, x0) for (c, x0) in LINE_SEARCH_CASES]; watchdog_shortened_iter_trigger = 0, options...)
        @test all(same)
        @test "w" in ftypes(traces)
    end
    @testset "barrier rule $(nameof(typeof(barrier)))" for barrier in (MadNLP.QualityFunctionUpdate(), MadNLP.LOQOUpdate())
        for family in (last(families[1]), last(families[3]), last(families[7]))
            batch, same, _ = fidelity(family(); barrier)
            @test all(same)
        end
    end
    @testset "inertia-free correction" begin
        for family in (last(families[2]), last(families[5]))
            batch, same, _ = fidelity(family(); inertia_correction_method = MadNLP.InertiaFree)
            @test all(same)
        end
    end
end

@testset "Failures of instances of a batch" begin
    presets = ((;), (; preset = MadNLP.CondensedPreset), (; preset = MadNLP.ShiftedPreset))
    @testset "invalid number at the first point $options" for options in presets
        models = [FailingModel(disk_model(c, x0); obj_nan) for (c, x0, obj_nan) in ((1.0, [0.5, 0.5], 0), (1.0, [0.2, -0.3], 1), (1.2, [0.2, -0.3], 0))]
        batch, same, _ = fidelity(models; options...)
        @test all(same)
        @test statuses(batch) == [MadNLP.SOLVE_SUCCEEDED, MadNLP.INVALID_NUMBER_OBJECTIVE, MadNLP.SOLVE_SUCCEEDED]
    end
    @testset "failing evaluations $options" for options in presets
        models = [
            FailingModel(disk_model(1.0, [0.5, 0.5]); cons_nan = 3),
            FailingModel(disk_model(1.0, [0.2, -0.3]); hess_throw = 4),
            FailingModel(disk_model(1.2, [0.2, -0.3]); hess_nan = 3),
            FailingModel(disk_model(3.0, [1.0, 1.0])),
        ]
        batch, same, _ = fidelity(models; options...)
        @test all(same)
        @test statuses(batch)[2] == MadNLP.INTERNAL_ERROR
    end
    @testset "failing factorizations $options" for options in ((;), (; preset = MadNLP.ShiftedPreset))
        models = [
            FailingModel(disk_model(1.0, [0.5, 0.5])),
            FailingModel(disk_model(1.0, [0.2, -0.3]); hess_nan = 4),
            FailingModel(disk_model(3.0, [1.0, 1.0])),
        ]
        batch, same, _ = fidelity(models; linear_solver = FaultySolver, options...)
        @test all(same)
        @test statuses(batch)[2] == MadNLP.ERROR_IN_STEP_COMPUTATION
        @test statuses(batch)[1] == MadNLP.SOLVE_SUCCEEDED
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
        @test allunique(c.linear_solver for c in cols) && all(b -> MadNLP.member(kkt.linear_solver, b) === cols[b].linear_solver, 1:3)
        # over column b of the values of the batch, a part of an array a part of its column
        cols[2].pr_diag[1] = 5.0
        @test kkt.pr_diag[1, 2] == 5.0 && kkt.pr_diag[1, 1] != 5.0
        if kkt isa MadNLP.SparseKKTSystem
            @test all(c -> pointer(c.pr_diag) == pointer(c.aug_raw.V), cols)
        end
        # the values of the matrix of each instance lie in the matrices the batch holds
        within(a, S) = UInt(pointer(S)) <= UInt(pointer(a)) && UInt(pointer(a)) + sizeof(a) <= UInt(pointer(S)) + sizeof(S)
        @test all(c -> any(S -> within(SparseArrays.nonzeros(c.aug_com), S), kkt.cols.storage), cols)
        @test !hasproperty(kkt, :eq_shift) || cols[1].eq_shift !== cols[2].eq_shift
    end
end

# Two results are the same, but for their options and the times of their counters
function same_stats(a::MadNLP.MadNLPExecutionStats, b::MadNLP.MadNLPExecutionStats)
    fields = (:status, :solution, :objective, :constraints, :dual_feas, :primal_feas, :multipliers, :multipliers_L, :multipliers_U, :iter)
    counts = filter(f -> fieldtype(MadNLP.MadNLPCounters, f) == Int, fieldnames(MadNLP.MadNLPCounters))
    return all(f -> isequal(getfield(a, f), getfield(b, f)), fields) &&
        all(f -> getfield(a.counters, f) == getfield(b.counters, f), counts)
end

# The lines of the log file `path` but the first one, which has the versions, with the digits of
# the decimal numbers masked, since they depend on the arithmetic of the platform (and the times,
# on the run)
masked_lines(path) = [replace(line, r"\d+\.\d+(e[-+]\d+)?" => m -> replace(m, r"\d" => "#")) for line in readlines(path)[2:end]]
# The masked log of the solve of `models`
function masked_log(models; options...)
    path = tempname()
    madnlp(models; print_level = MadNLP.ERROR, output_file = path, options...)
    return masked_lines(path)
end

@testset "The interface for batches" begin
    models = [disk_model(c, x0) for (c, x0) in ((1.0, [0.5, 0.5]), (3.0, [1.0, 1.0]), (1.2, [0.2, -0.3]))]
    singles = [madnlp(model; print_level = MadNLP.ERROR) for model in models]
    @testset "madnlp of a vector of models" begin
        results = madnlp(models; print_level = MadNLP.ERROR)
        @test results isa Vector{<:MadNLP.MadNLPExecutionStats}
        @test all(same_stats.(results, singles))
        # each instance ends with its status
        @test [r.status for r in results] == [MadNLP.SOLVE_SUCCEEDED, MadNLP.INFEASIBLE_PROBLEM_DETECTED, MadNLP.SOLVE_SUCCEEDED]
        # an instance that fails ends with its status, and the others run on
        failing = [FailingModel(m; obj_nan) for (m, obj_nan) in zip(models, (0, 1, 0))]
        results = madnlp(failing; print_level = MadNLP.ERROR)
        @test [r.status for r in results] == [MadNLP.SOLVE_SUCCEEDED, MadNLP.INVALID_NUMBER_OBJECTIVE, MadNLP.SOLVE_SUCCEEDED]
        @test same_stats(results[3], singles[3])
    end
    @testset "a batch of one is a single solve" begin
        results = madnlp(models[1:1]; print_level = MadNLP.ERROR)
        @test length(results) == 1 && same_stats(only(results), singles[1])
    end
    @testset "MadNLPSolver and solve!" begin
        solver = MadNLP.MadNLPSolver(models; print_level = MadNLP.ERROR)
        @test MadNLP.nbatch(solver) == 3
        results = MadNLP.solve!(solver)
        @test all(same_stats.(results, singles))
        @test MadNLP.instance(solver, 2).status == MadNLP.INFEASIBLE_PROBLEM_DETECTED
        @test MadNLP.get_obj_val(MadNLP.instance(solver, 3)) == MadNLP.instance(solver, 3).obj_val
    end
    @testset "options and models that a batch does not take" begin
        @test_throws ArgumentError madnlp(models; kkt_system = MadNLP.DenseKKTSystem, linear_solver = MadNLP.LapackCPUSolver, print_level = MadNLP.ERROR)
        @test_throws ArgumentError madnlp(models; hessian_approximation = MadNLP.CompactLBFGS, print_level = MadNLP.ERROR)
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
        # a solve of one instance logs as before batches: the log of #691 (07aa67fc)
        log_691 = masked_lines(joinpath(@__DIR__, "hs15_log.txt"))
        hs15 = MadNLPTests.HS15Model(; x0 = [1.0, 1.0], dense = false)
        @test masked_log(hs15) == log_691
        @test masked_log([hs15]) == log_691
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
