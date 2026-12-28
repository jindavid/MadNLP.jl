# Batches of several instances on a GPU: each instance against its single solve on the GPU (status
# and iterations, solutions to 1e-8) and on the CPU, the batch against batches of other
# compositions (to 1e-8, and bit for bit with the deterministic mode of cuDSS), with the uniform
# batch of cuDSS and with a solver per instance, under ShiftedPreset and CondensedPreset; a model
# of the batch API against the vector of its models; the searches of the uniform batch of cuDSS
# against the matrices of its members.

import MadNLPTests: NLPModelsJuMP, @variable, @constraint, @objective
using LinearAlgebra: norm, tril, eigvals, Symmetric
using SparseArrays: sparse, nonzeros, nnz

# A family of models of one structure with the data `p`
function batch_family_model(p)
    m = MadNLPTests.Model()
    @variable(m, -2 <= x[i = 1:4] <= 3, start = 0.5)
    @constraint(m, x[1]^2 + x[2]^2 + x[3]^2 <= 4 + p)
    @constraint(m, x[1] + 2 * x[2] - x[4] == p)
    @constraint(m, x[2] * x[3] >= -1 - p)
    @objective(m, Min, (x[1] - p)^2 + (x[2] - 1)^2 + (1 + p) * (x[3] - x[4])^2 + exp(0.1 * x[4]))
    return NLPModelsJuMP.MathOptNLPModel(m)
end
gpu_model(model) = MadCore.SparseWrapperModel(CuArray, model)

@testset "Batches of several instances on a GPU" begin
    ps = (0.0, 0.3, 0.7, 1.2, 2.0)
    cpu_models = [batch_family_model(p) for p in ps]
    models = map(gpu_model, cpu_models)
    solution(r) = Array(r.solution)
    # (ShiftedPreset with the flexible GMRES of a batch, its default, with the GMRES of a single solve, and with a given pivot order)
    variants = (
        (MadNLP.ShiftedPreset, (;)), (MadNLP.ShiftedPreset, (; krylov_flexible = false)),
        (MadNLP.ShiftedPreset, (; kkt_ordering = MadNLP.AMDOrdering())), (MadNLP.CondensedPreset, (;)),
    )
    for (preset, extra) in variants, uniform in (true, false)
        @testset "$(nameof(preset)) $extra, uniform batch of cuDSS: $uniform" begin
            options = (; preset, cudss_uniform_batch = uniform, print_level = MadNLP.ERROR, extra...)
            singles = [madnlp(m; options...) for m in models]
            hosts = [madnlp(m; preset, print_level = MadNLP.ERROR) for m in cpu_models]
            results = madnlp(models; options...)
            @test length(results) == length(models)
            for (r, s, h) in zip(results, singles, hosts)
                @test r.status == s.status == MadNLP.SOLVE_SUCCEEDED
                @test r.iter == s.iter
                @test norm(solution(r) - solution(s), Inf) <= 1.0e-8 * max(1, norm(solution(s), Inf))
                @test h.status == MadNLP.SOLVE_SUCCEEDED
                @test norm(solution(r) - solution(h), Inf) <= 1.0e-6 * max(1, norm(solution(h), Inf))
            end
            # an instance solves as in any other batch
            others = madnlp(models[[4, 1, 3]]; options...)
            for (b, r) in zip((4, 1, 3), others)
                @test r.status == results[b].status
                @test r.iter == results[b].iter
                @test norm(solution(r) - solution(results[b]), Inf) <= 1.0e-8 * max(1, norm(solution(results[b]), Inf))
            end
            # and bit for bit with the deterministic mode of cuDSS, which gives each instance a
            # solver of its own (cuDSS is not reproducible bit for bit otherwise)
            if !uniform
                deterministic = (; options..., cudss_deterministic = true)
                all_ = madnlp(models; deterministic...)
                others = madnlp(models[[4, 1, 3]]; deterministic...)
                for (b, r) in zip((4, 1, 3), others)
                    @test r.status == all_[b].status == MadNLP.SOLVE_SUCCEEDED
                    @test r.iter == all_[b].iter
                    @test isequal(solution(r), solution(all_[b]))
                    @test isequal(r.objective, all_[b].objective)
                end
            end
            # a model of the batch API, evaluated in one call: the solves of its instances
            stacked = madnlp(MadNLPTests.StackedModels(models); options...)
            for (r, s) in zip(stacked, results)
                @test r.status == s.status
                @test r.iter == s.iter
                @test norm(solution(r) - solution(s), Inf) <= 1.0e-8 * max(1, norm(solution(s), Inf))
            end
        end
    end
end

@testset "The flexible GMRES is the default of batches on a GPU" begin
    # whether a solve keeps the preconditioned vectors
    function flexible(nlp; options...)
        solver = MadNLP.MadNLPSolver(nlp; preset = MadNLP.ShiftedPreset, print_level = MadNLP.ERROR, options...)
        MadNLP.solve!(solver)
        return !isempty(solver.iterator.Z)
    end
    models = [gpu_model(batch_family_model(p)) for p in (0.0, 0.3)]
    @test flexible(models) && !flexible(models; krylov_flexible = false)
    @test !flexible(models[1:1]) && !flexible(models[1]) && flexible(models[1]; krylov_flexible = true)
end

@testset "Restoration phases and second-order corrections of a batch on a GPU" begin
    families = (
        "restoration" => MadNLPTests.restoration_models(), "infeasible" => MadNLPTests.disk_models(),
        "second-order correction" => MadNLPTests.maratos_models(),
    )
    solution(r) = Array(r.solution)
    for (name, cpu_models) in families, preset in (MadNLP.ShiftedPreset, MadNLP.CondensedPreset)
        @testset "$name, $(nameof(preset))" begin
            models = map(gpu_model, cpu_models)
            options = (; preset, print_level = MadNLP.ERROR)
            singles = [madnlp(m; options...) for m in models]
            results = madnlp(models; options...)
            for (r, s) in zip(results, singles)
                @test r.status == s.status
                # the path of an infeasible instance to its detection depends on the last bits of
                # its reductions, whose order differs between a batch and a single solve on a GPU
                s.status == MadNLP.INFEASIBLE_PROBLEM_DETECTED && continue
                @test r.iter == s.iter
                @test r.counters.restoration_cnt == s.counters.restoration_cnt
                @test norm(solution(r) - solution(s), Inf) <= 1.0e-8 * max(1, norm(solution(s), Inf))
            end
        end
    end
end

# The instances of a batch go through the phases of a solve at their own pace. With the deterministic mode
# of cuDSS, each of them solves as in a batch with a copy of itself, bit for bit at every iteration,
# whatever the others do: restoration phases, feasibility rescues, second-order corrections, the
# watchdog, failing evaluations, and in a second solve of the solver.
struct PhaseCallback <: MadCore.AbstractUserCallback
    traces::Vector{Vector{Any}}
end
function (cb::PhaseCallback)(s::MadCore.AbstractMadNLPSolver, mode)
    c = s.cnt
    push!(
        cb.traces[getfield(s, :b)],
        (nameof(typeof(mode)), c.k, c.l, s.obj_val, s.inf_pr, s.inf_du, s.mu, s.alpha, s.del_w, s.ftype, Array(MadCore.full(s.x)), Array(s.y)),
    )
    return true
end
# A model whose objective throws from its evaluation `throws` on
struct ThrowingModel{T, VT, M <: MadCore.NLPModels.AbstractNLPModel{T, VT}} <: MadCore.NLPModels.AbstractNLPModel{T, VT}
    inner::M
    meta::MadCore.NLPModels.NLPModelMeta{T, VT}
    counters::MadCore.NLPModels.Counters
    throws::Int
    evals::Base.RefValue{Int}
end
ThrowingModel(inner, throws) = ThrowingModel(inner, inner.meta, MadCore.NLPModels.Counters(), throws, Ref(0))
MadCore.NLPModels.obj(m::ThrowingModel, x::AbstractVector) =
    (m.evals[] += 1) >= m.throws ? error("no objective") : MadCore.NLPModels.obj(m.inner, x)
for f in (:grad!, :cons!, :jac_coord!)
    @eval MadCore.NLPModels.$f(m::ThrowingModel, x::AbstractVector, y::AbstractVector) = MadCore.NLPModels.$f(m.inner, x, y)
end
MadCore.NLPModels.hess_coord!(m::ThrowingModel{T}, x::AbstractVector, y::AbstractVector, H::AbstractVector; obj_weight = one(T)) where {T} =
    MadCore.NLPModels.hess_coord!(m.inner, x, y, H; obj_weight)
MadCore.NLPModels.jac_structure!(m::ThrowingModel, I::AbstractVector{S}, J::AbstractVector{S}) where {S} = MadCore.NLPModels.jac_structure!(m.inner, I, J)
MadCore.NLPModels.hess_structure!(m::ThrowingModel, I::AbstractVector{S}, J::AbstractVector{S}) where {S} = MadCore.NLPModels.hess_structure!(m.inner, I, J)

@testset "Batches in several phases on a GPU" begin
    # the traces and the results of `solves` solves of one solver
    function run(models, solves = 1; options...)
        cb = PhaseCallback([Any[] for _ in 1:MadCore.nbatch(models)])
        solver = MadNLP.MadNLPSolver(models; print_level = MadNLP.ERROR, cudss_deterministic = true, intermediate_callback = cb, options...)
        results = [
            [(r.status, r.iter, r.objective, map(Array, MadCore._vectors(r))...) for r in MadNLP.solve!(solver)]
                for _ in 1:solves
        ]
        return [(cb.traces[b], [r[b] for r in results]) for b in eachindex(cb.traces)]
    end
    statuses(runs) = [last(r)[end][1] for r in runs]
    # whether each instance of a batch solves as next to a copy of itself
    function alone(models, whole, args...; options...)
        return map(eachindex(models)) do b
            pair = run(MadNLP.BatchedModels([models[b], models[b]]), args...; options...)
            isequal(pair[1], whole[b]) && isequal(pair[2], whole[b])
        end
    end
    families = map(
        f -> map(gpu_model, f()), (
            restoration = MadNLPTests.restoration_models, infeasible = MadNLPTests.disk_models,
            second_order = MadNLPTests.maratos_models, fixed = MadNLPTests.fixed_max_models,
        )
    )
    shifted, condensed = (; preset = MadNLP.ShiftedPreset), (; preset = MadNLP.CondensedPreset)
    cudss = (; linear_solver = MadCore.CUDSSSolver)
    variants = (
        "ShiftedPreset" => shifted, "ShiftedPreset, GMRES of a single solve" => (; shifted..., krylov_flexible = false),
        "CondensedPreset" => condensed, "Jacobi scaling" => (; shifted..., kkt_scaler = MadNLP.JacobiScaler()),
        "scaling in one sweep" => (; shifted..., kkt_scaler = MadNLP.MaxNormScaler()),
        "watchdog at every line search" => (; condensed..., watchdog_shortened_iter_trigger = 0),
        "Gauss-Newton rescue" => (; condensed..., feasibility_fallback_method = :gauss_newton),
        "LOQO barrier rule" => (; condensed..., barrier = MadNLP.LOQOUpdate()),
        "monotone barrier rule" => (; condensed..., barrier = MadNLP.MonotoneUpdate()),
        "inertia-free correction" => (; shifted..., inertia_correction_method = MadNLP.InertiaFree),
        "no inertia" => (; shifted..., inertia_correction_method = MadNLP.InertiaIgnore),
        "RichardsonIterator" => (; kkt_system = MadNLP.SparseKKTSystem, cudss...),
        "SparseUnreducedKKTSystem" => (; kkt_system = MadNLP.SparseUnreducedKKTSystem, cudss...),
        "ScaledSparseKKTSystem" => (; kkt_system = MadNLP.ScaledSparseKKTSystem, cudss...),
    )
    phases = Set{Any}()
    @testset "$name, $family" for (name, options) in variants, (family, models) in pairs(families)
        whole = run(MadNLP.BatchedModels(models); max_iter = 300, options...)
        @test all(alone(models, whole; max_iter = 300, options...))
        @test all(isequal.(run(MadNLPTests.StackedModels(models); max_iter = 300, options...), whole))
        foreach(r -> union!(phases, first.(first(r))), whole)
    end
    @test phases == Set((:UserCallbackRegular, :UserCallbackRestore, :UserCallbackRobust))
    # runs of GMRES of one step: the refinements of some of 8 instances go on in the next sweep
    @testset "instances held for further solves, krylov_flexible = $krylov_flexible" for krylov_flexible in (true, false)
        models = [gpu_model(MadNLPTests.disk_model(c, x0)) for c in (0.9, 1.0, 1.2, 3.0) for x0 in ([0.5, 0.5], [0.2, -0.3])]
        options = (; shifted..., krylov_flexible, krylov_max_iter = 1, max_iter = 100)
        whole = run(MadNLP.BatchedModels(models); options...)
        @test all(alone(models, whole; options...))
        solver = MadNLP.MadNLPSolver(models; print_level = MadNLP.ERROR, cudss_deterministic = true, options...)
        MadNLP.initialize!(solver)
        @test any([(MadNLP.sweep!(solver); any(solver._work.held)) for _ in 1:20])
    end
    # under a loose `tol`, each instance ends when its own unscaled problem meets the tolerances
    @testset "unscaled tolerances $options" for options in (shifted, condensed)
        models = map(gpu_model, MadNLPTests.disk_models([1.0, 1.0e6, 1.0e6, 1.0e6]))
        whole = run(MadNLP.BatchedModels(models); tol = 1.0e-2, max_iter = 300, options...)
        @test all(alone(models, whole; tol = 1.0e-2, max_iter = 300, options...))
        scaled_only = (; dual_inf_tol = Inf, constr_viol_tol = Inf, compl_inf_tol = Inf)
        scaled = run(MadNLP.BatchedModels(models); tol = 1.0e-2, max_iter = 300, scaled_only..., options...)
        goes_on = [length(first(w)) > length(first(s)) for (w, s) in zip(whole, scaled)]
        @test any(goes_on) && !all(goes_on)
    end
    @testset "a second solve, $family $options" for options in (shifted, condensed), (family, models) in pairs(families)
        whole = run(MadNLP.BatchedModels(models), 2; options...)
        @test all(s -> s in (MadNLP.SOLVE_SUCCEEDED, MadNLP.INFEASIBLE_PROBLEM_DETECTED), statuses(whole))
        @test all(alone(models, whole, 2; options...))
    end
    @testset "an objective that throws at evaluation $k $options" for options in (shifted, condensed), k in (1, 6)
        models = families.infeasible[1:3]
        whole = run(MadNLP.BatchedModels([ThrowingModel(m, b == 1 ? k : typemax(Int)) for (b, m) in enumerate(models)]); options...)
        @test statuses(whole) == [MadNLP.INTERNAL_ERROR, MadNLP.INFEASIBLE_PROBLEM_DETECTED, MadNLP.SOLVE_SUCCEEDED]
        @test alone(models, whole; options...)[2:3] == [true, true]
    end
end

# Two solvers at the same time, in two tasks of one process: each owns the arrays that its kernels
# write. First the reductions and the Gram-Schmidt process alone, on long vectors; then solves, bit
# for bit those of the batches solved one after the other with the deterministic mode of cuDSS.
# (With one Julia thread, the tasks take turns and hardly ever meet in a reduction: a shared array
# shows in the results only with several threads.)
@testset "Two batches on a GPU at the same time" begin
    function operations(seed; n = 1_000_000, B = 4)
        vectors(k) = MadCore.BatchMatrix(CuArray([sin(k * seed * (i + n * b)) for i in 1:n, b in 1:B]))
        M = MadCore.Mask(fill(true, B))
        V, q0, q = [vectors(1), vectors(2)], vectors(3), vectors(3)
        h, runs = MadCore.BatchVector{Float64}(B), MadCore.BatchVector([MadCore.GmresRun{Float64}(2) for _ in 1:B])
        f = function ()
            norms = copy(MadCore.colmap!(h, norm, M, q0, 2).values)
            copyto!(q, q0)
            MadCore._orthogonalize!(h, runs, M, V, q, 2)
            return norms, copy(h.values), [copy(run.R) for run in runs]
        end
        return f, M
    end
    (f1, M1), (f2, M2) = operations(1), operations(2)
    two = (f1, f2)
    alone = map(f -> f(), two)
    arrays(M) = Set(pointer(a) for a in values(M.buffers) if a isa CuArray)
    @test length(arrays(M1)) == 2 && isdisjoint(arrays(M1), arrays(M2))
    together = map(fetch, map(f -> Threads.@spawn([f() for _ in 1:50]), two))
    for (results, reference) in zip(together, alone)
        @test all(isequal(reference), results)
    end

    batches = (
        map(gpu_model ∘ batch_family_model, (0.0, 0.3, 0.7, 1.2, 2.0)),
        map(gpu_model, MadNLPTests.maratos_models()),
    )
    @testset "$(nameof(preset)) $extra" for (preset, extra) in
        ((MadNLP.ShiftedPreset, (;)), (MadNLP.ShiftedPreset, (; krylov_flexible = false)), (MadNLP.CondensedPreset, (;)))
        solve(models) = madnlp(collect(models); preset, print_level = MadNLP.ERROR, cudss_deterministic = true, extra...)
        alone = map(solve, batches)
        together = map(fetch, map(models -> Threads.@spawn([solve(models) for _ in 1:3]), batches))
        for (runs, reference) in zip(together, alone), results in runs, (r, s) in zip(results, reference)
            @test r.status == s.status == MadNLP.SOLVE_SUCCEEDED
            @test r.iter == s.iter
            @test isequal(Array(r.solution), Array(s.solution))
        end
    end
end

# A session that solves batches of alternating sizes: the work arrays belong to the solver, sized
# for its batch, so that the memory of the device does not grow with the number of solves.
@testset "Batches of alternating sizes in one session on a GPU" begin
    models = map(gpu_model ∘ batch_family_model, range(0.0, 2.0; length = 64))
    solve(B) = madnlp(models[1:B]; preset = MadNLP.ShiftedPreset, print_level = MadNLP.ERROR)
    used_memory() = (GC.gc(); GC.gc(); CUDA.used_memory())
    foreach(solve, (2, 64))
    first_use = used_memory()
    for _ in 1:30, B in (2, 64)
        @test all(r -> r.status == MadNLP.SOLVE_SUCCEEDED, solve(B))
    end
    @test used_memory() <= first_use + 2^23
end

# A model of the batch API sets the multipliers of the fixed variables of all its instances at once.
@testset "Fixed variables of a model of the batch API on a GPU, $n instances" for n in (3, 1)
    models = map(gpu_model, MadNLPTests.fixed_max_models()[1:n])
    for preset in (MadNLP.ShiftedPreset, MadNLP.CondensedPreset)
        @testset "$(nameof(preset))" begin
            options = (; preset, print_level = MadNLP.ERROR)
            singles = [madnlp(m; options...) for m in models]
            stacked = madnlp(MadNLPTests.StackedModels(models); options...)
            for (r, s) in zip(stacked, singles)
                @test r.status == s.status == MadNLP.SOLVE_SUCCEEDED
                @test r.iter == s.iter
                for f in (:solution, :multipliers, :multipliers_L, :multipliers_U, :constraints)
                    a, c = Array(getfield(r, f)), Array(getfield(s, f))
                    @test norm(a - c, Inf) <= 1.0e-8 * max(1, norm(c, Inf))
                end
            end
        end
    end
end

# `n` models of the chain with `size` variables on the GPU, each built when it is read
struct ChainModels <: AbstractVector{MadNLP.AbstractNLPModel{Float64, CuVector{Float64, CUDA.DeviceMemory}}}
    size::Int
    n::Int
end
Base.size(models::ChainModels) = (models.n,)
Base.getindex(models::ChainModels, k::Int) = MadNLP.PrecompileChainModel(models.size, CUDA.zeros(Float64, 0))

# More instances than columns: each has the result that it has in a batch of all, whatever the instance before it in
# its column went through.
@testset "A queue of instances on a GPU" begin
    vectors = (:solution, :multipliers, :multipliers_L, :multipliers_U, :constraints)
    function same_result(r, s)
        r.status == s.status || return false
        s.status == MadNLP.SOLVE_SUCCEEDED || return true
        return all(vectors) do f
            a, c = Array(getfield(r, f)), Array(getfield(s, f))
            norm(a - c, Inf) <= 1.0e-6 * max(1, norm(c, Inf))
        end
    end
    families = (
        regular = map(gpu_model ∘ batch_family_model, range(0.0, 2.0; length = 40)),
        infeasible = map(gpu_model, repeat(MadNLPTests.disk_models(), 5)), fixed = map(gpu_model, repeat(MadNLPTests.fixed_max_models(), 5)),
    )
    @testset "$family $(nameof(preset)), uniform batch of cuDSS: $uniform" for (family, models) in pairs(families),
            preset in (MadNLP.ShiftedPreset, MadNLP.CondensedPreset), uniform in (true, false)

        options = (; preset, cudss_uniform_batch = uniform, print_level = MadNLP.ERROR)
        whole = madnlp(models; options...)
        for max_running in (8, 1)
            solver = MadNLPSolver(MadNLPTests.StackedModels(models, max_running); options...)
            for results in (madnlp(models; max_running, options...), MadNLP.solve!(solver), MadNLP.solve!(solver))
                @test all(same_result.(results, whole))
                # on the host: N results do not fill the device
                @test all(r -> all(f -> getfield(r, f) isa Vector{Float64}, vectors), results)
            end
        end
    end
    # With the deterministic mode of cuDSS, every bit is that of a batch of all: a start leaves nothing of the
    # instance before it in the linear solver, whose matching reads the values under ShiftedPreset.
    @testset "the same bits, $family $(nameof(preset)), $max_running at a time" for (family, models) in pairs(families),
            preset in (MadNLP.ShiftedPreset, MadNLP.CondensedPreset), max_running in (6, 2)

        options = (; preset, cudss_deterministic = true, print_level = MadNLP.ERROR)
        same_bits(r, s) = r.status == s.status && r.iter == s.iter && all(f -> isequal(Array(getfield(r, f)), Array(getfield(s, f))), vectors)
        @test all(same_bits.(madnlp(models; max_running, options...), madnlp(models; options...)))
    end
    @testset "failures and values that are not numbers $(nameof(preset))" for preset in (MadNLP.ShiftedPreset, MadNLP.CondensedPreset)
        options = (; preset, print_level = MadNLP.ERROR)
        models = families.regular[1:12]
        whole = madnlp(models; options...)
        # an objective that throws in the first or in a later evaluation, and a start that is not a number
        failing = [ThrowingModel(m, k == 2 ? 1 : k == 7 ? 5 : typemax(Int)) for (k, m) in enumerate(models)]
        copyto!(failing[4].meta.x0, fill(NaN, length(failing[4].meta.x0)))
        for max_running in (3, 1)
            foreach(m -> m.evals[] = 0, failing)
            results = madnlp(failing; max_running, options...)
            @test [r.status == MadNLP.SOLVE_SUCCEEDED for r in results] == [!(k in (2, 4, 7)) for k in 1:12]
            @test all(k -> k in (2, 4, 7) || same_result(results[k], whole[k]), 1:12)
        end
        copyto!(failing[4].meta.x0, fill(0.5, length(failing[4].meta.x0)))
    end
    # The memory is that of the columns: the results of an instance of this model take 0.8 MB.
    @testset "memory of the device, $name" for (name, batch) in (
            "a model of the batch API" => N -> (MadNLPTests.StackedModels(fill(ChainModels(20_000, 1)[1], N), 4), (;)),
            "a vector that builds its models" => N -> (ChainModels(20_000, N), (; max_running = 4)),
        )
        function used_memory(N)
            models, queue = batch(N)
            solver = MadNLPSolver(models; queue..., preset = MadNLP.ShiftedPreset, print_level = MadNLP.ERROR, max_iter = 3)
            results = MadNLP.solve!(solver)
            @test all(r -> r.status == MadNLP.MAXIMUM_ITERATIONS_EXCEEDED, results)
            return GC.@preserve solver results (GC.gc(); GC.gc(); CUDA.reclaim(); CUDA.used_memory())
        end
        used_memory(8)
        @test used_memory(100) <= used_memory(8) + 2^23
    end
end

# The options that the uniform batch does not have give each instance a solver of its own.
@testset "Options of cuDSS without a uniform batch" begin
    default = MadCore.default_options(MadCore.CUDSSSolver)
    @test MadCore.factorizes_batches(MadCore.CUDSSSolver, default)
    for (name, value) in (
            (:cudss_uniform_batch, false), (:cudss_deterministic, true), (:cudss_ir, 2),
            (:cudss_analysis_each_factorization, true), (:cudss_reanalyze_on_improve, true),
        )
        opt = deepcopy(default)
        setproperty!(opt, name, value)
        @test !MadCore.factorizes_batches(MadCore.CUDSSSolver, opt)
    end
end

# The factorizations of the members of a uniform batch of cuDSS: a member without the expected
# result is found by a search, and has the inertia or the failure of its matrix; the solves of each
# member are those of its matrix. The KKT matrices [W Jᵀ; J -I], W = diag(w) and J = [I 0], have
# the inertia (count(>(0), w), 0, count(<(0), w) + n_dual), and no principal minor near zero
# (|w| ≥ 2), in any pivot order; the tridiagonal matrices with the diagonal w and 1/2 beside it have
# no Cholesky factorization if some w < 0.
@testset "Searches of the uniform batch of cuDSS" begin
    np, nd, B = 6, 3, 20
    function kkt(w)
        K = zeros(np + nd, np + nd)
        for j in 1:np
            K[j, j] = w[j]
        end
        for i in 1:nd
            K[np + i, i] = K[i, np + i] = 1.0
            K[np + i, np + i] = -1.0
        end
        return K
    end
    tridiagonal(w) = [i == j ? w[i] : abs(i - j) == 1 ? 0.5 : 0.0 for i in 1:np, j in 1:np]
    # member b, with a negative entry of w if b is in `bad`
    weights(b, bad) = [b in bad && j == 1 + b % np ? -2.0 - b / B : 2.0 + b / B for j in 1:np]
    for (algorithm, matrix) in ((MadCore.LDL, kkt), (MadCore.CHOLESKY, tridiagonal))
        @testset "$algorithm" begin
            mats = [matrix(weights(b, ())) for b in 1:B]
            n, pattern = size(first(mats), 1), sparse(tril(first(mats)))
            A = MadCore.BatchCSC(CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(pattern), CUDA.zeros(Float64, nnz(pattern), B))
            opt = MadCore.default_options(MadCore.CUDSSSolver)
            opt.cudss_algorithm = algorithm
            algorithm == MadCore.LDL && MadCore.set_block_structure!(opt, np, nd)
            S = MadCore.create_linear_solver(MadCore.CUDSSSolver, A; opt)
            # the members factorized in each round, and those of them without the expected result
            rounds = ((1:B, ()), (1:12, (3, 4, 11)), (1:B, (2, 7, 8, 9, 15)), ([5, 9, 13, 17], (9, 13)), ([16, 17, 18, 19], (16, 18, 19)), ([4], (4,)))
            for (members, bad) in rounds
                for b in members
                    mats[b] = matrix(weights(b, bad))
                    copyto!(view(nonzeros(A), :, b), nonzeros(sparse(tril(mats[b]))))
                end
                M = MadCore.Mask([b in members for b in 1:B])
                MadCore.factorize!(S, M)
                for b in members
                    if algorithm == MadCore.LDL
                        λ = eigvals(Symmetric(mats[b]))
                        @test MadCore.is_factorized(S, b)
                        @test MadCore.inertia(S, b) == (count(>(0), λ), 0, count(<(0), λ))
                    else
                        @test MadCore.is_factorized(S, b) == !(b in bad)
                    end
                end
                X = CUDA.rand(Float64, n, B)
                R = Array(X)
                MadCore.solve!(S, X, MadCore.Mask(fill(true, B)))
                for b in 1:B
                    MadCore.is_factorized(S, b) && @test mats[b] * Array(X)[:, b] ≈ R[:, b] rtol = 1.0e-10
                end
            end
        end
    end
end
