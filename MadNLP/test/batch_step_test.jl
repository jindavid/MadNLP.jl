# The batched step stage (batch_step.jl): the line searches of the instances of a batch, run
# together, against the step stage of each instance. With the models and the helpers of the
# testset "Batched stages" of madnlp_test.jl.

# A family whose instances take the branches of the line search by their starting points.
# Newton's method overshoots on sqrt(1 + x^2) from |x| > 1, the more the larger |x| is: the line
# search backtracks. The equality row is linear, so that a trial step reduces its violation
# (no second order correction) unless it holds at the iterate. x - log(x) is not defined for
# x <= 0, where the full step leads from x > 2. The rows x4 <= 1 and x4 >= c have no common
# point for c > 1 (restoration), and leave x4 at 0 for c = -1.
function line_search_jump_model(c, x0)
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x[i = 1:4], start = x0[i])
    MadNLPTests.@constraint(m, x[1] - x[2] == 0)
    MadNLPTests.@constraint(m, x[4] <= 1)
    MadNLPTests.@constraint(m, x[4] >= c)
    MadNLPTests.@objective(m, Min, sqrt(1 + x[1]^2) + sqrt(1 + x[2]^2) + x[3] - log(x[3]) + 0.5 * x[4]^2)
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

# A batch model that counts the evaluations of its objectives and of its constraints. It is not
# a BatchedModels: each of its instances evaluates the batch (with one call) for its own point.
mutable struct CountingBatchModel{T, MT, M <: NLPModels.AbstractBatchNLPModel{T, MT}} <: NLPModels.AbstractBatchNLPModel{T, MT}
    const inner::M
    const meta::NLPModels.BatchNLPModelMeta{T, MT}
    obj::Int
    cons::Int
end
CountingBatchModel(inner::NLPModels.AbstractBatchNLPModel) = CountingBatchModel(inner, inner.meta, 0, 0)
NLPModels.obj!(m::CountingBatchModel, bx::AbstractMatrix, bf::AbstractVector) = (m.obj += 1; NLPModels.obj!(m.inner, bx, bf))
NLPModels.grad!(m::CountingBatchModel, bx::AbstractMatrix, bg::AbstractMatrix) = NLPModels.grad!(m.inner, bx, bg)
NLPModels.cons!(m::CountingBatchModel, bx::AbstractMatrix, bc::AbstractMatrix) = (m.cons += 1; NLPModels.cons!(m.inner, bx, bc))
NLPModels.jac_coord!(m::CountingBatchModel, bx::AbstractMatrix, bj::AbstractMatrix) = NLPModels.jac_coord!(m.inner, bx, bj)
NLPModels.hess_coord!(m::CountingBatchModel, bx::AbstractMatrix, by::AbstractMatrix, w::AbstractVector, bh::AbstractMatrix) =
    NLPModels.hess_coord!(m.inner, bx, by, w, bh)
NLPModels.jac_structure!(m::CountingBatchModel, rows::AbstractVector, cols::AbstractVector) =
    NLPModels.jac_structure!(m.inner, rows, cols)
NLPModels.hess_structure!(m::CountingBatchModel, rows::AbstractVector, cols::AbstractVector) =
    NLPModels.hess_structure!(m.inner, rows, cols)

# A model whose objective throws once `fail[]` is set.
struct FailingObjectiveModel{T, M <: NLPModels.AbstractNLPModel{T, Vector{T}}} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    inner::M
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
    fail::Base.RefValue{Bool}
end
FailingObjectiveModel(inner) = FailingObjectiveModel(inner, inner.meta, NLPModels.Counters(), Ref(false))
function NLPModels.obj(m::FailingObjectiveModel, x::AbstractVector)
    m.fail[] && error("the objective of this model is not available")
    return NLPModels.obj(m.inner, x)
end
NLPModels.grad!(m::FailingObjectiveModel, x::AbstractVector, g::AbstractVector) = NLPModels.grad!(m.inner, x, g)
NLPModels.cons!(m::FailingObjectiveModel, x::AbstractVector, c::AbstractVector) = NLPModels.cons!(m.inner, x, c)
NLPModels.jac_structure!(m::FailingObjectiveModel, I::AbstractVector{T}, J::AbstractVector{T}) where {T} =
    NLPModels.jac_structure!(m.inner, I, J)
NLPModels.jac_coord!(m::FailingObjectiveModel, x::AbstractVector, J::AbstractVector) = NLPModels.jac_coord!(m.inner, x, J)
NLPModels.hess_structure!(m::FailingObjectiveModel, I::AbstractVector{T}, J::AbstractVector{T}) where {T} =
    NLPModels.hess_structure!(m.inner, I, J)
NLPModels.hess_coord!(m::FailingObjectiveModel{T}, x, y, H::AbstractVector; obj_weight = one(T)) where {T} =
    NLPModels.hess_coord!(m.inner, x, y, H; obj_weight)

@testset "Batched step stage" begin
    # On `Array`s the batched step stage gives the results of the step stage of each instance
    # bit for bit (its sums and its trial points are there the calls of the line search of one
    # instance on the vectors of each instance), so the tests compare with `isequal`: the
    # results, the vectors of the storage and the scalars of the instances, with their filters
    # and their counters. The reductions and the broadcast that other arrays take in their
    # place are tested apart below, within the rounding of the sums.
    same(a, b) = a.status == b.status && a.iter == b.iter && isequal(a.objective, b.objective) &&
        isequal(a.solution, b.solution) && isequal(a.multipliers, b.multipliers) &&
        isequal(a.multipliers_L, b.multipliers_L) && isequal(a.multipliers_U, b.multipliers_U)
    counts(cnt) = (
        cnt.k, cnt.l, cnt.obj_cnt, cnt.con_cnt, cnt.obj_grad_cnt, cnt.con_jac_cnt, cnt.lag_hess_cnt,
        cnt.unsuccessful_iterate, cnt.restoration_cnt, cnt.acceptable_cnt, cnt.tiny_step,
    )
    watchdog(s) = s.watchdog === nothing ? nothing : (s.watchdog.in_watchdog, s.watchdog.shortened_iter, s.watchdog.trial_iter)
    state(s) = (
        s.status, s.mu, s.tau, s.alpha, s.alpha_z, s.ftype, copy(s.filter), s.theta_min, s.theta_max,
        s.inf_pr, s.obj_val, s.obj_val_trial, counts(s.cnt)..., watchdog(s),
    )
    started(model, x0) = (model.meta.x0 .= x0; model)
    start_all!(batch) = foreach(instance -> (MadNLP._reset_regions!(instance.cnt); MadNLP.guarded!(MadNLP.start!, instance)), batch.instances)
    step_work(batch) = batch.stages.work[:step]::MadNLP.BatchStepWork
    fallbacks(counts) = MadNLP.MadNLPCore.step_fallbacks(counts)
    presets = ((;), (; preset = MadNLP.ShiftedPreset), (; preset = MadNLP.CondensedPreset))
    quiet = (; print_level = MadNLP.ERROR)
    hs15 = [MadNLPTests.HS15Model(; x0 = x0, dense = false) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])]
    nonconvex = [started(nonconvex_jump_model(), x0) for x0 in ([0.1, 0.1], [0.5, -0.3], [-0.2, 0.4])]
    infeasible = [started(infeasible_jump_model(), x0) for x0 in ([1.0, 1.0], [0.5, 2.0], [2.0, 0.5])]
    fixed_max = [fixed_max_jump_model(x0) for x0 in ([0.5, 0.5, 0.5, 0.5], [1.5, 0.0, -1.0, 0.2], [-1.0, 0.0, 1.0, 1.0])]
    chain = [
        started(MadNLP.PrecompileChainModel(100, Float64[]; fixed = true), 0.5 .+ a .* sin.(1:100))
            for a in (0.0, 0.3, 0.45, -0.2)
    ]
    mixed = [
        masked_jump_model(c, x0) for (c, x0) in
            ((0.5, [1.0, 1.0]), (0.5, [0.6, 0.2]), (3.0, [1.0, 1.0]), (0.5, [0.0, 0.0]), (0.5, [30.0, -20.0]))
    ]
    families = (hs15, nonconvex, infeasible, fixed_max, chain, mixed)

    # Two batches of `models`, with batched stages and looping over its instances, swept
    # together: after every sweep the vectors and the scalars of their instances are equal.
    # `setup` prepares each batch, `each_sweep(batched, looped)` runs after every sweep. Returns
    # the two batches and the first sweeps at which their vectors and their scalars differ (0:
    # never).
    function swept(each_sweep, models; setup = identity, options...)
        bm = MadNLP.BatchedModels(models)
        batched = setup(MadNLPBatchSolver(bm; batch_stages = true, quiet..., options...))
        looped = setup(MadNLPBatchSolver(bm; batch_stages = false, quiet..., options...))
        slots, reference = batched.storage.slots, looped.storage.slots
        # the two batches are built alike: the entries that their construction leaves undefined are made equal
        foreach(copyto!, reference, slots)
        start_all!(batched)
        start_all!(looped)
        sweeps, vectors_differ, scalars_differ = 0, 0, 0
        while any(MadNLP.is_running, looped.instances) || any(MadNLP.is_running, batched.instances)
            MadNLP.sweep!(batched)
            MadNLP.sweep!(looped)
            sweeps += 1
            vectors_differ == 0 && !all(splat(isequal), zip(slots, reference)) && (vectors_differ = sweeps)
            scalars_differ == 0 && !all(isequal(state(a), state(b)) for (a, b) in zip(batched.instances, looped.instances)) &&
                (scalars_differ = sweeps)
            each_sweep(batched, looped)
        end
        return batched, looped, sweeps, vectors_differ, scalars_differ
    end

    # End to end: the instances of a batch with batched stages follow the solves of the batch
    # that loops over its instances, and their own solves, with the counters of their line
    # searches.
    for models in families, options in presets
        bm = MadNLP.BatchedModels(models)
        batch = MadNLPBatchSolver(bm; batch_stages = true, quiet..., options...)
        results = solve!(batch)
        looped = madnlp(bm; batch_stages = false, quiet..., options...)
        singles = [madnlp(model; quiet..., options...) for model in models]
        @test all(splat(same), zip(results, looped))
        @test all(splat(same), zip(results, singles))
        @test all(counts(r.counters) == counts(l.counters) == counts(s.counters) for (r, l, s) in zip(results, looped, singles))
        # line searches ran batched
        @test step_work(batch).totals.batched > 0
    end

    # Sweep by sweep: after every sweep, the vectors and the scalars of the instances of the
    # batch with batched stages (step lengths, type of the step, filter, counters, state of the
    # watchdog) are those of the batch that loops over its instances.
    for models in families, options in presets
        consistent = true
        batched, looped, sweeps, vectors_differ, scalars_differ = swept(models; options...) do batched, looped
            work = step_work(batched)
            # the paths of the instances in the step stage of this sweep, and their counts
            consistent &= work.counts.batched == count(==(:batched), work.path)
            consistent &= fallbacks(work.counts) == count(path -> path != :batched && path != :idle, work.path)
            consistent &= all(s.ftype in ("f", "h") && s.cnt.l >= 1 for (s, path) in zip(batched.instances, work.path) if path == :batched)
            consistent &= work.counts.rounds >= maximum((s.cnt.l for (s, path) in zip(batched.instances, work.path) if path == :batched); init = 0)
        end
        @test sweeps > 1 && !any(MadNLP.is_running, batched.instances)
        @test vectors_differ == 0
        @test scalars_differ == 0
        @test consistent
    end

    # The branches of the line search that are not batched: the instances that take one run the
    # step stage of one instance, while the others stay in the batched line search. The
    # instances of one batch take, by their starting points: full steps (1), one to three
    # shortened trial steps (2 to 4), a second order correction (5: its equality row holds at
    # the starting point, so the rejected full step does not reduce its violation), a trial
    # point that is not finite (6), tiny steps (7 starts at the solution), a line search that
    # fails, then the restoration phase (8), and the watchdog (9, by the options of that
    # instance).
    gap = 5.0e-5
    branches = [
        line_search_jump_model(c, x0) for (c, x0) in (
                (-1.0, [0.5, 0.5 + gap, 1.0, 0.0]), (-1.0, [1.2, 1.2 + gap, 1.0, 0.0]), (-1.0, [2.0, 2.0 + gap, 1.0, 0.0]),
                (-1.0, [3.0, 3.0 + gap, 1.0, 0.0]), (-1.0, [3.0, 3.0, 1.0, 0.0]), (-1.0, [0.5, 0.5 + gap, 3.0, 0.0]),
                (-1.0, [0.0, 0.0, 1.0, 0.0]), (3.0, [0.5, 0.5 + gap, 1.0, 0.0]), (-1.0, [0.6, 0.6 + gap, 1.0, 0.0]),
            )
    ]
    watch(batch) = (batch.instances[9].opt.watchdog_shortened_iter_trigger = 0; batch)
    for options in presets
        paths, trials, rounds = Vector{Symbol}[], Vector{Int}[], Int[]
        batched, looped, sweeps, vectors_differ, scalars_differ = swept(branches; setup = watch, options...) do batched, looped
            work = step_work(batched)
            push!(paths, copy(work.path))
            push!(trials, [instance.cnt.l for instance in batched.instances])
            push!(rounds, work.counts.rounds)
        end
        @test vectors_differ == 0
        @test scalars_differ == 0
        @test all(a.status == b.status && counts(a.cnt) == counts(b.cnt) for (a, b) in zip(batched.instances, looped.instances))
        @test [instance.status for instance in batched.instances] ==
            [b == 8 ? MadNLP.INFEASIBLE_PROBLEM_DETECTED : MadNLP.SOLVE_SUCCEEDED for b in eachindex(branches)]
        # the first sweep: each instance on its path, in as many rounds as the longest of the
        # batched line searches
        @test paths[1] == [:batched, :batched, :batched, :batched, :second_order, :non_finite, :tiny_step, :batched, :watchdog]
        @test trials[1][1:4] == [1, 2, 3, 4] && rounds[1] == 4
        taken(b) = Set(path[b] for path in paths)
        @test :restoration in taken(8)
        @test :watchdog in taken(9) && issubset(taken(9), (:watchdog, :idle))
        totals = step_work(batched).totals
        @test totals.batched + fallbacks(totals) == sum(count(!=(:idle), path) for path in paths)
        @test totals.batched == sum(count(==(:batched), path) for path in paths) > fallbacks(totals) - totals.watchdog - totals.tiny_step
        @test all(reason -> getfield(totals, reason) == sum(count(==(reason), path) for path in paths), MadNLP.MadNLPCore.STEP_FALLBACKS)
    end

    # Backtracking in rounds: the instances that are still searching share one evaluation of
    # the batch model per round, so a stage evaluates it as many times as the instance that
    # backtracks the most needs trial points, not as many as all instances together. An
    # instance that runs the step stage of one instance evaluates the batch for its own trial
    # points, each counted once: those of the rounds that it took part in are not counted.
    sweep_stages!(f, batch) = begin
        foreach(instance -> instance.cnt.ended = false, batch.instances)
        MadNLP.regular_stage!(MadNLP.evaluate_stage!, batch)
        MadNLP.regular_stage!(MadNLP.direction_stage!, batch)
        f()
        MadNLP.regular_stage!(MadNLP.update_stage!, batch)
        MadNLP.foreach_instance(instance -> MadNLP.guarded!(MadNLP.restoration_step!, instance), batch)
    end
    for options in presets
        counting = CountingBatchModel(MadNLP.BatchedModels(branches[1:4]))
        batch = MadNLPBatchSolver(counting; batch_stages = true, quiet..., options...)
        start_all!(batch)
        sweep_stages!(batch) do
            evaluations = (counting.obj, counting.cons)
            MadNLP.regular_stage!(MadNLP.step_stage!, batch)
            @test all(==(:batched), step_work(batch).path)
            trials = [instance.cnt.l for instance in batch.instances]
            @test trials == [1, 2, 3, 4]
            @test counting.obj - evaluations[1] == counting.cons - evaluations[2] == step_work(batch).counts.rounds == maximum(trials) < sum(trials)
        end

        counting = CountingBatchModel(MadNLP.BatchedModels(branches))
        batch = watch(MadNLPBatchSolver(counting; batch_stages = true, quiet..., options...))
        start_all!(batch)
        exact, alone_evaluations = true, 0
        while any(MadNLP.is_running, batch.instances)
            sweep_stages!(batch) do
                evaluations = (counting.obj, counting.cons)
                own = [(instance.cnt.obj_cnt, instance.cnt.con_cnt) for instance in batch.instances]
                MadNLP.regular_stage!(MadNLP.step_stage!, batch)
                work = step_work(batch)
                taken = [(instance.cnt.obj_cnt - o, instance.cnt.con_cnt - c) for (instance, (o, c)) in zip(batch.instances, own)]
                together = [b for (b, path) in enumerate(work.path) if path == :batched]
                alone = [b for (b, path) in enumerate(work.path) if path != :batched && path != :idle]
                # the instances of the batched line search count their trial points
                exact &= all(b -> taken[b] == (batch.instances[b].cnt.l, batch.instances[b].cnt.l), together)
                exact &= work.counts.rounds >= maximum(b -> batch.instances[b].cnt.l, together; init = 0)
                # the evaluations of the batch model: the rounds, and those of the other instances
                exact &= counting.obj - evaluations[1] == work.counts.rounds + sum(b -> taken[b][1], alone; init = 0)
                exact &= counting.cons - evaluations[2] == work.counts.rounds + sum(b -> taken[b][2], alone; init = 0)
                alone_evaluations += sum(b -> taken[b][1], alone; init = 0)
            end
        end
        @test exact && alone_evaluations > 0
        looped = watch(MadNLPBatchSolver(MadNLP.BatchedModels(branches); batch_stages = false, quiet..., options...))
        solve!(looped)
        @test all(
            a.status == b.status && counts(a.cnt) == counts(b.cnt) && isequal(MadNLP.full(a.x), MadNLP.full(b.x))
                for (a, b) in zip(batch.instances, looped.instances)
        )
    end

    # Masking: the step stage leaves the vectors of the instances that it does not run as they
    # are (instances that have finished, that failed, or that are in the restoration phase).
    for options in presets
        batch = MadNLPBatchSolver(MadNLP.BatchedModels(mixed); batch_stages = true, quiet..., options...)
        B = length(mixed)
        columns(instances) = [reshape(slot, :, B)[:, b] for slot in batch.storage.slots, b in instances]
        start_all!(batch)
        untouched, checked, in_restoration = true, 0, false
        while any(MadNLP.is_running, batch.instances)
            # the stages of sweep!
            foreach(instance -> instance.cnt.ended = false, batch.instances)
            MadNLP.regular_stage!(MadNLP.evaluate_stage!, batch)
            MadNLP.regular_stage!(MadNLP.direction_stage!, batch)
            idle = [b for (b, s) in enumerate(batch.instances) if !(s.status == MadNLP.REGULAR && !s.cnt.ended)]
            in_restoration |= any(b -> batch.instances[b].status in (MadNLP.RESTORE, MadNLP.ROBUST), idle)
            before, scalars = columns(idle), [state(batch.instances[b]) for b in idle]
            MadNLP.regular_stage!(MadNLP.step_stage!, batch)
            untouched &= isequal(columns(idle), before) && isequal([state(batch.instances[b]) for b in idle], scalars)
            untouched &= all(b -> step_work(batch).path[b] == :idle, idle)
            checked += length(idle)
            MadNLP.regular_stage!(MadNLP.update_stage!, batch)
            MadNLP.foreach_instance(instance -> MadNLP.guarded!(MadNLP.restoration_step!, instance), batch)
        end
        @test untouched && checked > 0 && in_restoration
        @test [instance.status for instance in batch.instances] == [madnlp(model; quiet..., options...).status for model in mixed]
    end

    # The time of the batched line search and of its evaluations is shared between its instances.
    batch = MadNLPBatchSolver(MadNLP.BatchedModels(nonconvex); batch_stages = true, quiet...)
    solve!(batch)
    @test fallbacks(step_work(batch).totals) == 0
    @test all(instance -> instance.cnt.line_search_time > 0 && instance.cnt.eval_cons_time > 0, batch.instances)
    @test batch.stages.cnt.line_search_time == batch.stages.cnt.eval_obj_time == batch.stages.cnt.eval_cons_time == 0

    # With a batch linear solver, the instances that leave the batched line search run their
    # step stages as tasks, whose linear solves (second order corrections) run together. And
    # with a batch model that is evaluated through the batch API only.
    for (models, options) in ((hs15, presets[1]), (nonconvex, presets[3]), (mixed, presets[2]))
        bm = MadNLP.BatchedModels(models)
        batch = MadNLPBatchSolver(bm; batch_stages = true, batch_linear_solver = MadNLP.LoopBatchSolver, quiet..., options...)
        results = solve!(batch)
        @test all(splat(same), zip(results, madnlp(bm; batch_stages = false, batch_linear_solver = MadNLP.LoopBatchSolver, quiet..., options...)))
        @test all(same(result, madnlp(model; quiet..., options...)) for (model, result) in zip(models, results))
        fm = ForwardingBatchModel(bm)
        batch = MadNLPBatchSolver(fm; batch_stages = true, quiet..., options...)
        results = solve!(batch)
        @test all(splat(same), zip(results, madnlp(fm; batch_stages = false, quiet..., options...)))
        @test all(same(result, madnlp(model; quiet..., options...)) for (model, result) in zip(models, results))
        @test step_work(batch).totals.batched > 0
    end

    # An exception raised by the batch model at the trial points stops the instance that raises
    # it only: the instances of the round leave the batched line search, and each evaluates its
    # own model in the step stage of one instance.
    for options in presets[[1, 3]]
        outcomes = map((true, false)) do batch_stages
            models = [FailingObjectiveModel(MadNLPTests.HS15Model(; x0 = x0, dense = false)) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])]
            callback = InstanceCallback(Tuple{Int, Int}[], (b, k) -> (b == 2 && k == 2 && (models[2].fail[] = true); true))
            batch = MadNLPBatchSolver(
                MadNLP.BatchedModels(models); batch_stages, intermediate_callback = callback, rethrow_error = false, quiet..., options...,
            )
            results = solve!(batch)
            results, [counts(instance.cnt) for instance in batch.instances], batch
        end
        @test all(splat(same), zip(outcomes[1][1], outcomes[2][1]))
        @test outcomes[1][2] == outcomes[2][2]
        @test [r.status for r in outcomes[1][1]] == [MadNLP.SOLVE_SUCCEEDED, MadNLP.INTERNAL_ERROR, MadNLP.SOLVE_SUCCEEDED]
        @test outcomes[1][1][2].iter == 2
        @test step_work(outcomes[1][3]).totals.evaluation > 0
    end

    # The operations that arrays other than `Array`s take in place of the calls of the line
    # search of one instance, called here on `Array`s: the sums as reductions over the rows,
    # within the rounding of sums of n terms (n eps relative to the sum of their magnitudes), and
    # the trial points as a broadcast, which rounds each entry once (a fused multiply-add where
    # the processor has one) where `axpy!` rounds it once or twice.
    core = MadNLP.MadNLPCore
    for options in presets
        batch = MadNLPBatchSolver(MadNLP.BatchedModels(chain); batch_stages = true, quiet..., options...)
        B = length(chain)
        start_all!(batch)
        foreach(_ -> MadNLP.sweep!(batch), 1:3)
        foreach(instance -> instance.cnt.ended = false, batch.instances)
        MadNLP.regular_stage!(MadNLP.evaluate_stage!, batch)
        MadNLP.regular_stage!(MadNLP.direction_stage!, batch)
        @test all(instance -> instance.status == MadNLP.REGULAR, batch.instances)
        stages, work = batch.stages, step_work(batch)
        a, wa, R, RH, S = stages.arrays, work.arrays, work.reductions, work.reductions_host, stages.scalars_host
        # trial steps within the bounds, for the instances 1, 2 and 4
        set = [1, 2, 4]
        alphas = map(batch.instances, (0.37, 1.0, 0.5, 1.0e-3)) do s, fraction
            fraction * MadNLP.get_alpha_max(MadNLP.full(s.x), MadNLP.full(s.xl), MadNLP.full(s.xu), MadNLP.primal(s.d), s.tau)
        end
        core.activate_set!(stages, set)
        @test stages.active == set && stages.mask_host == [true, true, false, true] && Array(stages.mask) == [true true false true]
        for (b, s) in enumerate(batch.instances)
            S[1, b], S[2, b], S[3, b] = alphas[b], s.tau, s.mu
        end
        copyto!(stages.scalars, S)
        # the sums at the iterates
        within(x, y, n, scale) = abs(x - y) <= n * eps() * scale
        invoke(core.reduce_iterate_sums!, Tuple{AbstractMatrix, MadNLP.BatchStages, MadNLP.BatchStepWork}, R, stages, work)
        copyto!(RH, R)
        for b in set
            s = batch.instances[b]
            n = length(MadNLP.full(s.x))
            theta, varphi, varphi_d, d_norm =
                invoke(core.iterate_measures, Tuple{AbstractMatrix, Matrix, Int, MadNLP.AbstractMadNLPSolver}, R, RH, b, s)
            theta_one, varphi_one, varphi_d_one, _ = core.iterate_measures(R, RH, b, s)
            @test theta_one == MadNLP.get_theta(s.c) && varphi_one == MadNLP.get_varphi(s)
            barrier = sum(abs, s.mu .* log.(s.x_lr .- s.xl_r)) + sum(abs, s.mu .* log.(s.xu_r .- s.x_ur))
            x, xl, xu, d = MadNLP.full(s.x), MadNLP.full(s.xl), MadNLP.full(s.xu), MadNLP.primal(s.d)
            slope = sum(abs, (MadNLP.full(s.f) .- s.mu ./ (x .- xl) .+ s.mu ./ (xu .- x)) .* d)
            @test within(theta, theta_one, length(s.c), theta_one)
            @test within(varphi, varphi_one, s.nlb + s.nub + 2, abs(s.obj_val) + barrier)
            @test within(varphi_d, varphi_d_one, n, slope)
            @test within(d_norm, norm(d), n, norm(d))
            @test core.direction_norm(R, work.searches[b], s) == norm(d)
        end
        # the trial points
        X = copy(a.x_trial)
        invoke(core.trial_points!, Tuple{AbstractMatrix, Any, MadNLP.BatchStages, MadNLP.BatchStepWork}, a.x_trial, batch, stages, work)
        broadcasted = copy(a.x_trial)
        copyto!(a.x_trial, X)
        core.trial_points!(a.x_trial, batch, stages, work)
        for (b, s) in enumerate(batch.instances)
            x, d = MadNLP.full(s.x), MadNLP.primal(s.d)
            expected = b == 3 ? X[:, b] : axpy!(alphas[b], d, copy(x))
            @test isequal(a.x_trial[:, b], expected)
            b == 3 ? (@test isequal(broadcasted[:, b], expected)) :
                (@test all(abs.(broadcasted[:, b] .- expected) .<= eps() .* (abs.(x) .+ abs.(alphas[b] .* d))))
        end
        # the objectives and the constraints of the callback at the trial points
        C = copy(a.c_trial)
        @test core.evaluate_trial_points!(batch, stages, work)
        for (b, s) in enumerate(batch.instances)
            if b == 3
                @test isequal(a.c_trial[:, b], C[:, b])
            else
                c = MadNLP.eval_cons_callback!(s.cb, MadNLP.variable(s.x_trial), similar(s.c))
                view(c, s.ind_ineq) .-= MadNLP.slack(s.x_trial)
                c .-= s.rhs
                @test isequal(a.c_trial[:, b], c)
                @test core.callback_objective(s, work.obj[b]) == MadNLP.eval_f_callback(s.cb, MadNLP.variable(s.x_trial))
            end
        end
        # the measures of the trial points
        invoke(core.trial_measures!, Tuple{AbstractMatrix, Any, MadNLP.BatchStages, MadNLP.BatchStepWork}, R, batch, stages, work)
        reduced = [(search.obj_trial, search.theta_trial, search.varphi_trial) for search in work.searches]
        core.trial_measures!(R, batch, stages, work)
        for b in set
            s, search = batch.instances[b], work.searches[b]
            @test search.theta_trial == MadNLP.get_theta(s.c_trial)
            barrier = sum(abs, s.mu .* log.(s.x_trial_lr .- s.xl_r)) + sum(abs, s.mu .* log.(s.xu_r .- s.x_trial_ur))
            @test reduced[b][1] == search.obj_trial
            @test within(reduced[b][2], search.theta_trial, length(s.c), search.theta_trial)
            @test within(reduced[b][3], search.varphi_trial, s.nlb + s.nub + 2, abs(search.obj_trial) + barrier)
        end
    end
end
