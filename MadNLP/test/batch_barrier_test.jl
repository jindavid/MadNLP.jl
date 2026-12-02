# The batched barrier update and step setup (MadNLPCore/src/IPM/batch_barrier.jl): the barrier
# rules of the instances of a batch and the setup of their steps, run together at the start of
# the batched direction stage, against the functions of one instance. The models are those of
# the batch tests of madnlp_test.jl, which defines them, and the linear solver that fails on
# demand is that of batch_direction_test.jl; the batches share a `LoopBatchSolver`, whose
# members factorize and solve with their own linear solvers.

# A batch linear solver that counts its calls: a `LoopBatchSolver` behind members of its own,
# so that the calls for single members (`factorize_members!` and `solve_members!`, which the
# linear solver of an instance makes for the code of one instance) are told from the batched
# ones (`factorize_batch!` and `solve_batch!`).
mutable struct LinearSolverCalls
    factorize_members::Int
    solve_members::Int
    factorize_batch::Int
    solve_batch::Int
end
struct CountingBatchSolver{T} <: MadNLP.MadCore.AbstractBatchLinearSolver{T}
    scheduler::MadNLP.MadCore.BatchScheduler
    inner::MadNLP.MadCore.LoopBatchSolver{T}
    members::Vector{MadNLP.MadCore.BatchMemberSolver}
    calls::LinearSolverCalls
end
CountingBatchSolver{T}(scheduler::MadNLP.MadCore.BatchScheduler) where {T} = CountingBatchSolver{T}(
    scheduler, MadNLP.MadCore.LoopBatchSolver{T}(scheduler), MadNLP.MadCore.BatchMemberSolver[], LinearSolverCalls(0, 0, 0, 0),
)
function MadNLP.MadCore.add_member!(batch::CountingBatchSolver, linear_solver, A; kwargs...)
    inner = MadNLP.MadCore.add_member!(batch.inner, linear_solver, A; kwargs...)
    push!(batch.members, MadNLP.MadCore.BatchMemberSolver(batch, inner.index))
    return last(batch.members)
end
function MadNLP.MadCore.factorize_members!(batch::CountingBatchSolver, members)
    batch.calls.factorize_members += 1
    return MadNLP.MadCore.factorize_members!(batch.inner, members)
end
function MadNLP.MadCore.solve_members!(batch::CountingBatchSolver, members)
    batch.calls.solve_members += 1
    return MadNLP.MadCore.solve_members!(batch.inner, members)
end
function MadNLP.MadCore.factorize_batch!(batch::CountingBatchSolver, active::AbstractVector{<:Integer})
    batch.calls.factorize_batch += 1
    return MadNLP.MadCore.factorize_batch!(batch.inner, active)
end
function MadNLP.MadCore.solve_batch!(batch::CountingBatchSolver, X::AbstractMatrix, active::AbstractVector{<:Integer})
    batch.calls.solve_batch += 1
    MadNLP.MadCore.solve_batch!(batch.inner, X, active)
    # an exception for one member is that of the member of this solver
    for b in active
        e = MadNLP.MadCore.take_error!(batch.inner.members[b])
        e === nothing || (batch.members[b].error = e)
    end
    return X
end
MadNLP.MadCore.batch_values(batch::CountingBatchSolver) = MadNLP.MadCore.batch_values(batch.inner)
MadNLP.MadCore.has_member_inertia(::CountingBatchSolver) = true
MadNLP.MadCore.is_inertia(batch::CountingBatchSolver) = MadNLP.MadCore.is_inertia(batch.inner)
MadNLP.MadCore.inertia(batch::CountingBatchSolver, member::MadNLP.MadCore.BatchMemberSolver) = MadNLP.MadCore.inertia(batch.inner, member)
MadNLP.MadCore.improve!(batch::CountingBatchSolver, member::MadNLP.MadCore.BatchMemberSolver) = MadNLP.MadCore.improve!(batch.inner, member)
MadNLP.MadCore.is_factorized(batch::CountingBatchSolver, member::MadNLP.MadCore.BatchMemberSolver) =
    MadNLP.MadCore.is_factorized(batch.inner, member)
MadNLP.MadCore.analyze!(batch::CountingBatchSolver, member::MadNLP.MadCore.BatchMemberSolver) = MadNLP.MadCore.analyze!(batch.inner, member)
MadNLP.MadCore.introduce(batch::CountingBatchSolver) = MadNLP.MadCore.introduce(batch.inner)

# A barrier rule without a batched twin: the monotone rule, under another type.
Base.@kwdef mutable struct PlainMonotoneUpdate{T} <: MadNLP.MadNLPCore.AbstractBarrierUpdate{T}
    mu_init::T = 1.0e-1
    mu_min::T = 1.0e-11
    mu_superlinear_decrease_power::T = 1.5
    mu_linear_decrease_factor::T = 0.2
end
MadNLP.MadNLPCore.update_barrier!(barrier::PlainMonotoneUpdate{T}, solver::MadNLP.AbstractMadNLPSolver{T}, sc::T) where {T} =
    MadNLP.MadNLPCore._update_monotone!(barrier, solver, sc)

@testset "Batched barrier update and step setup" begin
    IPM = MadNLP.MadNLPCore
    # On `Array`s the batched barrier update and step setup give the results of the functions
    # of one instance bit for bit: their broadcasts are the elementwise operations of one
    # instance, their maxima and minima are exact, their sums are the calls of the code of one
    # instance on the vectors of each instance, and the solves are those of the batched
    # direction stage. So the tests compare with `isequal` (NaN equals NaN, 0.0 differs from
    # -0.0), except where the batched evaluate stage rounds otherwise (the sums of the scalings
    # of inf_du and inf_compl, see the tests of the batched stages). The reductions that other
    # arrays take in place of these sums are tested apart below, within their rounding.
    same(a, b) = a.status == b.status && a.iter == b.iter && isequal(a.objective, b.objective) &&
        isequal(a.solution, b.solution) && isequal(a.multipliers, b.multipliers) &&
        isequal(a.multipliers_L, b.multipliers_L) && isequal(a.multipliers_U, b.multipliers_U)
    counts(cnt) = (
        cnt.k, cnt.l, cnt.con_jac_cnt, cnt.lag_hess_cnt, cnt.obj_grad_cnt, cnt.obj_cnt, cnt.con_cnt, cnt.acceptable_cnt,
        cnt.factorization_cnt, cnt.symbolic_cnt, cnt.backsolve_cnt, cnt.triangular_solve_cnt, cnt.kkt_mul_cnt, cnt.restoration_cnt,
        cnt.unsuccessful_iterate, cnt.tiny_step,
    )
    started(model, x0) = (model.meta.x0 .= x0; model)
    quiet = (; print_level = MadNLP.ERROR)
    loop = (; batch_linear_solver = MadNLP.LoopBatchSolver)
    hs15() = [MadNLPTests.HS15Model(; x0 = x0, dense = false) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])]
    # instances with inertia corrections (nonconvex) and with the restoration phase (infeasible)
    nonconvex() = [started(nonconvex_jump_model(), x0) for x0 in ([0.1, 0.1], [0.5, -0.3], [-0.2, 0.4], [1.2, 0.1])]
    infeasible() = [started(infeasible_jump_model(), x0) for x0 in ([1.0, 1.0], [0.5, 2.0], [2.0, 0.5])]
    # a maximization problem with a fixed variable and an equality constraint, and a larger problem
    fixed_max() = [fixed_max_jump_model(x0) for x0 in ([0.5, 0.5, 0.5, 0.5], [1.5, 0.0, -1.0, 0.2], [-1.0, 0.0, 1.0, 1.0])]
    chain() = [
        started(MadNLP.PrecompileChainModel(100, Float64[]; fixed = true), 0.5 .+ a .* sin.(1:100))
            for a in (0.0, 0.3, 0.45, -0.2)
    ]
    # instances that finish at different iterations, one in the restoration phase, one that
    # fails at its starting point
    mixed() = [
        masked_jump_model(c, x0) for (c, x0) in
            ((0.5, [1.0, 1.0]), (0.5, [0.6, 0.2]), (3.0, [1.0, 1.0]), (0.5, [0.0, 0.0]), (0.5, [30.0, -20.0]))
    ]
    families = (hs15(), nonconvex(), infeasible(), fixed_max(), chain(), mixed())
    condensed = (; preset = MadNLP.CondensedPreset)
    shifted = (; preset = MadNLP.ShiftedPreset, iterator = MadNLP.RichardsonIterator)
    # The options under which the barrier update and the step setup run batched: those of the
    # batched direction stage. The condensed KKT system (CondensedPreset), the augmented one
    # with the scaled and shifted factorization (ShiftedPreset under Richardson refinement) and
    # with the default options, each with the monotone, the quality-function (the rule of the
    # two presets) and the LOQO barrier rule; and a scaling of the factorization whose vectors
    # exchange their roles an odd number of times. Each is a function: a barrier rule keeps
    # the state of a solve.
    configurations = (
        () -> condensed, () -> (; condensed..., barrier = MadNLP.MonotoneUpdate()), () -> (; condensed..., barrier = MadNLP.LOQOUpdate()),
        () -> shifted, () -> (; shifted..., barrier = MadNLP.MonotoneUpdate()), () -> (; shifted..., barrier = MadNLP.LOQOUpdate()),
        () -> (;), () -> (; barrier = MadNLP.QualityFunctionUpdate()), () -> (; barrier = MadNLP.LOQOUpdate()),
        () -> (; condensed..., kkt_scaler = MadNLP.MaxNormScaler()),
    )
    # A batch with batched stages, and its twin whose barrier updates and step setups run
    # instance by instance, with the functions of one instance.
    batched_batch(models; options...) = MadNLPBatchSolver(MadNLP.BatchedModels(models); batch_stages = true, loop..., quiet..., options...)
    function instance_batch(models; options...)
        local batch = batched_batch(models; options...)
        batch.stages.work[:barrier] = nothing
        return batch
    end
    direction_work(batch) = IPM.direction_work!(batch, batch.stages)::IPM.DirectionWork
    barrier_work(batch) = IPM.barrier_work!(batch, batch.stages, direction_work(batch))::IPM.BarrierWork
    tally(calls) = Tuple(getfield(calls, f) for f in fieldnames(typeof(calls)))
    # the calls of each of `counters` since `before`, their tallies then
    since(before, counters...) = map((counter, tallied) -> tally(counter) .- tallied, counters, before)
    start_all!(batch) = foreach(instance -> (MadNLP._reset_regions!(instance.cnt); MadNLP.guarded!(MadNLP.start!, instance)), batch.instances)
    # The stages of a sweep of `batch` (sweep!), with `direction()` for its direction stage
    function sweep_stages!(direction, batch)
        foreach(instance -> instance.cnt.ended = false, batch.instances)
        MadNLP.regular_stage!(MadNLP.evaluate_stage!, batch)
        direction()
        MadNLP.regular_stage!(MadNLP.step_stage!, batch)
        MadNLP.regular_stage!(MadNLP.update_stage!, batch)
        MadNLP.foreach_instance(instance -> MadNLP.guarded!(MadNLP.restoration_step!, instance), batch)
        return
    end
    direction_stage!(batch) = MadNLP.regular_stage!(MadNLP.direction_stage!, batch)

    # The single solves are not a reference for one of these batches: the chain model, which
    # has a fixed variable, under the default options with the quality-function rule. The
    # callback of one instance sets the point at which it evaluates the model only if its norm
    # is not that of the last point (`update_x!` of the handler of the fixed variables), and
    # after a step too small to change the norm it evaluates the model at the point before the
    # step: here the solve of one instance takes the objective and the constraints of a trial
    # point at the iterate, and with them a second order correction. The batched evaluations
    # are at the points themselves, so a batch with batched stages leaves the single solve
    # there, with the batched barrier update as without it. Both end at the same solution.
    stale(options, models) = options === configurations[8] && models === families[5]
    near(a, b) = a.status == b.status && isapprox(a.objective, b.objective; rtol = 1.0e-8) && isapprox(a.solution, b.solution; rtol = 1.0e-6)

    # End to end: the instances of a batch with the batched barrier update and step setup
    # follow the solves of the batch that runs them instance by instance, of the batch that
    # loops over its instances in every stage, and their own solves, with the same counters.
    for options in configurations, models in families
        batch = batched_batch(models; options()...)
        @test IPM.direction_stage_obstacle(batch) === nothing
        results = solve!(batch)
        calls = direction_work(batch).calls
        @test barrier_work(batch).calls.updates > 0 && calls.barrier_fallbacks == 0 && calls.setup_fallbacks == 0
        reference = instance_batch(models; options()...)
        expected = solve!(reference)
        calls = direction_work(reference).calls
        @test calls.barrier_fallbacks == calls.setup_fallbacks > 0
        looped = madnlp(MadNLP.BatchedModels(models); batch_stages = false, loop..., quiet..., options()...)
        singles = [madnlp(model; quiet..., options()...) for model in models]
        @test all(splat(same), zip(results, expected))
        @test all(counts(r.counters) == counts(e.counters) for (r, e) in zip(results, expected))
        @test all(splat(same), zip(looped, singles))
        @test all(counts(l.counters) == counts(s.counters) for (l, s) in zip(looped, singles))
        if stale(options, models)
            @test all(splat(near), zip(results, singles))
        else
            @test all(splat(same), zip(results, singles))
            @test all(counts(r.counters) == counts(s.counters) for (r, s) in zip(results, singles))
        end
    end
    # ShiftedPreset as it is refines with GMRES: its direction stage loops over the instances,
    # barrier update and step setup included, and the batch follows the single solves.
    for models in (hs15(), nonconvex())
        batch = batched_batch(models; preset = MadNLP.ShiftedPreset)
        results = solve!(batch)
        @test IPM.direction_work!(batch, batch.stages) === nothing && !haskey(batch.stages.work, :barrier)
        @test all(same(result, madnlp(model; quiet..., preset = MadNLP.ShiftedPreset)) for (model, result) in zip(models, results))
    end
    # The adaptive rules without their progress test (`globalization = false`) stay in their
    # free mode.
    ungated = (
        () -> (; condensed..., barrier = MadNLP.QualityFunctionUpdate(globalization = false)),
        () -> (; barrier = MadNLP.LOQOUpdate(globalization = false)),
    )
    for options in ungated, models in (hs15(), fixed_max())
        batch = batched_batch(models; options()...)
        results = solve!(batch)
        @test all(splat(same), zip(results, solve!(instance_batch(models; options()...))))
        @test all(same(result, madnlp(model; quiet..., options()...)) for (model, result) in zip(models, results))
        @test all(instance -> instance.opt.barrier.free_mode, batch.instances) && barrier_work(batch).calls.monotone_rounds == 0
    end

    # Sweep by sweep: after every sweep, every vector of the storage and the scalars of the
    # instances of the batch with the batched barrier update and step setup (barrier parameter,
    # tau, the state of the barrier rule with its mode and its number of updates, filter,
    # counters, status) are those of the batch that runs them instance by instance (their other
    # stages are the same), and those of the batch that loops over its instances in every
    # stage, but for inf_du and inf_compl, which the batched evaluate stage scales with sums
    # that it adds in another order.
    shift_state(kkt::MadNLP.SparseCondensedKKTSystem) =
        Tuple(getfield(kkt.eq_shift, f) for f in fieldnames(typeof(kkt.eq_shift)))
    shift_state(kkt) = ()
    watchdog(s) = s.watchdog === nothing ? nothing : (s.watchdog.in_watchdog, s.watchdog.shortened_iter, s.watchdog.trial_iter)
    state(s) = (
        s.status, s.mu, s.tau, s.alpha, s.alpha_z, s.ftype, s.inf_pr, s.inf_compl_mu, s.obj_val, s.theta_min, s.theta_max,
        s.del_w, s.del_c, s.del_w_last, s.inertia_corrector.degen_iters, s.inertia_corrector.jac_degenerate, s.cnt.ir,
        counts(s.cnt), copy(s.filter), tally(s.opt.barrier), shift_state(s.kkt), watchdog(s),
    )
    residuals(s) = (s.inf_du, s.inf_compl)
    # equal up to the rounding of the sums of sd and sc, of at most length(y) + nlb + nub terms
    scaled(a, b) = all(isapprox(x, y; rtol = (a.m + a.nlb + a.nub) * eps(), nans = true) for (x, y) in zip(residuals(a), residuals(b)))
    # The vectors of a batch: the arrays of its storage. The two vectors of the scaling of a
    # scaled factorization are compared by their roles and not by their places in the storage
    # (see the tests of the batched direction stage).
    function vectors(batch, by_role::Bool)
        local slots = batch.storage.slots
        local solvers = [IPM.scaled_solver(instance.kkt.linear_solver) for instance in batch.instances]
        (by_role && first(solvers) !== nothing) || return slots
        local places = (pointer(first(solvers).d), pointer(first(solvers).dnew))
        return vcat([slot for slot in slots if isempty(slot) || !(pointer(slot) in places)], [s.d for s in solvers], [s.dnew for s in solvers])
    end
    mixed_scalings = 0
    for options in configurations, models in families
        batched, reference = batched_batch(models; options()...), instance_batch(models; options()...)
        looped = MadNLPBatchSolver(MadNLP.BatchedModels(models); batch_stages = false, loop..., quiet..., options()...)
        by_role = get(options(), :kkt_scaler, nothing) isa MadNLP.MaxNormScaler
        # the batches are built alike: the entries that their construction leaves undefined are made equal
        foreach(copyto!, reference.storage.slots, batched.storage.slots)
        foreach(copyto!, looped.storage.slots, batched.storage.slots)
        foreach(start_all!, (batched, reference, looped))
        sweeps, vectors_differ, scalars_differ, shared = 0, 0, 0, true
        # the batch that loops over its instances is left aside where it is not a reference
        others = stale(options, models) ? (reference,) : (reference, looped)
        work = barrier_work(batched)
        while any(MadNLP.is_running, reference.instances)
            times = [(instance.cnt.barrier_time, instance.cnt.step_setup_time) for instance in batched.instances]
            foreach(MadNLP.sweep!, (batched, others...))
            sweeps += 1
            # the first sweep at which they differ, if any
            vectors_differ == 0 && !all(isequal(vectors(batched, by_role), vectors(other, by_role)) for other in others) &&
                (vectors_differ = sweeps)
            scalars_differ == 0 && !all(
                isequal(state(a), state(b)) && isequal(residuals(a), residuals(b)) for (a, b) in zip(batched.instances, reference.instances)
            ) && (scalars_differ = sweeps)
            scalars_differ == 0 && looped in others && !all(
                isequal(state(a), state(c)) && scaled(a, c) for (a, c) in zip(batched.instances, looped.instances)
            ) && (scalars_differ = sweeps)
            # the time of the batched operations is shared between the instances of the stage
            shared &= all(
                instance.cnt.barrier_time > t1 && instance.cnt.step_setup_time > t2
                    for (instance, (t1, t2), path) in zip(batched.instances, times, work.path) if path != :idle
            )
        end
        @test sweeps > 1 && !any(MadNLP.is_running, batched.instances) && !any(MadNLP.is_running, last(others).instances)
        @test vectors_differ == 0
        @test scalars_differ == 0
        @test shared
        by_role && (mixed_scalings += work.calls.mixed_scalings)
    end
    # some solves of the quality-function rule took the scalings of their instances from both vectors
    @test mixed_scalings > 0

    # Modes and rounds. In one sweep, some instances of a batch are in the free mode of the
    # quality-function rule and others in its monotone mode, and their golden-section searches
    # take different numbers of evaluations (the rules of the instances stop them at different
    # tolerances and numbers of iterations). The batched operations of a stage are counted in
    # the workspaces. They do not depend on the number of instances: a batch with three copies
    # of every instance makes the calls of the batch with one. In a stage, the quality-function
    # rule takes two batched solves, whatever the number of its instances, and as many rounds of
    # evaluations as its longest search; on `Array`s the reductions are read once per stage and
    # once more for each further round of the monotone rule (the sums of the quality function
    # are those of the code of one instance: see below for the reads of other arrays).
    tolerances = ((0.01, 8), (0.3, 8), (0.6, 8), (0.01, 0), (0.1, 5))
    function uneven(batch, n)
        for (b, instance) in enumerate(batch.instances)
            instance.opt.barrier.sigma_tol, instance.opt.barrier.max_gs_iter = tolerances[mod1(b, n)]
        end
        return batch
    end
    modes_and_searches = 0
    for (family, options) in ((hs15, configurations[1]), (nonconvex, configurations[1]), (infeasible, configurations[4]), (mixed, configurations[8]))
        n = length(family())
        small = uneven(batched_batch(family(); options()...), n)
        large = uneven(batched_batch(vcat(family(), family(), family()); options()...), n)
        reference = uneven(instance_batch(family(); options()...), n)
        foreach(copyto!, reference.storage.slots, small.storage.slots)
        foreach(start_all!, (small, large, reference))
        work, calls = barrier_work(small), direction_work(small).calls
        large_work, large_calls = barrier_work(large), direction_work(large).calls
        independent, exact, follows, mode_mix, uneven_searches, fewer_rounds = true, true, true, false, false, false
        while any(MadNLP.is_running, reference.instances)
            before = map(tally, (work.calls, calls, large_work.calls, large_calls))
            foreach(MadNLP.sweep!, (small, large, reference))
            barrier, direction, large_barrier, large_direction = since(before, work.calls, calls, large_work.calls, large_calls)
            # the batched operations of the sweep do not depend on the number of instances
            independent &= barrier == large_barrier && direction == large_direction
            independent &= all(isequal(state(large.instances[b]), state(small.instances[mod1(b, n)])) for b in 1:(3n))
            independent &= large_work.path == repeat(work.path, 3) && large_work.evaluations == repeat(work.evaluations, 3)
            updates, uploads, reads, monotone_rounds, factorizations, solves, evaluations, _ = barrier
            searches = [e for (e, path) in zip(work.evaluations, work.path) if path == :quality]
            monotone = count(==(:monotone), work.path)
            exact &= updates == any(!=(:idle), work.path) && factorizations == 0
            exact &= solves == 2 * !isempty(searches) && evaluations == maximum(searches; init = 0)
            exact &= (monotone_rounds >= 1) == (monotone > 0) && reads == updates + max(monotone_rounds - 1, 0)
            exact &= all(e -> 6 <= e <= 14, searches) && all(e == 0 for (e, path) in zip(work.evaluations, work.path) if path != :quality)
            mode_mix |= :quality in work.path && :monotone in work.path
            uneven_searches |= length(unique(searches)) > 1
            fewer_rounds |= evaluations < sum(searches)
            modes_and_searches += :monotone in work.path && length(unique(searches)) > 1
            follows &= all(splat(isequal), zip(small.storage.slots, reference.storage.slots))
            follows &= all(isequal(state(a), state(b)) && isequal(residuals(a), residuals(b)) for (a, b) in zip(small.instances, reference.instances))
        end
        @test !any(MadNLP.is_running, small.instances) && !any(MadNLP.is_running, large.instances)
        @test independent
        @test exact
        @test follows
        @test mode_mix && uneven_searches && fewer_rounds
        @test work.calls.solves > 0 && calls.barrier_fallbacks == 0 && calls.setup_fallbacks == 0
    end
    # sweeps with instances in the monotone mode and searches of different lengths at once
    @test modes_and_searches > 0

    # No call of the linear solver of one instance. The batch linear solver of these batches
    # counts its calls: with the batched barrier update, every direction stage factorizes and
    # solves through the batched calls only, where the barrier update of one instance (the
    # quality-function rule) solved through the member of each instance.
    for (models, options) in ((nonconvex(), configurations[1]), (hs15(), configurations[4]), (fixed_max(), configurations[8]), (chain(), configurations[2]))
        counting() = MadNLPBatchSolver(MadNLP.BatchedModels(models); batch_stages = true, batch_linear_solver = CountingBatchSolver, quiet..., options()...)
        batch, reference = counting(), counting()
        reference.stages.work[:barrier] = nothing
        @test IPM.direction_stage_obstacle(batch) === nothing
        foreach(copyto!, reference.storage.slots, batch.storage.slots)
        foreach(start_all!, (batch, reference))
        calls = direction_work(batch).calls
        batched_only, counted, member_solves, stages = true, true, 0, 0
        while any(MadNLP.is_running, reference.instances)
            sweep_stages!(batch) do
                active = count(s -> s.status == MadNLP.REGULAR && !s.cnt.ended, batch.instances)
                before = map(tally, (batch.linear_solver.calls, calls))
                direction_stage!(batch)
                (factorize_members, solve_members, factorize_batch, solve_batch), direction = since(before, batch.linear_solver.calls, calls)
                batched_only &= factorize_members == 0 && solve_members == 0
                active > 0 && (batched_only &= factorize_batch > 0 && solve_batch > 0)
                # the calls of the batch linear solver are those that the workspace counts
                counted &= factorize_batch == direction[2] && solve_batch == direction[4] && direction[3] == 0
                stages += active > 0
            end
            sweep_stages!(reference) do
                before = reference.linear_solver.calls.solve_members
                direction_stage!(reference)
                member_solves += reference.linear_solver.calls.solve_members - before
            end
        end
        @test stages > 1 && batched_only
        @test counted
        # the barrier update of one instance solves twice per search of the quality-function rule
        searches = sum(i -> i.opt.barrier isa MadNLP.QualityFunctionUpdate ? i.opt.barrier.n_update : 0, reference.instances)
        @test member_solves == 2 * searches && (searches > 0) == !(first(reference.instances).opt.barrier isa MadNLP.MonotoneUpdate)
        @test all(isequal(state(a), state(b)) for (a, b) in zip(batch.instances, reference.instances))
        @test all(splat(isequal), zip(batch.storage.slots, reference.storage.slots))
    end

    # The first iteration of an instance that nothing has factorized yet (its duals start at
    # zero): the quality-function rule factorizes its KKT system before its two solves, for all
    # these instances in one batched factorization.
    zero_duals = (; dual_initialization_method = MadNLP.DualInitializeSetZero)
    # (not the chain model: see `stale` above)
    for options in (() -> (; condensed..., zero_duals...), () -> (; barrier = MadNLP.QualityFunctionUpdate(), zero_duals...), () -> (; shifted..., zero_duals...)),
            models in (hs15(), fixed_max(), nonconvex())
        batch, reference = batched_batch(models; options()...), instance_batch(models; options()...)
        foreach(copyto!, reference.storage.slots, batch.storage.slots)
        foreach(start_all!, (batch, reference))
        @test all(instance -> instance.cnt.factorization_cnt == 0 && instance.status == MadNLP.REGULAR, batch.instances)
        work, calls = barrier_work(batch), direction_work(batch).calls
        follows, sweeps = true, 0
        while any(MadNLP.is_running, reference.instances)
            before = tally(calls)
            foreach(MadNLP.sweep!, (batch, reference))
            sweeps += 1
            follows &= all(splat(isequal), zip(batch.storage.slots, reference.storage.slots))
            follows &= all(isequal(state(a), state(b)) && isequal(residuals(a), residuals(b)) for (a, b) in zip(batch.instances, reference.instances))
            rounds, factorizations, member_factorizations = tally(calls) .- before
            # one factorization for the barrier updates of the first sweep, then those of the rounds
            follows &= work.calls.factorizations == 1 && factorizations == rounds + (sweeps == 1) && member_factorizations == 0
            if sweeps == 1
                @test all(==(:quality), work.path) && work.calls.solves == 2
                @test all(instance -> instance.cnt.factorization_cnt >= 2, batch.instances)
            end
        end
        @test follows && sweeps > 1 && !any(MadNLP.is_running, batch.instances)
        results = solve!(batched_batch(models; options()...))
        @test all(same(result, madnlp(model; quiet..., options()...)) for (model, result) in zip(models, results))
    end

    # Without bounds and inequalities, the adaptive rules return their smallest barrier
    # parameter at once (the early return of get_adaptive_mu): no solve, no evaluation. With
    # bounds on the variables alone they search as usual.
    for kind in ((;), (; equality = true), (; bounds = true)), options in configurations[[1, 3, 8, 9]]
        models = [small_jump_model(x0; kind...) for x0 in ([0.0, 0.0, 0.0], [3.0, -1.0, 2.0], [1.0, 1.0, 1.0])]
        batch = batched_batch(models; options()...)
        start_all!(batch)
        MadNLP.sweep!(batch)
        work = barrier_work(batch)
        rule = first(batch.instances).opt.barrier
        bounded = get(kind, :bounds, false)
        searching = rule isa MadNLP.QualityFunctionUpdate && bounded
        @test all(==(rule isa MadNLP.LOQOUpdate ? :loqo : :quality), work.path)
        @test work.calls.solves == 2 * searching && (searching ? 7 <= work.calls.evaluations <= 14 : work.calls.evaluations == 0)
        @test bounded || all(instance -> instance.mu == rule.mu_min && instance.opt.barrier.free_mode, batch.instances)
        batch = batched_batch(models; options()...)
        results = solve!(batch)
        @test all(same(result, madnlp(model; quiet..., options()...)) for (model, result) in zip(models, results))
        @test all(r -> r.status == MadNLP.SOLVE_SUCCEEDED, results)
        @test direction_work(batch).calls.barrier_fallbacks == 0 && (barrier_work(batch).calls.solves > 0) == searching
    end

    # Masking: the batched barrier update and step setup leave the vectors and the scalars of
    # the instances that the direction stage does not run as they are (instances that have
    # finished, that failed, or that are in the restoration phase).
    for options in configurations[[1, 3, 4, 7, 8]]
        models = mixed()
        batch = batched_batch(models; options()...)
        B = length(models)
        columns(instances) = [reshape(slot, :, B)[:, b] for slot in batch.storage.slots, b in instances]
        start_all!(batch)
        work = barrier_work(batch)
        untouched, checked, in_restoration = true, 0, false
        while any(MadNLP.is_running, batch.instances)
            sweep_stages!(batch) do
                idle = [b for (b, s) in enumerate(batch.instances) if !(s.status == MadNLP.REGULAR && !s.cnt.ended)]
                in_restoration |= any(b -> batch.instances[b].status in (MadNLP.RESTORE, MadNLP.ROBUST), idle)
                before, scalars = columns(idle), [state(batch.instances[b]) for b in idle]
                direction_stage!(batch)
                untouched &= isequal(columns(idle), before) && isequal([state(batch.instances[b]) for b in idle], scalars)
                untouched &= all(b -> work.path[b] == :idle && work.evaluations[b] == 0, idle)
                checked += length(idle)
            end
        end
        @test untouched && checked > 0 && in_restoration
        @test [i.status for i in batch.instances] == [madnlp(model; quiet..., options()...).status for model in models]
    end

    # The stage for some of the instances of a batch, against the functions of one instance,
    # column by column: the instances of the stage take the barrier update and the step setup
    # of their own direction stage, and the vectors and the scalars of the others, which are
    # in the regular phase too, are not changed. At the first iteration (with instances that
    # nothing has factorized yet) and later.
    first_stage = (() -> (; condensed..., zero_duals...), () -> (; barrier = MadNLP.QualityFunctionUpdate(), zero_duals...))
    for (models, options, sweeps) in (
            (fixed_max(), configurations[1], 2), (chain(), configurations[1], 3), (hs15(), configurations[4], 2),
            (fixed_max(), configurations[2], 1), (hs15(), configurations[3], 2), (nonconvex(), configurations[8], 2),
            (chain(), configurations[7], 1), (nonconvex(), configurations[10], 3),
            (fixed_max(), first_stage[1], 0), (chain(), first_stage[2], 0), (chain(), ungated[1], 2), (fixed_max(), ungated[2], 2),
        )
        batch, reference = batched_batch(models; options()...), instance_batch(models; options()...)
        foreach(copyto!, reference.storage.slots, batch.storage.slots)
        foreach(start_all!, (batch, reference))
        foreach(_ -> foreach(MadNLP.sweep!, (batch, reference)), 1:sweeps)
        # the start of a sweep, up to the direction stage
        for b in (batch, reference)
            foreach(instance -> instance.cnt.ended = false, b.instances)
            MadNLP.regular_stage!(MadNLP.evaluate_stage!, b)
        end
        @test all(instance -> instance.status == MadNLP.REGULAR && !instance.cnt.ended, batch.instances)
        @test all(splat(isequal), zip(batch.storage.slots, reference.storage.slots))
        B = length(models)
        chosen = B == 3 ? [1, 3] : [2, 3]
        others = setdiff(1:B, chosen)
        columns(b, instances) = [reshape(slot, :, B)[:, i] for slot in b.storage.slots, i in instances]
        stages, dwork, work = batch.stages, direction_work(batch), barrier_work(batch)
        idle, scalars = columns(batch, others), [state(batch.instances[b]) for b in others]
        copyto!(resize!(dwork.entered, length(chosen)), chosen)
        fill!(dwork.state.alive, false)
        dwork.state.alive[chosen] .= true
        IPM.batched_direction_setup!(batch, stages, dwork, work)
        for b in chosen
            instance = reference.instances[b]
            IPM._update_barrier_parameter!(instance, MadNLP.get_sc(instance.zl_r, instance.zu_r, instance.opt.s_max))
            MadNLP.set_aug_diagonal!(instance.kkt, instance)
            MadNLP.set_aug_rhs!(instance, instance.kkt, instance.c, instance.mu)
            MadNLP.dual_inf_perturbation!(MadNLP.primal(instance.p), instance.ind_llb, instance.ind_uub, instance.mu, instance.opt.kappa_d)
        end
        @test dwork.entered == chosen && all(b -> work.path[b] != :idle, chosen) && all(b -> work.path[b] == :idle, others)
        @test isequal(columns(batch, chosen), columns(reference, chosen))
        @test isequal([state(batch.instances[b]) for b in chosen], [state(reference.instances[b]) for b in chosen])
        @test isequal(columns(batch, others), idle)
        @test isequal([state(batch.instances[b]) for b in others], scalars)
        @test (work.calls.factorizations == 1) == (sweeps == 0)
    end

    # The rules of the instances are their own: instances of one batch with different barrier
    # rules, one of them without a batched twin, which runs the barrier update of one instance
    # (and the batched step setup). PlainMonotoneUpdate is the monotone rule.
    function with_rules(batch)
        batch.instances[2].opt.barrier = PlainMonotoneUpdate{Float64}()
        batch.instances[3].opt.barrier = MadNLP.MonotoneUpdate{Float64}()
        batch.instances[4].opt.barrier = MadNLP.LOQOUpdate{Float64}()
        return batch
    end
    for options in configurations[[1, 8]]
        models = nonconvex()
        batch, reference = with_rules(batched_batch(models; options()...)), with_rules(instance_batch(models; options()...))
        foreach(copyto!, reference.storage.slots, batch.storage.slots)
        foreach(start_all!, (batch, reference))
        work, calls = barrier_work(batch), direction_work(batch).calls
        follows, paths, fallbacks = true, Set{Symbol}[Set{Symbol}() for _ in models], 0
        while any(MadNLP.is_running, reference.instances)
            before = calls.barrier_fallbacks
            foreach(MadNLP.sweep!, (batch, reference))
            foreach(push!, paths, work.path)
            fallbacks += work.path[2] == :fallback
            follows &= calls.barrier_fallbacks - before == (work.path[2] == :fallback)
            follows &= all(splat(isequal), zip(batch.storage.slots, reference.storage.slots))
            follows &= all(isequal(state(a), state(b)) && isequal(residuals(a), residuals(b)) for (a, b) in zip(batch.instances, reference.instances))
        end
        @test follows && !any(MadNLP.is_running, batch.instances)
        @test :quality in paths[1] && issubset(paths[2], (:fallback, :idle)) && issubset(paths[3], (:monotone, :idle)) && :loqo in paths[4]
        @test calls.barrier_fallbacks == fallbacks > 0 && calls.setup_fallbacks == 0
        @test [i.status for i in batch.instances] == [i.status for i in reference.instances]
    end
    # a batch whose instances all have a rule without a batched twin follows the monotone rule
    for preset in ((;), condensed)
        models = nonconvex()
        batch = batched_batch(models; preset..., barrier = PlainMonotoneUpdate{Float64}())
        results = solve!(batch)
        work, calls = barrier_work(batch), direction_work(batch).calls
        @test work.calls.updates == 0 && work.calls.uploads > 0 && calls.barrier_fallbacks > 0 && calls.setup_fallbacks == 0
        @test all(splat(same), zip(results, solve!(batched_batch(models; preset..., barrier = MadNLP.MonotoneUpdate()))))
        @test all(same(result, madnlp(model; quiet..., preset..., barrier = PlainMonotoneUpdate{Float64}())) for (model, result) in zip(models, results))
    end

    # A change of the barrier parameter of an instance in the watchdog re-evaluates the
    # reference values of its watchdog (the end of `_update_barrier_parameter!`). Here the
    # watchdog starts after one shortened step.
    watching = (; watchdog_shortened_iter_trigger = 1)
    reference_values(s) = s.watchdog === nothing ? nothing : (s.watchdog.theta_ref, s.watchdog.varphi_ref, s.watchdog.varphi_d_ref)
    changes = 0
    for (models, options) in ((hs15(), configurations[1]), (infeasible(), configurations[1]), (nonconvex(), configurations[7]), (mixed(), configurations[8]), (chain(), configurations[3]))
        batch, reference = batched_batch(models; options()..., watching...), instance_batch(models; options()..., watching...)
        foreach(copyto!, reference.storage.slots, batch.storage.slots)
        foreach(start_all!, (batch, reference))
        follows = true
        while any(MadNLP.is_running, reference.instances)
            MadNLP.sweep!(reference)
            sweep_stages!(batch) do
                before = [(instance.mu, IPM.watchdog_active(instance)) for instance in batch.instances]
                direction_stage!(batch)
                changes += count(active && instance.mu != mu for (instance, (mu, active)) in zip(batch.instances, before))
            end
            follows &= all(splat(isequal), zip(batch.storage.slots, reference.storage.slots))
            follows &= all(
                isequal(state(a), state(b)) && isequal(residuals(a), residuals(b)) && isequal(reference_values(a), reference_values(b))
                    for (a, b) in zip(batch.instances, reference.instances)
            )
        end
        @test follows && !any(MadNLP.is_running, batch.instances)
    end
    @test changes > 0

    # Failures of one instance in the barrier update, with the linear solver that fails on
    # demand of batch_direction_test.jl. A factorization that throws at the first iteration,
    # where the quality-function rule factorizes, ends its instance with the status of its
    # exception, and the others go on; inaccurate solves of the affine and of the centering
    # systems change the barrier parameter of their instance. The batch follows the batch whose
    # barrier updates run instance by instance, which meets the same failures.
    faulty = (; linear_solver = FaultySolver, rethrow_error = false, zero_duals...)
    for kkt in ((;), (; kkt_system = MadNLP.SparseCondensedKKTSystem)),
            faults in ((; factorization = (2, 1)), (; solves = (2, 1, 2)), (; factorization = (3, 1), solves = (1, 1, 4)))
        models = hs15()
        set_faults!(; faults...)
        batch = batched_batch(models; faulty..., kkt..., barrier = MadNLP.QualityFunctionUpdate())
        FAULTS.solvers = 0 # the solvers of the two batches have the same numbers
        reference = instance_batch(models; faulty..., kkt..., barrier = MadNLP.QualityFunctionUpdate())
        foreach(copyto!, reference.storage.slots, batch.storage.slots)
        results, expected = solve!(batch), solve!(reference)
        set_faults!()
        @test barrier_work(batch).calls.factorizations == 1 && direction_work(batch).calls.barrier_fallbacks == 0
        @test all(splat(same), zip(results, expected))
        @test [counts(i.cnt) for i in batch.instances] == [counts(i.cnt) for i in reference.instances]
        @test all(splat(isequal), zip(batch.storage.slots, reference.storage.slots))
        clean = [madnlp(model; quiet..., zero_duals..., kkt..., barrier = MadNLP.QualityFunctionUpdate(), linear_solver = MadNLP.LDLSolver) for model in models]
        failed = [get(faults, :factorization, (0, 0))[1], get(faults, :solves, (0, 0, 0))[1]]
        @test all(same(results[b], clean[b]) for b in eachindex(models) if !(b in failed))
        if haskey(faults, :factorization)
            b = faults.factorization[1]
            @test results[b].status == MadNLP.ERROR_IN_STEP_COMPUTATION && results[b].iter == 0
        end
        # the instance whose refinement fails too takes other steps than its own solve
        haskey(faults, :solves) && faults.solves[3] > 2 && @test !same(results[faults.solves[1]], clean[faults.solves[1]])
    end
    # an exception that the options ask to rethrow is thrown once the stage has run
    for kkt in ((;), (; kkt_system = MadNLP.SparseCondensedKKTSystem))
        set_faults!(; factorization = (2, 1))
        batch = batched_batch(hs15(); faulty..., kkt..., barrier = MadNLP.QualityFunctionUpdate(), rethrow_error = true)
        @test_throws MadNLP.MadCore.FactorizationException solve!(batch)
        @test batch.instances[2].status == MadNLP.ERROR_IN_STEP_COMPUTATION
        @test all(b -> batch.instances[b].cnt.k == batch.instances[2].cnt.k && batch.instances[b].cnt.factorization_cnt >= 2, (1, 3))
        set_faults!()
    end

    # The reductions that arrays other than `Array`s take in place of the sums of the code of
    # one instance, run here on `Array`s: a workspace whose reductions are not a `Matrix` takes
    # that path. Its sums add in another order, so its results are those of the path of
    # `Array`s within the rounding of sums of n terms; the tests below bound the differences.
    reduced_work(batch) = IPM.BarrierWork(
        batch, batch.stages, direction_work(batch);
        reductions = view(zeros(length(batch.instances), IPM.N_BARRIER_REDUCTIONS), :, :),
    )
    function reducing_batch(models; options...)
        local batch = batched_batch(models; options...)
        batch.stages.work[:barrier] = reduced_work(batch)
        return batch
    end
    within(x, y, n, scale) = abs(x - y) <= n * eps() * scale
    for (models, options, sweeps) in (
            (chain(), configurations[1], 3), (fixed_max(), configurations[1], 2), (hs15(), configurations[4], 2),
            (chain(), configurations[8], 2), (nonconvex(), configurations[3], 2), (chain(), configurations[2], 2), (fixed_max(), first_stage[1], 0),
            (chain(), ungated[1], 2), (chain(), ungated[2], 2),
        )
        # two batches in one state at the start of a direction stage
        batch, reducing = batched_batch(models; options()...), batched_batch(models; options()...)
        foreach(copyto!, reducing.storage.slots, batch.storage.slots)
        foreach(start_all!, (batch, reducing))
        foreach(_ -> foreach(MadNLP.sweep!, (batch, reducing)), 1:sweeps)
        for b in (batch, reducing)
            foreach(instance -> instance.cnt.ended = false, b.instances)
            MadNLP.regular_stage!(MadNLP.evaluate_stage!, b)
        end
        @test all(instance -> instance.status == MadNLP.REGULAR && !instance.cnt.ended, batch.instances)
        @test all(splat(isequal), zip(batch.storage.slots, reducing.storage.slots))
        B = length(models)
        work, reduced = barrier_work(batch), reduced_work(reducing)
        @test reduced.reductions isa SubArray && work.reductions isa Matrix
        before = tally(work.calls)
        function stage!(b, w)
            local dwork = direction_work(b)
            copyto!(resize!(dwork.entered, B), 1:B)
            fill!(dwork.state.alive, true)
            return IPM.batched_direction_setup!(b, b.stages, dwork, w)
        end
        stage!(batch, work)
        stage!(reducing, reduced)
        updates, uploads, reads, monotone_rounds, factorizations, solves, evaluations, _ = tally(reduced.calls)
        # the tests and the searches of the instances take the same course,
        @test reduced.path == work.path && reduced.evaluations == work.evaluations
        @test (updates, monotone_rounds, factorizations, solves, evaluations) == (tally(work.calls) .- before)[[1, 4, 5, 6, 7]]
        # each round of evaluations of the quality function is one read,
        @test reads == updates + max(monotone_rounds - 1, 0) + evaluations && evaluations == maximum(reduced.evaluations)
        @test solves == 2 * any(>(0), reduced.evaluations)
        for (a, b) in zip(reducing.instances, batch.instances)
            n = a.nlb + a.nub + a.m + a.n
            # and their barrier parameters and right-hand sides are those of the sums of one instance
            # (the average complementarity, a difference of dot products, to their rounding)
            @test isapprox(a.mu, b.mu; rtol = 1.0e-10) && isapprox(a.tau, b.tau; rtol = 1.0e-10)
            @test isapprox(a.inf_compl_mu, b.inf_compl_mu; rtol = n * eps(), nans = true)
            @test isapprox(MadNLP.full(a.p), MadNLP.full(b.p); rtol = 1.0e-10)
            @test isequal(a.kkt.pr_diag, b.kkt.pr_diag) && isequal(a.kkt.l_diag, b.kkt.l_diag)
            @test a.opt.barrier isa MadNLP.MonotoneUpdate || a.opt.barrier.free_mode == b.opt.barrier.free_mode
        end
        # The quality functions of the instances at some points, as reductions, against the
        # function of one instance: sums of non-negative terms, equal within n eps.
        searched = [b for b in 1:B if reduced.path[b] == :quality && reduced.evaluations[b] > 0]
        if !isempty(searched)
            stages, dwork = reducing.stages, direction_work(reducing)
            RH = reduced.reductions_host
            # (the stage has updated tau: the evaluations here are at the new one)
            foreach(b -> reduced.scalars_host[IPM.BARRIER_TAU, b] = reducing.instances[b].tau, searched)
            for sigma in (1.0, 0.3, 1.0e-3, 5.0)
                IPM.activate!(stages, searched)
                foreach(b -> reduced.searches[b].sigma = sigma * (1 + b / 10), searched)
                reads = reduced.calls.reads
                IPM.evaluate_quality!(reduced.reductions, reducing, stages, dwork, reduced)
                @test reduced.calls.reads == reads + 1
                for b in searched
                    solver, search = reducing.instances[b], work.searches[b]
                    n = solver.nlb + solver.nub + solver.m + solver.n
                    # the norms of the affine right-hand side, reduced in the stage above
                    res_primal, res_dual = sqrt(RH[b, IPM.BARRIER_RES_PRIMAL]), sqrt(RH[b, IPM.BARRIER_RES_DUAL])
                    @test within(res_primal, search.res_primal, n, search.res_primal) && within(res_dual, search.res_dual, n, search.res_dual)
                    expected = IPM._evaluate_quality_function(solver, reduced.searches[b].sigma, solver._w3, solver._w4, res_primal, res_dual)
                    @test within(reduced.phi[b], expected, 2n, expected)
                end
            end
        end
    end
    # End to end on that path: the instances take the iterations of the path of `Array`s and
    # end at its solutions, within the tolerance of the solves. Not bit for bit, and not for
    # every batch: sums that round otherwise can change a test of the algorithm, and with it
    # the iterations of an instance (the chain model under the quality-function rule with its
    # default parameters).
    for (models, options) in (
            (hs15(), configurations[1]), (chain(), configurations[1]), (fixed_max(), configurations[1]), (fixed_max(), configurations[4]),
            (chain(), configurations[4]), (chain(), configurations[2]), (fixed_max(), configurations[8]), (fixed_max(), configurations[9]),
        )
        results, expected = solve!(reducing_batch(models; options()...)), solve!(batched_batch(models; options()...))
        @test all(a.status == b.status && a.iter == b.iter for (a, b) in zip(results, expected))
        @test all(isapprox(a.objective, b.objective; rtol = 1.0e-8) && isapprox(a.solution, b.solution; rtol = 1.0e-8) for (a, b) in zip(results, expected))
    end
end
