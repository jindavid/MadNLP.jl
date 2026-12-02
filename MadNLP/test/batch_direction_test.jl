# The batched direction stage (MadNLPCore/src/IPM/batch_direction.jl): the inertia correction of
# the instances of a batch, with its factorizations, its solves and their iterative refinement,
# run in rounds for all instances, against the direction stage of each instance. The models are
# those of the batch tests of madnlp_test.jl, which defines them; the batches share a
# `LoopBatchSolver`, whose members factorize and solve with their own linear solvers.
import GPUArrays # loads, with its dependencies, the GPU extension of MadCore
import SparseArrays
using LinearAlgebra: Symmetric, mul!, tril
using Random: MersenneTwister

# A linear solver that fails on demand: the LDLᵀ factorization of LDLFactorizations, whose
# factorizations throw and whose solutions are inaccurate for the solver and the calls that
# `FAULTS` names. The solvers are numbered in the order in which they are built.
mutable struct Faults
    solvers::Int                     # the solvers built since they were last numbered
    factorization::Tuple{Int, Int}   # the solver whose factorizations throw, from which call on
    solves::Tuple{Int, Int, Int}     # the solver whose solutions are inaccurate, from which call to which
    factor::Float64                  # its solutions are multiplied by this
    improvements::Int                # how many times it can improve its factorization
end
const FAULTS = Faults(0, (0, 0), (0, 0, 0), 1.5, 0)
function set_faults!(; factorization = (0, 0), solves = (0, 0, 0), factor = 1.5, improvements = 0)
    FAULTS.solvers, FAULTS.factorization, FAULTS.solves, FAULTS.factor, FAULTS.improvements = 0, factorization, solves, factor, improvements
    return
end
mutable struct FaultySolver{T, S <: MadNLP.AbstractLinearSolver{T}} <: MadNLP.AbstractLinearSolver{T}
    inner::S
    index::Int
    factorizations::Int
    solves::Int
    improvements::Int
end
function MadNLP.create_linear_solver(::Type{FaultySolver}, A::SparseArrays.SparseMatrixCSC{T}; kwargs...) where {T}
    inner = MadNLP.create_linear_solver(MadNLP.LDLSolver, A; kwargs...)
    return FaultySolver{T, typeof(inner)}(inner, FAULTS.solvers += 1, 0, 0, 0)
end
MadNLP.input_type(::Type{FaultySolver}) = :csc
MadNLP.default_options(::Type{FaultySolver}) = MadNLP.default_options(MadNLP.LDLSolver)
MadNLP.is_supported(::Type{FaultySolver}, ::Type{T}) where {T <: AbstractFloat} = true
MadNLP.introduce(M::FaultySolver) = "faulty " * MadNLP.introduce(M.inner)
MadNLP.is_inertia(::FaultySolver) = true
MadNLP.inertia(M::FaultySolver) = MadNLP.inertia(M.inner)
# as a solver that changes its options for its next factorization: the next refinement is tried
function MadNLP.improve!(M::FaultySolver)
    (M.index == FAULTS.solves[1] && M.improvements < FAULTS.improvements) || return false
    M.improvements += 1
    return true
end
function MadNLP.factorize!(M::FaultySolver)
    M.factorizations += 1
    solver, from = FAULTS.factorization
    M.index == solver && M.factorizations >= from && throw(MadNLP.MadCore.FactorizationException())
    MadNLP.factorize!(M.inner)
    return M
end
function MadNLP.solve_linear_system!(M::FaultySolver{T}, x::Vector{T}) where {T}
    M.solves += 1
    MadNLP.solve_linear_system!(M.inner, x)
    solver, from, to = FAULTS.solves
    # With the factor 1.5 the refinement contracts by one half per step, and fails; with a
    # factor close to 1 it takes more steps.
    M.index == solver && from <= M.solves <= to && (x .*= FAULTS.factor)
    return x
end

@testset "Batched direction stage" begin
    IPM = MadNLP.MadNLPCore
    # On `Array`s the batched direction stage gives the results of the direction stage of each
    # instance bit for bit: its broadcasts are the elementwise operations of one instance, its
    # reductions are maxima, its sparse kernels add in the order of the products of one
    # instance, and the batch linear solver of the tests factorizes and solves each member with
    # its own solver. So the tests compare with `isequal` (NaN equals NaN, 0.0 differs from
    # -0.0), except where the batched evaluate stage rounds otherwise (the sums of the scalings
    # of inf_du and inf_compl, see the tests of the batched stages).
    same(a, b) = a.status == b.status && a.iter == b.iter && isequal(a.objective, b.objective) &&
        isequal(a.solution, b.solution) && isequal(a.multipliers, b.multipliers)
    counts(cnt) = (
        cnt.k, cnt.con_jac_cnt, cnt.lag_hess_cnt, cnt.obj_grad_cnt, cnt.obj_cnt, cnt.con_cnt, cnt.acceptable_cnt,
        cnt.factorization_cnt, cnt.symbolic_cnt, cnt.backsolve_cnt, cnt.triangular_solve_cnt, cnt.kkt_mul_cnt, cnt.restoration_cnt,
    )
    started(model, x0) = (model.meta.x0 .= x0; model)
    quiet = (; print_level = MadNLP.ERROR)
    loop = (; batch_linear_solver = MadNLP.LoopBatchSolver)
    hs15 = [MadNLPTests.HS15Model(; x0 = x0, dense = false) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])]
    # instances with inertia corrections (nonconvex) and with the restoration phase (infeasible)
    nonconvex = [started(nonconvex_jump_model(), x0) for x0 in ([0.1, 0.1], [0.5, -0.3], [-0.2, 0.4], [1.2, 0.1])]
    infeasible = [started(infeasible_jump_model(), x0) for x0 in ([1.0, 1.0], [0.5, 2.0], [2.0, 0.5])]
    # a maximization problem with a fixed variable and an equality constraint, and a larger problem
    fixed_max = [fixed_max_jump_model(x0) for x0 in ([0.5, 0.5, 0.5, 0.5], [1.5, 0.0, -1.0, 0.2], [-1.0, 0.0, 1.0, 1.0])]
    chain = [
        started(MadNLP.PrecompileChainModel(100, Float64[]; fixed = true), 0.5 .+ a .* sin.(1:100))
            for a in (0.0, 0.3, 0.45, -0.2)
    ]
    # instances that finish at different iterations, one in the restoration phase, one that
    # fails at its starting point
    mixed = [
        masked_jump_model(c, x0) for (c, x0) in
            ((0.5, [1.0, 1.0]), (0.5, [0.6, 0.2]), (3.0, [1.0, 1.0]), (0.5, [0.0, 0.0]), (0.5, [30.0, -20.0]))
    ]
    families = (hs15, nonconvex, infeasible, fixed_max, chain, mixed)
    condensed = (; preset = MadNLP.CondensedPreset)
    # The options under which the direction stage runs batched: the condensed KKT system
    # (CondensedPreset: Cholesky after Ruiz scaling, the quality-function barrier rule), with
    # the other scalings of its factorization and with the monotone barrier rule; the augmented
    # KKT system with the default options, and with the scaled and shifted factorization of
    # ShiftedPreset under Richardson refinement.
    covered = (
        condensed, (;), (; preset = MadNLP.ShiftedPreset, iterator = MadNLP.RichardsonIterator),
        (; condensed..., kkt_scaler = MadNLP.NoScaler()), (; condensed..., kkt_scaler = MadNLP.JacobiScaler()),
        (; condensed..., kkt_scaler = MadNLP.MaxNormScaler()), (; condensed..., barrier = MadNLP.MonotoneUpdate()),
    )
    # A batch with batched stages, and its twin whose direction stage loops over the instances.
    batched_batch(models; options...) = MadNLPBatchSolver(MadNLP.BatchedModels(models); batch_stages = true, loop..., quiet..., options...)
    function looping_batch(models; options...)
        batch = batched_batch(models; options...)
        batch.stages.work[:direction] = nothing
        return batch
    end
    direction_work(batch) = IPM.direction_work!(batch, batch.stages)

    # End to end: the instances of a batch with the batched direction stage follow the solves
    # of the batch whose direction stage loops over its instances, of the batch that loops over
    # its instances in every stage, and their own solves, with the same numbers of
    # factorizations, of solves and of products with the KKT matrix.
    for options in covered, models in families
        batch = batched_batch(models; options...)
        @test IPM.direction_stage_obstacle(batch) === nothing
        results = solve!(batch)
        @test direction_work(batch) isa IPM.DirectionWork && direction_work(batch).calls.factorizations > 0
        looping = solve!(looping_batch(models; options...))
        looped = madnlp(MadNLP.BatchedModels(models); batch_stages = false, loop..., quiet..., options...)
        singles = [madnlp(model; quiet..., options...) for model in models]
        @test all(splat(same), zip(results, looping))
        @test all(splat(same), zip(results, looped))
        @test all(splat(same), zip(results, singles))
        @test all(counts(r.counters) == counts(l.counters) == counts(s.counters) for (r, l, s) in zip(results, looped, singles))
    end
    # without constraints, bounds or inequalities: some vectors of the instances are empty
    for kind in ((;), (; bounds = true), (; equality = true)), options in covered[1:2]
        models = [small_jump_model(x0; kind...) for x0 in ([0.0, 0.0, 0.0], [3.0, -1.0, 2.0], [1.0, 1.0, 1.0])]
        batch = batched_batch(models; options...)
        results = solve!(batch)
        @test direction_work(batch).calls.factorizations > 0
        @test all(same(result, madnlp(model; quiet..., options...)) for (model, result) in zip(models, results))
        @test all(r -> r.status == MadNLP.SOLVE_SUCCEEDED, results)
    end
    # The options that the batched direction stage does not cover: its direction stage loops
    # over the instances, whatever `batch_stages` is, and the batch follows the single solves.
    # Without a batch linear solver, with GMRES refinement (ShiftedPreset), with the
    # inertia-free correction.
    for (options, batch_options, reason) in (
            (condensed, (;), "no batch linear solver"), ((; preset = MadNLP.ShiftedPreset), loop, "not a RichardsonIterator"),
            ((; inertia_correction_method = MadNLP.InertiaFree), loop, "InertiaFree"),
            ((; inertia_correction_method = MadNLP.InertiaIgnore), loop, "InertiaIgnore"),
        )
        batch = MadNLPBatchSolver(MadNLP.BatchedModels(nonconvex); batch_stages = true, quiet..., batch_options..., options...)
        @test occursin(reason, IPM.direction_stage_obstacle(batch))
        results = solve!(batch)
        @test direction_work(batch) === nothing
        @test all(same(result, madnlp(model; quiet..., options...)) for (model, result) in zip(nonconvex, results))
    end
    @test occursin("not batched", IPM.direction_stage_obstacle(MadNLPBatchSolver(MadNLP.BatchedModels(hs15); batch_stages = false, loop..., quiet...)))

    # Sweep by sweep: after every sweep, every vector of the storage and the scalars of the
    # instances of the batch with the batched direction stage are those of the batch whose
    # direction stage loops over the instances (their other stages are the same), and those of
    # the batch that loops over its instances in every stage, but for inf_du and inf_compl,
    # which the batched evaluate stage scales with sums that it adds in another order.
    shift_state(kkt::MadNLP.SparseCondensedKKTSystem) =
        Tuple(getfield(kkt.eq_shift, f) for f in fieldnames(typeof(kkt.eq_shift)))
    shift_state(kkt) = ()
    state(s) = (
        s.status, s.mu, s.tau, s.alpha, s.alpha_z, s.inf_pr, s.obj_val, s.del_w, s.del_c, s.del_w_last,
        s.inertia_corrector.degen_iters, s.inertia_corrector.jac_degenerate, s.cnt.ir, counts(s.cnt), copy(s.filter),
        Tuple(getfield(s.opt.barrier, f) for f in fieldnames(typeof(s.opt.barrier))), shift_state(s.kkt),
    )
    residuals(s) = (s.inf_du, s.inf_compl)
    # equal up to the rounding of the sums of sd and sc, of at most length(y) + nlb + nub terms
    scaled(a, b) = all(isapprox(x, y; rtol = (a.m + a.nlb + a.nub) * eps(), nans = true) for (x, y) in zip(residuals(a), residuals(b)))
    start_all!(batch) = foreach(instance -> (MadNLP._reset_regions!(instance.cnt); MadNLP.guarded!(MadNLP.start!, instance)), batch.instances)
    # The vectors of a batch: the arrays of its storage. The scaling of a scaled factorization
    # is in one of two vectors of an instance, which exchange their roles at each sweep. After
    # an odd number of sweeps (MaxNormScaler) the instances of a round that are not in the
    # state of the first one exchange them once more, so the two vectors are compared by their
    # roles and not by their places in the storage.
    function vectors(batch, by_role::Bool)
        slots = batch.storage.slots
        solvers = [IPM.scaled_solver(instance.kkt.linear_solver) for instance in batch.instances]
        (by_role && first(solvers) !== nothing) || return slots
        places = (pointer(first(solvers).d), pointer(first(solvers).dnew))
        return vcat([slot for slot in slots if isempty(slot) || !(pointer(slot) in places)], [s.d for s in solvers], [s.dnew for s in solvers])
    end
    for options in covered, models in families
        batched, looping = batched_batch(models; options...), looping_batch(models; options...)
        looped = MadNLPBatchSolver(MadNLP.BatchedModels(models); batch_stages = false, loop..., quiet..., options...)
        by_role = get(options, :kkt_scaler, nothing) isa MadNLP.MaxNormScaler
        # the batches are built alike: the entries that their construction leaves undefined are made equal
        foreach(copyto!, looping.storage.slots, batched.storage.slots)
        foreach(copyto!, looped.storage.slots, batched.storage.slots)
        foreach(start_all!, (batched, looping, looped))
        sweeps, vectors_differ, scalars_differ, shared = 0, 0, 0, true
        while any(MadNLP.is_running, looping.instances)
            regular = [b for (b, s) in enumerate(batched.instances) if s.status == MadNLP.REGULAR]
            times = [(batched.instances[b].cnt.k, batched.instances[b].cnt.linear_solver_time) for b in regular]
            foreach(MadNLP.sweep!, (batched, looping, looped))
            sweeps += 1
            # the first sweep at which they differ, if any
            vectors_differ == 0 && !all(isequal(vectors(batched, by_role), vectors(other, by_role)) for other in (looping, looped)) &&
                (vectors_differ = sweeps)
            scalars_differ == 0 && !all(
                isequal(state(a), state(b)) && isequal(residuals(a), residuals(b)) && isequal(state(a), state(c)) && scaled(a, c)
                    for (a, b, c) in zip(batched.instances, looping.instances, looped.instances)
            ) && (scalars_differ = sweeps)
            # the time of the batched operations is shared between the instances of the stage:
            # those that took a step in this sweep
            shared &= all(batched.instances[b].cnt.linear_solver_time > t for (b, (k, t)) in zip(regular, times) if batched.instances[b].cnt.k > k)
        end
        @test sweeps > 1 && !any(MadNLP.is_running, batched.instances) && !any(MadNLP.is_running, looped.instances)
        @test vectors_differ == 0
        @test scalars_differ == 0
        @test shared
    end

    # Rounds: the instances of a round are factorized by one call of the batch linear solver,
    # and those that refine their solve take each step together. So a stage costs as many
    # factorizations as the instance with the most of them, and a stage with one round as many
    # solves and products as the instance with the most refinement steps: the maximum over the
    # instances, not their sum.
    # Instances of the nonconvex family need several factorizations where others need one. The
    # solves of one instance of the last batch are slightly inaccurate, so that its refinement
    # takes more steps than those of the others.
    for (models, options, faults) in (
            (nonconvex, (;), (;)), (nonconvex, (; condensed..., barrier = MadNLP.MonotoneUpdate()), (;)),
            (hs15, (; linear_solver = FaultySolver), (; solves = (2, 1, typemax(Int)), factor = 1.05)),
        )
        set_faults!(; faults...)
        batch = batched_batch(models; options...)
        start_all!(batch)
        calls = direction_work(batch).calls
        tally(i) = (i.cnt.factorization_cnt, i.cnt.triangular_solve_cnt, i.cnt.kkt_mul_cnt)
        fewer_factorizations, fewer_solves, several_rounds = false, false, false
        while any(MadNLP.is_running, batch.instances)
            foreach(instance -> instance.cnt.ended = false, batch.instances)
            MadNLP.regular_stage!(MadNLP.evaluate_stage!, batch)
            active = [b for (b, s) in enumerate(batch.instances) if s.status == MadNLP.REGULAR && !s.cnt.ended]
            before = (calls.rounds, calls.factorizations, calls.member_factorizations, calls.solves, calls.products, calls.reads)
            tallies = [tally(batch.instances[b]) for b in active]
            MadNLP.regular_stage!(MadNLP.direction_stage!, batch)
            rounds, factorizations, member_factorizations, solves, products, reads =
                (calls.rounds, calls.factorizations, calls.member_factorizations, calls.solves, calls.products, calls.reads) .- before
            if !isempty(active)
                factorized, solved, multiplied = (
                    [tally(batch.instances[b])[k] - t[k] for (b, t) in zip(active, tallies)] for k in 1:3
                )
                @test factorizations == rounds == maximum(factorized) && member_factorizations == 0
                @test maximum(solved) <= solves <= min(sum(solved), rounds * maximum(solved))
                if rounds == 1
                    # a refinement step is one solve, one product and one read, after the read
                    # of the norms of the right-hand sides; the check of the accuracy of the
                    # solves is one more product and one more read
                    @test solves == maximum(solved) && maximum(multiplied) <= products <= maximum(multiplied) + 1
                    @test reads == (solves > 0) + products
                end
                several_rounds |= rounds > 1 && minimum(factorized) == 1
                fewer_factorizations |= factorizations < sum(factorized)
                fewer_solves |= rounds == 1 && minimum(solved) < maximum(solved)
            end
            MadNLP.regular_stage!(MadNLP.step_stage!, batch)
            MadNLP.regular_stage!(MadNLP.update_stage!, batch)
            MadNLP.foreach_instance(instance -> MadNLP.guarded!(MadNLP.restoration_step!, instance), batch)
        end
        set_faults!()
        @test models === nonconvex ? (fewer_factorizations && several_rounds) : fewer_solves
        @test [i.status for i in batch.instances] == [madnlp(model; quiet..., options...).status for model in models]
    end

    # Masking: the batched direction stage leaves the vectors of the instances that it does not
    # run as they are (instances that have finished, that failed, or that are in the
    # restoration phase).
    for options in covered[1:3]
        batch = batched_batch(mixed; options...)
        B = length(mixed)
        columns(instances) = [reshape(slot, :, B)[:, b] for slot in batch.storage.slots, b in instances]
        start_all!(batch)
        untouched, checked, in_restoration = true, 0, false
        while any(MadNLP.is_running, batch.instances)
            foreach(instance -> instance.cnt.ended = false, batch.instances)
            MadNLP.regular_stage!(MadNLP.evaluate_stage!, batch)
            idle = [b for (b, s) in enumerate(batch.instances) if !(s.status == MadNLP.REGULAR && !s.cnt.ended)]
            in_restoration |= any(b -> batch.instances[b].status in (MadNLP.RESTORE, MadNLP.ROBUST), idle)
            before = columns(idle)
            MadNLP.regular_stage!(MadNLP.direction_stage!, batch)
            untouched &= isequal(columns(idle), before)
            checked += length(idle)
            MadNLP.regular_stage!(MadNLP.step_stage!, batch)
            MadNLP.regular_stage!(MadNLP.update_stage!, batch)
            MadNLP.foreach_instance(instance -> MadNLP.guarded!(MadNLP.restoration_step!, instance), batch)
        end
        @test untouched && checked > 0 && in_restoration
        @test [i.status for i in batch.instances] == [madnlp(model; quiet..., options...).status for model in mixed]
    end

    # Failures of one instance. Inaccurate solves make its refinement fail: it refines once more
    # if its linear solver can improve its factorization, and otherwise perturbs its diagonal
    # and factorizes again, in rounds of its own. A factorization that throws ends it with the
    # status of its exception. The other instances follow their own solves; the batch with the
    # batched direction stage follows the batch whose direction stage loops over the instances,
    # which meets the same failures.
    faulty = (; linear_solver = FaultySolver, rethrow_error = false)
    clean = [madnlp(model; quiet..., linear_solver = MadNLP.LDLSolver) for model in hs15]
    for options in ((;), (; kkt_system = MadNLP.SparseCondensedKKTSystem))
        references = [madnlp(model; quiet..., options..., linear_solver = MadNLP.LDLSolver) for model in hs15]
        for faults in (
                (; solves = (2, 4, 13)), (; solves = (2, 7, 16), improvements = 1), (; factorization = (2, 4)),
                (; factorization = (3, 3), solves = (1, 6, 15)),
            )
            set_faults!(; faults...)
            batch = batched_batch(hs15; faulty..., options...)
            FAULTS.solvers = 0 # the solvers of the two batches have the same numbers
            looping = looping_batch(hs15; faulty..., options...)
            # the entries that the construction of the two batches leaves undefined are made equal
            foreach(copyto!, looping.storage.slots, batch.storage.slots)
            results, reference = solve!(batch), solve!(looping)
            set_faults!()
            @test direction_work(batch) isa IPM.DirectionWork
            @test all(splat(same), zip(results, reference))
            @test [counts(i.cnt) for i in batch.instances] == [counts(i.cnt) for i in looping.instances]
            @test all(splat(isequal), zip(batch.storage.slots, looping.storage.slots))
            failed = [get(faults, :factorization, (0, 0))[1], get(faults, :solves, (0, 0, 0))[1]]
            @test all(same(results[b], references[b]) for b in eachindex(hs15) if !(b in failed))
            if haskey(faults, :factorization)
                b = faults.factorization[1]
                @test results[b].status == MadNLP.ERROR_IN_STEP_COMPUTATION
            end
            if haskey(faults, :improvements)
                # the instance whose refinement failed refined once more
                b = faults.solves[1]
                @test batch.linear_solver.solvers[b].improvements == looping.linear_solver.solvers[b].improvements == 1
                @test results[b].counters.backsolve_cnt > references[b].counters.backsolve_cnt
            elseif haskey(faults, :solves)
                # the instance whose refinement failed takes other steps than its own solve
                @test !same(results[faults.solves[1]], references[faults.solves[1]])
            end
        end
        # an exception that the options ask to rethrow is thrown once the stage has run
        set_faults!(; factorization = (2, 4))
        batch = batched_batch(hs15; faulty..., options..., rethrow_error = true)
        @test_throws MadNLP.MadCore.FactorizationException solve!(batch)
        @test batch.instances[2].status == MadNLP.ERROR_IN_STEP_COMPUTATION
        @test all(b -> batch.instances[b].cnt.k == batch.instances[2].cnt.k, (1, 3))
        set_faults!()
    end
    @test all(r -> r.status == MadNLP.SOLVE_SUCCEEDED, clean)

    # The batched operations against the functions of one instance, column by column: the
    # factorization (regularize_diagonal!, build_kkt! and the scaled factorization), solve_kkt!
    # and mul! of the KKT systems, for some of the instances.
    rng = MersenneTwister(3)
    for (models, options) in (
            (fixed_max, condensed), (hs15, condensed), (chain, condensed), (fixed_max, (;)), (chain, (;)),
            (fixed_max, covered[3]), (fixed_max, covered[5]), (nonconvex, covered[4]),
        )
        batched, looping = batched_batch(models; options...), looping_batch(models; options...)
        slots, reference = batched.storage.slots, looping.storage.slots
        foreach(copyto!, reference, slots)
        start_all!(batched)
        start_all!(looping)
        foreach(_ -> (MadNLP.sweep!(batched); MadNLP.sweep!(looping)), 1:2)
        @test all(splat(isequal), zip(slots, reference))
        B = length(models)
        stages, work = batched.stages, direction_work(batched)
        chosen = B == 3 ? [1, 3] : [2, 3]
        others = setdiff(1:B, chosen)
        columns(batch, instances) = [reshape(slot, :, B)[:, b] for slot in batch.storage.slots, b in instances]
        kkt = batched.instances[1].kkt
        randomize!(get) = for (a, b) in zip(batched.instances, looping.instances)
            copyto!(MadNLP.full(get(b)), copyto!(MadNLP.full(get(a)), randn(rng, length(MadNLP.full(get(a))))))
        end
        # the factorization of a round, some instances with a perturbation of their diagonal
        idle = columns(batched, others)
        copyto!(resize!(work.round, length(chosen)), chosen)
        work.state.alive .= true
        for (k, b) in enumerate(chosen), batch in (batched, looping)
            instance = batch.instances[b]
            del_w, del_c = k == 1 ? (1.0e-4, 1.0e-8) : (0.0, 0.0)
            if batch === looping
                k == 1 && MadNLP.regularize_diagonal!(instance.kkt, del_w, del_c)
                MadNLP.factorize_wrapper!(instance)
            else
                # the increments of the regularization are those of del_w and del_c
                work.state.regularize[b] = k == 1
                instance.del_w, instance.del_c = del_w, del_c
                work.state.del_w_prev[b], work.state.del_c_prev[b] = 0.0, 0.0
            end
        end
        IPM.batched_factorize!(batched, stages, work)
        @test isequal(columns(batched, chosen), columns(looping, chosen))
        @test isequal(columns(batched, others), idle)
        @test [batched.instances[b].cnt.factorization_cnt for b in 1:B] == [looping.instances[b].cnt.factorization_cnt for b in 1:B]
        @test all(MadNLP.inertia(batched.instances[b].kkt.linear_solver) == MadNLP.inertia(looping.instances[b].kkt.linear_solver) for b in chosen)
        # solve_kkt!
        randomize!(i -> i._w4)
        idle = columns(batched, others)
        IPM.activate!(stages, chosen)
        IPM.batched_solve_kkt!(kkt, batched, stages, work, work.w)
        foreach(b -> MadNLP.solve_kkt!(looping.instances[b].kkt, looping.instances[b]._w4), chosen)
        @test isequal(columns(batched, chosen), columns(looping, chosen))
        @test isequal(columns(batched, others), idle)
        # mul!, as in the refinement and with other coefficients
        for (alpha, beta) in ((-1.0, 1.0), (1.0, 0.0), (0.7, -0.3))
            randomize!(i -> i._w4)
            randomize!(i -> i.d)
            idle = columns(batched, others)
            IPM.batched_kkt_mul!(kkt, stages, work, work.w, work.d, alpha, beta)
            foreach(b -> mul!(looping.instances[b]._w4, looping.instances[b].kkt, looping.instances[b].d, alpha, beta), chosen)
            @test isequal(columns(batched, chosen), columns(looping, chosen))
            @test isequal(columns(batched, others), idle)
        end
    end

    # The batch linear solver that loops over its members, on arrays with one column per member
    A = SparseArrays.sparse([4.0 0.0 0.0; 1.0 3.0 0.0; 0.0 1.0 2.0])
    lower(v) = SparseArrays.SparseMatrixCSC(3, 3, Int32.(A.colptr), Int32.(A.rowval), v)
    solver = MadNLP.LoopBatchSolver{Float64}(MadNLP.BatchScheduler())
    slot = zeros(15)
    matrices = [lower(unsafe_wrap(Array, pointer(slot, 5 * (b - 1) + 1), 5)) for b in 1:3]
    members = [MadNLP.add_member!(solver, MadNLP.LDLSolver, M; opt = MadNLP.default_options(MadNLP.LDLSolver)) for M in matrices]
    values = MadNLP.batch_values(solver)
    @test pointer(values) == pointer(slot) && size(values) == (5, 3)
    @test_throws ArgumentError MadNLP.add_member!(solver, MadNLP.LDLSolver, lower(zeros(5)); opt = MadNLP.default_options(MadNLP.LDLSolver))
    values .= A.nzval .* [1.0 2.0 -1.0]
    @test MadNLP.has_member_inertia(solver) && MadNLP.factorize_batch!(solver, [1, 3])
    @test MadNLP.inertia(members[1]) == (3, 0, 0) && MadNLP.inertia(members[3]) == (0, 0, 3)
    @test MadNLP.batch_inertia(solver) == (3, 3)
    X = [1.0 1.0 1.0; 2.0 2.0 2.0; 3.0 3.0 3.0]
    MadNLP.solve_batch!(solver, X, [1, 3])
    full = Matrix(Symmetric(Matrix(A), :L))
    @test X[:, 1] ≈ full \ [1.0, 2.0, 3.0] && X[:, 3] ≈ -(full \ [1.0, 2.0, 3.0]) && X[:, 2] == [1.0, 2.0, 3.0]
    @test_throws DimensionMismatch MadNLP.solve_batch!(solver, zeros(3, 2), [1])
    # members whose values do not lie side by side: the solver keeps the values, and copies
    # those of a member to its matrix before it factorizes it
    apart = MadNLP.LoopBatchSolver{Float64}(MadNLP.BatchScheduler())
    separate = reverse([lower(zeros(5)) for _ in 1:2])
    foreach(M -> MadNLP.add_member!(apart, MadNLP.LDLSolver, M; opt = MadNLP.default_options(MadNLP.LDLSolver)), separate)
    values = MadNLP.batch_values(apart)
    values .= A.nzval .* [1.0 3.0]
    @test MadNLP.factorize_batch!(apart, [2]) && separate[2].nzval == 3 .* A.nzval && all(iszero, separate[1].nzval)
    X = [1.0 1.0; 2.0 2.0; 3.0 3.0]
    @test MadNLP.solve_batch!(apart, X, [2])[:, 2] ≈ (3 .* full) \ [1.0, 2.0, 3.0]
end

# The sparse kernels of the batched direction stage: the methods for `Array`s against the
# functions of one instance, bit for bit, and the kernels of the GPU extension, run on `Array`s
# with the CPU backend of KernelAbstractions, against the methods for `Array`s.
@testset "Batched kernels of the direction stage" begin
    ext = Base.get_extension(MadNLP.MadCore, :MadCoreGPUExt)
    @test ext !== nothing
    rng = MersenneTwister(4)
    B = 5
    mask = reshape([true, true, false, true, false], 1, B)
    coefficients = ((1.0, 0.0), (-1.0, 1.0), (0.7, -0.3), (true, false), (1.0, 1.0))
    # the products with a sparse matrix and with its adjoint
    m, n = 40, 30
    csc = SparseArrays.sprandn(rng, m, n, 0.15)
    V = randn(rng, SparseArrays.nnz(csc), B)
    instance(b) = SparseArrays.SparseMatrixCSC(m, n, csc.colptr, csc.rowval, V[:, b])
    for (alpha, beta) in coefficients, adjoint in (false, true)
        rows = MadNLP.MadCore.sparse_rows(adjoint ? csc' : csc)
        product!, kernel! = adjoint ? (MadNLP.MadCore.batch_adjoint_mul!, ext._batch_adjoint_mul!) : (MadNLP.MadCore.batch_mul!, ext._batch_mul_scaled!)
        rows_out, rows_in = adjoint ? (n, m) : (m, n)
        X, Y0 = randn(rng, rows_in, B), randn(rng, rows_out + 4, B)
        # the result in some rows of a matrix, as the parts of the KKT vectors
        Y, Y_kernel = copy(Y0), copy(Y0)
        product!(view(Y, 3:(rows_out + 2), :), rows, V, X, mask, alpha, beta)
        kernel!(view(Y_kernel, 3:(rows_out + 2), :), rows, V, X, mask, alpha, beta)
        @test isequal(Y_kernel, Y)
        for b in 1:B
            expected = copy(Y0[:, b])
            mask[b] && mul!(view(expected, 3:(rows_out + 2)), adjoint ? instance(b)' : instance(b), X[:, b], alpha, beta)
            @test isequal(Y[:, b], expected)
        end
    end
    # the product with a symmetric matrix whose lower triangle is stored, with entries above
    # the diagonal that are not read and rows without a diagonal entry
    n = 35
    L = tril(SparseArrays.sprandn(rng, n, n, 0.2)) + SparseArrays.sparse([1, 2, 5], [7, 9, 30], [1.0, 2.0, 3.0], n, n)
    rows = MadNLP.MadCore.symmetric_rows(L)
    V = randn(rng, SparseArrays.nnz(L), B)
    for (alpha, beta) in coefficients
        X, Y0 = randn(rng, n, B), randn(rng, n, B)
        Y, Y_kernel = copy(Y0), copy(Y0)
        MadNLP.MadCore.batch_symmetric_mul!(Y, rows, V, X, mask, alpha, beta)
        ext._batch_symmetric_mul!(Y_kernel, rows, V, X, mask, alpha, beta)
        @test isequal(Y_kernel, Y)
        for b in 1:B
            S = Symmetric(SparseArrays.SparseMatrixCSC(n, n, L.colptr, L.rowval, V[:, b]), :L)
            @test isequal(Y[:, b], mask[b] ? mul!(copy(Y0[:, b]), S, X[:, b], alpha, beta) : Y0[:, b])
        end
    end
    # the condensation H + Σx + Jt D Jt'
    n, m = 25, 18
    # with the indices of the matrices of the KKT systems
    H = SparseArrays.SparseMatrixCSC{Float64, Int32}(tril(SparseArrays.sprandn(rng, n, n, 0.15)))
    Jt = SparseArrays.SparseMatrixCSC{Float64, Int32}(SparseArrays.sprandn(rng, n, m, 0.2))
    aug, dptr, hptr, jptr = MadNLP.build_condensed_aug_symbolic(H, Jt)
    map = MadNLP.MadCore.condensed_map(SparseArrays.nnz(aug), dptr, hptr, jptr, zeros(0))
    VH, VJ = randn(rng, SparseArrays.nnz(H), B), randn(rng, SparseArrays.nnz(Jt), B)
    pr_diag, D = randn(rng, n + 3, B), randn(rng, m, B)
    AUG, AUG_kernel = fill(NaN, SparseArrays.nnz(aug), B), fill(NaN, SparseArrays.nnz(aug), B)
    MadNLP.MadCore.batch_condense!(AUG, map, VH, pr_diag, VJ, D, mask)
    ext._batch_condense!(AUG_kernel, map, VH, pr_diag, VJ, D, mask)
    @test isequal(AUG_kernel, AUG)
    for b in 1:B
        if mask[b]
            Hb = SparseArrays.SparseMatrixCSC(n, n, H.colptr, H.rowval, VH[:, b])
            Jb = SparseArrays.SparseMatrixCSC(n, m, Jt.colptr, Jt.rowval, VJ[:, b])
            MadNLP.build_condensed_aug_coord!(aug, pr_diag[:, b], Hb, Jb, D[:, b], dptr, hptr, jptr)
            @test isequal(AUG[:, b], aug.nzval)
        else
            @test all(isnan, AUG[:, b])
        end
    end
    @test SparseArrays.nnz(aug) > n && !any(isnan, AUG[:, 1])
    # the sweep of the scaling of the scaled factorization
    n = 50
    S = SparseArrays.sprandn(rng, n, n, 0.1)
    S = S + S'
    absnz, d = abs.(randn(rng, SparseArrays.nnz(S), B)), 0.5 .+ rand(rng, n, B)
    absnz[S.colptr[4]:(S.colptr[5] - 1), :] .= 0 # a column of zeros keeps its scaling
    DN, DN_kernel = fill(NaN, n, B), fill(NaN, n, B)
    MadNLP.MadCore.batch_scaling_sweep!(DN, d, S.colptr, S.rowval, absnz, mask)
    ext._batch_scaling_sweep!(DN_kernel, d, S.colptr, S.rowval, absnz, mask)
    @test isequal(DN_kernel, DN)
    for b in 1:B
        expected = mask[b] ? MadNLP.MadCore.scaling_sweep!(zeros(n), d[:, b], S.colptr, S.rowval, absnz[:, b], Int[]) : fill(NaN, n)
        @test isequal(DN[:, b], expected)
    end
    @test DN[4, 1] == d[4, 1]
end
