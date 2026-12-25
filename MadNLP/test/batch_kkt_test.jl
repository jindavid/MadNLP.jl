# The KKT systems of a batch of several instances: each instance has the results of the KKT system of
# its model alone, bit for bit.
using LinearAlgebra, Random

const MC = MadNLP.MadCore

# values for the KKT system of one instance, with an indefinite Hessian that is regularized enough
function fill_kkt!(kkt, rng)
    randn!(rng, kkt.hess)
    randn!(rng, MC.get_jacobian(kkt))
    MC.compress_jacobian!(kkt)
    MC.compress_hessian!(kkt)
    fill!(kkt.reg, 0.0)
    fill!(kkt.du_diag, 0.0)
    # the distances to the bounds, xˡ - x and x - xᵘ; xˡ and xᵘ change places in the scaled system
    s = kkt isa MadNLP.ScaledSparseKKTSystem ? 1 : -1
    for v in (kkt.l_diag, kkt.u_diag)
        v .= s .* (rand(rng, length(v)) .+ 0.1)
    end
    for v in (kkt.l_lower, kkt.u_lower)
        v .= rand(rng, length(v))
    end
    MC.set_aug_diagonal!(kkt)
    MC.regularize_diagonal!(kkt, 50.0, 1.0e-6)
    return
end

function sparse_kkt(KKT, nlp, linear_solver; options...)
    cb = MadNLP.create_callback(MadNLP.SparseCallback, nlp)
    return MadNLP.create_kkt_system(KKT, cb, linear_solver; opt_linear_solver = MadNLP.default_options(linear_solver), options...)
end
counters(B) = MC.BatchVector([MadNLP.MadNLPCounters(start_time = 0.0) for _ in 1:B])
same_bits(u, v) = reinterpret(UInt64, MadNLP.full(u)) == reinterpret(UInt64, MadNLP.full(v))

@testset "KKT systems of a batch, $(nameof(KKT)), $name, $(nameof(typeof(kkt_scaler)))" for KKT in
        (MadNLP.SparseKKTSystem, MadNLP.SparseUnreducedKKTSystem, MadNLP.SparseCondensedKKTSystem, MadNLP.ScaledSparseKKTSystem),
        (name, nlp) in (
            "HS15" => MadNLPTests.HS15Model(; dense = false),
            "chain" => MadNLP.PrecompileChainModel(100, Float64[]),
            "chain with a fixed variable" => MadNLP.PrecompileChainModel(100, Float64[]; fixed = true),
        ),
        kkt_scaler in (MadNLP.NoScaler(), MadNLP.RuizScaler())

    B = 4
    M = MC.Mask([true, false, true, true])
    batched = sparse_kkt(KKT, nlp, MadNLP.MumpsSolver; batch_size = B, kkt_scaler)
    singles = [sparse_kkt(KKT, nlp, MadNLP.MumpsSolver; kkt_scaler) for _ in 1:B]
    @test MC.nbatch(batched) == B
    @test all(b -> typeof(MC.column(batched, b)) == typeof(singles[b]), 1:B)

    # the factorizations
    MC.initialize!(batched, MC.allcolumns(batched))
    foreach(MC.initialize!, singles)
    for b in 1:B
        fill_kkt!(MC.column(batched, b), Random.MersenneTwister(b))
        fill_kkt!(singles[b], Random.MersenneTwister(b))
    end
    MC.build_kkt!(batched, M)
    MC.factorize!(batched.linear_solver, M)
    for kkt in singles
        MC.build_kkt!(kkt)
        MC.factorize!(kkt.linear_solver)
    end
    @test all(b -> MC.inertia(batched.linear_solver, b) == MC.inertia(singles[b].linear_solver), M)
    @test all(b -> MC.member_error(batched.linear_solver, b) === nothing, 1:B)
    # the operators of each instance have its matrices
    if hasproperty(batched, :ops)
        same_op(op, transa) = all(b -> op(MC.column(batched, b), transa) == op(singles[b], transa), 1:B)
        @test all(same_op(op, transa) for op in (MC.hess_op, MC.jac_op), transa in ('N', 'T'))
    end

    # the products and the solves; instance 2 is not in the mask
    p1 = MadNLP.UnreducedKKTVector(singles[1])
    p = MadNLP.UnreducedKKTVector(batched, MC.batch(MadNLP.full(p1), B))
    @test MC.nbatch(p) == B && typeof(MC.column(p, 2)) == typeof(p1)
    randn!(Random.MersenneTwister(7), MadNLP.full(p).data)
    ps = [copy(p1) for _ in 1:B]
    foreach(b -> copyto!(MadNLP.full(ps[b]), MadNLP.full(MC.column(p, b))), 1:B)
    w, ws = copy(p), map(copy, ps)
    mul!(w, batched, p, -1.0, 1.0, M)
    foreach(b -> mul!(ws[b], singles[b], ps[b], -1.0, 1.0), M)
    @test all(b -> same_bits(MC.column(w, b), ws[b]), 1:B)
    MC.solve_kkt!(batched, w, M)
    foreach(b -> MC.solve_kkt!(singles[b], ws[b]), M)
    @test all(b -> same_bits(MC.column(w, b), ws[b]), 1:B)

    # the refined solves
    for Iterator in (MadNLP.RichardsonIterator, MadNLP.KrylovIterator)
        icnt = counters(B)
        solved = MC.solve_refine!(w, Iterator(batched; cnt = icnt[1], icnt), p, copy(p), M)
        for b in M
            cnt = only(counters(1))
            @test solved[b] == MC.solve_refine!(ws[b], Iterator(singles[b]; cnt), ps[b], copy(ps[b]))
            @test same_bits(MC.column(w, b), ws[b]) && icnt[b].ir == cnt.ir
        end
        @test same_bits(MC.column(w, 2), ws[2]) && icnt[2].ir == 0
    end
end

# The refinements of a batch whose instances behave differently: each runs as the refinement of its KKT system alone.
@testset "Refinements of different lengths, $(nameof(Iterator)), $options" for (Iterator, options) in (
        (MadNLP.RichardsonIterator, (;)),
        (MadNLP.KrylovIterator, (; krylov_memory = 2)), # runs of more than two steps allocate more vectors
        (MadNLP.KrylovIterator, (; krylov_memory = 2, krylov_flexible = true)),
    )
    # the preconditioners, by what the linear solver of each instance does to its solutions: exact, inexact,
    # singular, not finite; the right-hand side of instance 6 is zero, instance 7 throws, instance 8 is not in the mask
    inexact(a) = x -> (x .*= 1 .+ a .* sin.(1:length(x)))
    rank_one(x) = (x .= sin.(1:length(x)) .* sum(x))
    not_finite(x) = (x[1] = NaN)
    throwing(x) = throw(MC.SolveException())
    shapes = (identity, inexact(0.01), inexact(0.4), rank_one, not_finite, identity, throwing, identity)
    B = length(shapes)
    M = MC.Mask([b < B for b in 1:B])
    nlp = MadNLP.PrecompileChainModel(100, Float64[])
    batched = sparse_kkt(MadNLP.SparseKKTSystem, nlp, MadNLPTests.WrappedSolver; batch_size = B)
    singles = [sparse_kkt(MadNLP.SparseKKTSystem, nlp, MadNLPTests.WrappedSolver) for _ in 1:B]
    MC.initialize!(batched, MC.allcolumns(batched))
    foreach(MC.initialize!, singles)
    for b in 1:B, kkt in (MC.column(batched, b), singles[b])
        fill_kkt!(kkt, Random.MersenneTwister(b))
        MC.build_kkt!(kkt)
        MC.factorize!(kkt.linear_solver)
        kkt.linear_solver.wrapped.shape = shapes[b]
    end
    opt = MadNLP.default_options(Iterator, 1.0e-8)
    foreach(name -> setproperty!(opt, name, options[name]), keys(options))
    rhs = MadNLP.UnreducedKKTVector(batched, MC.batch(MadNLP.full(MadNLP.UnreducedKKTVector(singles[1])), B))
    randn!(Random.MersenneTwister(1), MadNLP.full(rhs).data)
    fill!(MadNLP.full(MC.column(rhs, 6)), 0.0)
    icnt, icnt_stopped = counters(B), counters(B)
    iterator = Iterator(batched; opt, cnt = icnt[1], icnt)
    stopped = Iterator(batched; opt, cnt = icnt_stopped[1], icnt = icnt_stopped)
    for max_iter_factor in (1, 3)
        x = copy(rhs)
        MadNLP.full(x).data .= 42.0
        solved = MC.solve_refine!(x, iterator, rhs, copy(rhs), M; max_iter_factor)
        for b in 1:6
            cnt = only(counters(1))
            single = MadNLP.UnreducedKKTVector(singles[b])
            b_rhs = copy(single)
            copyto!(MadNLP.full(b_rhs), MadNLP.full(MC.column(rhs, b)))
            @test solved[b] == MC.solve_refine!(single, Iterator(singles[b]; opt, cnt), b_rhs, copy(b_rhs); max_iter_factor)
            @test isequal(MadNLP.full(MC.column(x, b)), MadNLP.full(single)) && icnt[b].ir == cnt.ir
        end
        @test length(unique(icnt[b].ir for b in 1:5)) > 2
        @test solved[1] && !solved[5] && solved[6] && icnt[6].ir == 0
        @test !solved[7] && [MC.member_error(batched.linear_solver, b) for b in 1:B] == [b == 7 ? MC.SolveException() : nothing for b in 1:B]
        @test all(==(42.0), MadNLP.full(MC.column(x, 8))) && icnt[8].ir == 0

        # Refinements that stop after each run of GMRES, and go on in the next call, end the same (those of Richardson
        # do not stop), also after refinements that wait and are dropped.
        y, w = copy(rhs), copy(rhs)
        MC.solve_refine!(y, stopped, rhs, w, M; max_iter_factor, waiting = B)
        MC.forget_unfinished!(stopped)
        R, calls = copy!(MC.Mask(B), M), 0
        while any(R)
            calls += 1
            solved_stopped = MC.solve_refine!(y, stopped, rhs, w, R; max_iter_factor, waiting = B)
            filter!(R) do b
                MC.is_unfinished(stopped, b) && return true
                @test isequal(MadNLP.full(MC.column(y, b)), MadNLP.full(MC.column(x, b)))
                @test icnt_stopped[b].ir == icnt[b].ir && solved_stopped[b] == solved[b]
                return false
            end
        end
        @test Iterator === MadNLP.KrylovIterator ? 1 < calls <= opt.krylov_max_cycles : calls == 1
    end
end

@testset "An exception of a linear solver is that of its instance" begin
    B = 3
    M = Base.OneTo(B)
    kkt = sparse_kkt(MadNLP.SparseKKTSystem, MadNLP.PrecompileChainModel(100, Float64[]), MadNLPTests.WrappedSolver; batch_size = B)
    ls = kkt.linear_solver
    MC.initialize!(kkt, M)
    refactorize!() = (MC.build_kkt!(kkt, M); MC.factorize!(ls, M); [MC.member_error(ls, b) for b in M])
    foreach(b -> fill_kkt!(MC.column(kkt, b), Random.MersenneTwister(b)), M)
    # the factorization of instance 2 throws
    MC.column(kkt, 2).pr_diag[1] = NaN
    @test refactorize!() == [nothing, MC.FactorizationException(), nothing]
    w = MadNLP.UnreducedKKTVector(kkt, MC.batch(MadNLP.full(MadNLP.UnreducedKKTVector(MC.column(kkt, 1))), B))
    MadNLP.full(w).data .= 1.0
    # its next factorization succeeds, and the solve of instance 3 throws
    fill_kkt!(MC.column(kkt, 2), Random.MersenneTwister(2))
    @test refactorize!() == [nothing, nothing, nothing]
    MC.column(ls, 3).wrapped.shape = x -> throw(MC.SolveException())
    MC.solve_kkt!(kkt, w, M)
    @test [MC.member_error(ls, b) for b in M] == [nothing, nothing, MC.SolveException()]
    @test all(b -> all(isfinite, MadNLP.full(MC.column(w, b))), 1:2)
    # an interrupt is not kept for an instance
    @test_throws InterruptException MC.keep_error!(() -> throw(InterruptException()), ls, 2)
end
