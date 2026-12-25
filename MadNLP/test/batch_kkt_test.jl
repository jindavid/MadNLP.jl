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
