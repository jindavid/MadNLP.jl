using LinearAlgebra

@testset "[KKT vector] $KKTVector" for KKTVector in [
    MadNLP.UnreducedKKTVector,
]
    T = Float64
    VT = Vector{Float64}
    n, m = 10, 20
    nlb, nub = 5, 6

    ind_lb = [2,3,4]
    ind_ub = [4,5,6]
    rhs = KKTVector(VT, n, m, nlb, nub, ind_lb, ind_ub)
    @test length(rhs) == length(MadNLP.full(rhs))
    @test MadNLP.number_primal(rhs) == length(MadNLP.primal(rhs)) == n
    @test MadNLP.number_dual(rhs) == length(MadNLP.dual(rhs)) == m
    @test norm(rhs) == 0

    fill!(rhs, one(T))
    @test norm(rhs) == sqrt(length(rhs))

    # Test copy
    copy_rhs = copy(rhs)
    @test MadNLP.full(rhs) == MadNLP.full(copy_rhs)
end

@testset "[KKT system] $(KKTSystem)" for (KKTSystem, Callback) in [
    (MadNLP.SparseKKTSystem, MadNLP.SparseCallback),
    (MadNLP.SparseUnreducedKKTSystem, MadNLP.SparseCallback),
    (MadNLP.SparseCondensedKKTSystem, MadNLP.SparseCallback),
    (MadNLP.ScaledSparseKKTSystem, MadNLP.SparseCallback),
    (MadNLP.DenseKKTSystem, MadNLP.DenseCallback),
    (MadNLP.DenseCondensedKKTSystem, MadNLP.DenseCallback),
]
    linear_solver = MadNLP.LapackCPUSolver

    nlp = MadNLPTests.HS15Model()
    cb = MadNLP.create_callback(
        Callback, nlp,
    )

    kkt = MadNLP.create_kkt_system(
        KKTSystem,
        cb,
        linear_solver;
    )
    MadNLPTests.test_kkt_system(kkt, cb)
end

@testset "[KKT system] $(KKTSystem)+LBFGS" for (KKTSystem, Callback) in [
    (MadNLP.SparseKKTSystem, MadNLP.SparseCallback),
    (MadNLP.SparseUnreducedKKTSystem, MadNLP.SparseCallback),
    (MadNLP.SparseCondensedKKTSystem, MadNLP.SparseCallback),
    (MadNLP.ScaledSparseKKTSystem, MadNLP.SparseCallback),
]
    linear_solver = MadNLP.LapackCPUSolver
    nlp = MadNLPTests.HS15Model()
    cb = MadNLP.create_callback(Callback, nlp)
    # Define options for LBFGS
    p = 20
    qn_options = MadNLP.QuasiNewtonOptions(; max_history=p)

    kkt = MadNLP.create_kkt_system(
        KKTSystem,
        cb,
        linear_solver;
        hessian_approximation=MadNLP.CompactLBFGS,
        qn_options=qn_options,
    )
    @test isa(kkt.quasi_newton, MadNLP.CompactLBFGS)
    # Test options are correctly passed to MadNLP
    @test kkt.quasi_newton.max_mem == p
end


# The KKT system of a batch of one instance runs the operations of the KKT system of that instance
# on the same memory: each operation of the batch gives the bits of the instance's.
@testset "[KKT system] batch of one $(KKTSystem)" for KKTSystem in [
        MadNLP.SparseKKTSystem,
        MadNLP.SparseUnreducedKKTSystem,
        MadNLP.SparseCondensedKKTSystem,
        MadNLP.ScaledSparseKKTSystem,
    ]
    nlp = MadNLPTests.HS15Model()
    cb = MadNLP.create_callback(MadNLP.SparseCallback, nlp)
    x0 = NLPModels.get_x0(nlp)
    y0 = NLPModels.get_y0(nlp)
    bits(v) = reinterpret(UInt64, vec(collect(v)))

    single = MadNLP.create_kkt_system(KKTSystem, cb, MadNLP.LapackCPUSolver)
    member = MadNLP.create_kkt_system(KKTSystem, cb, MadNLP.LapackCPUSolver)
    kkt = MadNLP.batch(member)
    M = MadNLP.allcolumns(1)
    @test MadNLP.column(kkt, 1) === member
    @test MadNLP.column(kkt.pr_diag, 1) === member.pr_diag
    @test kkt.linear_solver === member.linear_solver

    # the operations of one instance on `single`, those of the batch on `kkt`
    for (k, batched) in ((single, false), (kkt, true))
        MadNLP.initialize!(k)
        MadNLP.eval_jac_callback!(cb, x0, MadNLP.column(MadNLP.get_jacobian(k), 1))
        batched ? MadNLP.compress_jacobian!(k, M) : MadNLP.compress_jacobian!(k)
        MadNLP.eval_lag_hess_callback!(cb, x0, y0, MadNLP.column(MadNLP.get_hessian(k), 1))
        batched ? MadNLP.compress_hessian!(k, M) : MadNLP.compress_hessian!(k)
        fill!(k.l_lower, 1.0e-3)
        fill!(k.u_lower, 1.0e-3)
        MadNLP.set_aug_diagonal!(k)
        MadNLP.regularize_diagonal!(k, 1.0e-4, 1.0e-8)
        batched ? MadNLP.build_kkt!(k, M) : MadNLP.build_kkt!(k)
        batched ? MadNLP.factorize!(k.linear_solver, M) : MadNLP.factorize!(k.linear_solver)
    end
    @test bits(kkt.pr_diag) == bits(single.pr_diag)

    w1 = MadNLP.UnreducedKKTVector(single)
    w = MadNLP.batch(MadNLP.UnreducedKKTVector(kkt))
    @test size(MadNLP.full(w)) == (length(MadNLP.full(w1)), 1)
    v = randn(length(MadNLP.full(w1)))
    copyto!(MadNLP.full(w1), v)
    copyto!(MadNLP.full(w), v)
    MadNLP.solve_kkt!(single, w1)
    MadNLP.solve_kkt!(kkt, w, M)
    @test bits(MadNLP.full(w)) == bits(MadNLP.full(w1))
    y1, y = copy(w1), copy(w)
    mul!(y1, single, w1, 1.0, 0.0)
    mul!(y, kkt, w, 1.0, 0.0, M)
    @test bits(MadNLP.full(y)) == bits(MadNLP.full(y1))
end
