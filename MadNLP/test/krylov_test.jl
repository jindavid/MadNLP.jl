using Krylov, LinearAlgebra, Random, SparseArrays

@testset "KrylovIterator" begin
    test_madnlp(
        "KrylovIterator",
        () -> MadNLP.Optimizer(iterator = KrylovIterator, print_level = MadNLP.ERROR),
        [],
    )

    # With an inexact factorization (a large dual shift) and one GMRES step per cycle, the
    # solution reaches krylov_tol only through restarts from the true residual.
    MC = MadNLP.MadCore
    solver = MadNLP.MadNLPSolver(
        MadNLPTests.HS15Model();
        callback = MadNLP.SparseCallback,
        kkt_system = MadNLP.SparseKKTSystem,
        linear_solver = MadNLP.CHOLMODSolver,
        cholmod_algorithm = MadNLP.LDL,
        dual_shift = 1.0e-4,
        iterator = KrylovIterator,
        krylov_max_iter = 1,
        krylov_max_cycles = 20,
        max_iter = 3,
        print_level = MadNLP.ERROR,
    )
    MadNLP.solve!(solver)
    MadNLP.factorize_wrapper!(solver)
    b = MC.UnreducedKKTVector(solver.kkt)
    x = MC.UnreducedKKTVector(solver.kkt)
    w = MC.UnreducedKKTVector(solver.kkt)
    MC.full(b) .= 1.0:length(MC.full(b))
    @test MC.solve_refine!(x, solver.iterator, b, w)
    copyto!(MC.full(w), MC.full(b))
    mul!(w, solver.kkt, x, -1.0, 1.0)
    residual_ratio = norm(MC.full(w), Inf) / (norm(MC.full(x), Inf) + norm(MC.full(b), Inf))
    @test solver.iterator.cnt.ir > 1
    @test residual_ratio < solver.iterator.opt.krylov_tol
end

# The GMRES refinement of one instance by Krylov.jl's `gmres!` (`fgmres!` with the option
# `krylov_flexible`), on its KKT system as an operator and its factorized KKT system as a right
# preconditioner: the reference of KrylovIterator.
struct ReferenceGMRES{K, V, W}
    kkt::K
    x::V # the vectors of the operator and of the preconditioner
    y::V
    z::V
    workspace::W
end
function ReferenceGMRES(kkt, opt)
    n = length(MadNLP.full(MadNLP.MadCore.UnreducedKKTVector(kkt)))
    vectors = [MadNLP.MadCore.UnreducedKKTVector(kkt) for _ in 1:3]
    workspace = (opt.krylov_flexible ? Krylov.FgmresWorkspace : Krylov.GmresWorkspace)(n, n, Vector{Float64}; memory = opt.krylov_memory)
    return ReferenceGMRES(kkt, vectors..., workspace)
end
struct ReferenceOperator{R}
    ref::R
end
Base.size(A::ReferenceOperator) = (n = length(MadNLP.full(A.ref.x)); (n, n))
Base.size(A::ReferenceOperator, i::Integer) = size(A)[i]
Base.eltype(::ReferenceOperator) = Float64
function LinearAlgebra.mul!(y::AbstractVector, A::ReferenceOperator, x::AbstractVector)
    copyto!(MadNLP.full(A.ref.x), x)
    mul!(A.ref.y, A.ref.kkt, A.ref.x, 1.0, 0.0)
    return copyto!(y, MadNLP.full(A.ref.y))
end
struct ReferencePreconditioner{R}
    ref::R
end
function LinearAlgebra.ldiv!(y::AbstractVector, P::ReferencePreconditioner, x::AbstractVector)
    copyto!(MadNLP.full(P.ref.z), x)
    MadNLP.solve_kkt!(P.ref.kkt, P.ref.z)
    return copyto!(y, MadNLP.full(P.ref.z))
end
# the solution, the GMRES steps and whether the solve succeeded
function refine(ref::ReferenceGMRES, b::Vector{Float64}, opt; max_iter_factor = 1)
    x = MadNLP.MadCore.UnreducedKKTVector(ref.kkt)
    w = MadNLP.MadCore.UnreducedKKTVector(ref.kkt)
    norm_b = norm(b, Inf)
    norm_b == 0 && return (MadNLP.full(x), 0, true)
    copyto!(MadNLP.full(w), b)
    steps, ratio = 0, Inf
    for _ in 1:opt.krylov_max_cycles
        (opt.krylov_flexible ? Krylov.fgmres! : Krylov.gmres!)(
            ref.workspace, ReferenceOperator(ref), MadNLP.full(w); N = ReferencePreconditioner(ref), ldiv = true,
            atol = 0.0, rtol = opt.krylov_tol, itmax = max_iter_factor * opt.krylov_max_iter,
        )
        MadNLP.full(x) .+= Krylov.solution(ref.workspace)
        steps += Krylov.iteration_count(ref.workspace)
        copyto!(MadNLP.full(w), b)
        mul!(w, ref.kkt, x, -1.0, 1.0)
        ratio = norm(MadNLP.full(w), Inf) / (min(norm(MadNLP.full(x), Inf), 1.0e6 * norm_b) + norm_b)
        (ratio < opt.krylov_tol || !isfinite(ratio)) && break
    end
    return (MadNLP.full(x), steps, ratio < opt.krylov_acceptable_tol)
end

@testset "GMRES in lockstep: each instance runs Krylov.jl's GMRES, bit for bit (krylov_flexible = $flexible)" for flexible in (false, true)
    MC = MadNLP.MadCore
    bits(v) = reinterpret(UInt64, v)
    # preconditioners, by the shape of the solutions of the linear solver: exact, inexact, slow, singular (GMRES breaks down), not finite, throwing
    inexact(a) = x -> (x .*= 1 .+ a .* sin.(1:length(x)))
    reversed(x) = (x .= 1.0e-3 .* reverse(x))
    rank_one(x) = (x .= sin.(1:length(x)) .* sum(x))
    not_finite(x) = (x[1] = NaN)
    throwing(x) = throw(MC.SolveException())
    chain(a) = (m = MadNLP.PrecompileChainModel(100, Float64[]); m.meta.x0 .= 0.5 .+ a .* sin.(1:length(m.meta.x0)); m)
    families = (
        # KKT vectors shorter than 32 (where `norm` is not BLAS's) and longer ones
        "HS15" => () -> [MadNLPTests.HS15Model(; x0, dense = false) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0], [3.0, -1.0], [1.5, 0.5], [2.0, 2.0], [-1.0, 2.0], [0.2, 0.7], [1.0, -1.0])],
        "chain" => () -> [chain(a) for a in (0.0, 0.3, 0.45, -0.2, 0.1, -0.35, 0.25, 0.05, -0.1)],
    )
    shapes = (identity, inexact(0.3), inexact(0.8), reversed, rank_one, not_finite, throwing, identity, identity)
    scales = (1.0, 1.0e-6, 1.0, 1.0e5, 1.0, 1.0e3, 1.0, 0.0, 1.0)
    M = MC.Mask(9)
    foreach(b -> push!(M, b), 1:8) # instance 9 is not refined
    rng = Random.MersenneTwister(1)
    @testset "$name" for (name, family) in families
        solver = MadNLP.MadNLPSolver(
            MadNLP.BatchedModels(family()); preset = MadNLP.ShiftedPreset, linear_solver = MadNLPTests.WrappedSolver,
            dual_shift = 1.0e-3, max_iter = 3, print_level = MadNLP.ERROR,
        )
        MadNLP.solve!(solver)
        MadNLP.factorize_wrapper!(solver)
        kkt = solver.kkt
        member(b) = MC.column(kkt.linear_solver, b)
        foreach((b, shape) -> member(b).inner.shape = shape, 1:9, shapes)
        # two basis vectors in advance: runs of more steps allocate more
        opt = deepcopy(solver.iterator.opt)
        opt.krylov_memory = 2
        opt.krylov_flexible = flexible
        icnt = MC.BatchVector([MadNLP.MadNLPCounters(start_time = 0.0) for _ in 1:9])
        it = MC.KrylovIterator(kkt; opt, cnt = icnt[1], icnt)
        refs = [ReferenceGMRES(MC.column(kkt, b), opt) for b in 1:9]
        x, rhs, w = copy(solver.p), copy(solver.p), copy(solver.p)
        for max_iter_factor in (1, 3)
            for b in 1:9
                MC.column(MC.full(rhs), b) .= scales[b] .* randn(rng, size(MC.full(rhs), 1))
            end
            fill!(MC.full(x).data, 42.0)
            solves = [member(b).inner.solves for b in 1:9]
            solved = copy(MC.solve_refine!(x, it, rhs, w, M; max_iter_factor).values)
            solves = [member(b).inner.solves for b in 1:9] .- solves
            for b in (1:6..., 8)
                before = member(b).inner.solves
                xb, steps, ok = refine(refs[b], copy(MC.column(MC.full(rhs), b)), opt; max_iter_factor)
                # (the vectors of the reference stay not finite after the runs of instance 6)
                b == 6 || @test bits(MC.column(MC.full(x), b)) == bits(xb)
                @test it.icnt[b].ir == steps && solved[b] == ok && solves[b] == member(b).inner.solves - before
            end
            # runs of different lengths; a zero right-hand side takes no solve; the runs of the
            # preconditioner that is not finite take all their steps, more than the memory
            @test length(unique(it.icnt[b].ir for b in 1:6)) > 2
            @test solved[1] && solved[8] && solves[8] == 0 && all(iszero, MC.column(MC.full(x), 8))
            @test !solved[6] && it.icnt[6].ir == max_iter_factor * opt.krylov_max_iter > opt.krylov_memory
            # an instance whose solve throws leaves the refinement, which fails for it
            @test !solved[7] && MC.member_error(kkt.linear_solver, 7) isa MC.SolveException
            # an instance outside the mask is not touched
            @test all(==(42.0), MC.column(MC.full(x), 9)) && it.icnt[9].ir == 0 && solves[9] == 0
        end
    end
    @testset "a batch of one: $name" for (name, family) in families
        for shape in (identity, inexact(0.8), rank_one)
            solver = MadNLP.MadNLPSolver(
                first(family()); preset = MadNLP.ShiftedPreset, linear_solver = MadNLPTests.WrappedSolver,
                dual_shift = 1.0e-3, max_iter = 3, print_level = MadNLP.ERROR, krylov_flexible = flexible,
            )
            MadNLP.solve!(solver)
            MadNLP.factorize_wrapper!(solver)
            MC.column(solver.kkt.linear_solver, 1).inner.shape = shape
            it = MC.KrylovIterator(solver.kkt; opt = solver.iterator.opt, cnt = MadNLP.MadNLPCounters(start_time = 0.0))
            ref = ReferenceGMRES(MC.column(solver.kkt, 1), it.opt)
            x, rhs, w = copy(solver.p), copy(solver.p), copy(solver.p)
            for max_iter_factor in (1, 3)
                MC.full(rhs) .= randn(rng, length(MC.full(rhs)))
                ok = MC.solve_refine!(x, it, rhs, w; max_iter_factor)
                xb, steps, ok_ref = refine(ref, copy(MC.column(MC.full(rhs), 1)), it.opt; max_iter_factor)
                @test bits(MC.column(MC.full(x), 1)) == bits(xb) && it.cnt.ir == steps && ok == ok_ref
            end
        end
    end
    # a solve that is not finite leaves nothing in the work vectors that spoils the next one
    @testset "after a solve that is not finite, $B instances" for B in (1, 3)
        models = families[1][2]()[1:B]
        solver = MadNLP.MadNLPSolver(
            models; preset = MadNLP.ShiftedPreset, linear_solver = MadNLPTests.WrappedSolver,
            max_iter = 3, print_level = MadNLP.ERROR, krylov_flexible = flexible,
        )
        MadNLP.solve!(solver)
        MadNLP.factorize_wrapper!(solver)
        x, rhs, w = copy(solver.p), copy(solver.p), copy(solver.p)
        MC.full(rhs) .= randn(rng, size(MC.full(rhs)))
        solve() = copy(MC.solve_refine!(x, solver.iterator, rhs, w, MC.allcolumns(solver)).values)
        wrapped = MC.column(solver.kkt.linear_solver, B).inner
        reference = (solve(), copy(MC.full(x)))
        wrapped.shape = not_finite
        @test solve() == [b < B for b in 1:B]
        wrapped.shape = identity
        @test isequal((solve(), copy(MC.full(x))), reference) && all(first(reference))
    end
end

# An iterator of another package, with the method of `solve_refine!` for one system only: a solve without refinement
struct PlainSolve{T, KKT <: MadNLP.AbstractKKTSystem{T}} <: MadNLP.AbstractIterator{T}
    kkt::KKT
    cnt::MadNLP.MadNLPCounters
end
PlainSolve(kkt::MadNLP.AbstractKKTSystem{T}; opt, cnt, logger) where {T} = PlainSolve{T, typeof(kkt)}(kkt, cnt)
MadNLP.default_options(::Type{PlainSolve}, tol) = MadNLP.default_options(MadNLP.RichardsonIterator, tol)
function MadNLP.solve_refine!(x::VT, iterator::PlainSolve, b::VT, w::VT; max_iter_factor = 1) where {VT <: MadNLP.AbstractKKTVector}
    copyto!(MadNLP.full(x), MadNLP.full(b))
    MadNLP.solve_kkt!(iterator.kkt, x)
    iterator.cnt.ir = 1
    return true
end

# One with the method for a batch, which returns a new vector from each call. Its first solve of instance 2
# fails, and is tried again.
struct PlainBatchSolve{T, KKT <: MadNLP.AbstractKKTSystem{T}} <: MadNLP.AbstractIterator{T}
    kkt::KKT
    icnt::MadNLP.MadCore.BatchVector{<:MadNLP.MadNLPCounters}
    calls::Vector{Vector{Int}} # the instances of each call
end
PlainBatchSolve(kkt::MadNLP.AbstractKKTSystem{T}; opt, cnt, icnt, logger) where {T} = PlainBatchSolve{T, typeof(kkt)}(kkt, icnt, [])
MadNLP.default_options(::Type{PlainBatchSolve}, tol) = MadNLP.default_options(MadNLP.RichardsonIterator, tol)
function MadNLP.solve_refine!(x::VT, iterator::PlainBatchSolve, b::VT, w::VT, M; options...) where {VT <: MadNLP.AbstractKKTVector}
    MadNLP.MadCore.foreach_column(copyto!, M, MadNLP.full(x), MadNLP.full(b))
    MadNLP.solve_kkt!(iterator.kkt, x, M)
    push!(iterator.calls, collect(M))
    foreach(i -> iterator.icnt[i].ir = 1, M)
    return MadNLP.MadCore.BatchVector([i in M && (i != 2 || length(iterator.calls) > 1) for i in eachindex(iterator.icnt)])
end

@testset "Iterators of other packages" begin
    model() = MadNLPTests.HS15Model(; dense = false)
    solver = MadNLPSolver(model(); iterator = PlainSolve, print_level = MadNLP.ERROR)
    stats = MadNLP.solve!(solver)
    @test stats.status == MadNLP.SOLVE_SUCCEEDED
    @test stats.counters.backsolve_cnt >= stats.iter
    solver = MadNLPSolver([model() for _ in 1:3]; iterator = PlainBatchSolve, print_level = MadNLP.ERROR)
    @test all(r -> r.status == MadNLP.SOLVE_SUCCEEDED && r.iter == stats.iter, MadNLP.solve!(solver))
    empty!(solver.iterator.calls)
    @test MadNLP.solve_refine_wrapper!(solver.d, solver, solver.p, solver._w4, Base.OneTo(3)) == [true, true, true]
    @test solver.iterator.calls == [[1, 2, 3], [2]]
end

@testset "Scaled and shifted factorization" begin
    test_madnlp(
        "Ruiz scaling, dual shift, CHOLMOD LDL, GMRES",
        () -> MadNLP.Optimizer(
            kkt_system = MadNLP.SparseKKTSystem,
            linear_solver = MadNLP.CHOLMODSolver,
            cholmod_algorithm = MadNLP.LDL,
            cholmod_dbound = 1.0e-10,
            kkt_scaler = MadNLP.RuizScaler(),
            dual_shift = 1.0e-10,
            iterator = KrylovIterator,
            print_level = MadNLP.ERROR,
        ),
        [],
    )
    for scaler in (MadNLP.JacobiScaler(), MadNLP.MaxNormScaler(), MadNLP.RuizScaler())
        test_madnlp(
            "$(nameof(typeof(scaler))) with MUMPS",
            () -> MadNLP.Optimizer(kkt_system = MadNLP.SparseKKTSystem, kkt_scaler = scaler, print_level = MadNLP.ERROR),
            [],
        )
    end

    # Lower triangle of [H J'; J 0], every diagonal entry stored, as a sparse KKT system assembles it.
    # The constraint Jacobian has a repeated row.
    n, m = 4, 3
    H = Diagonal([2.0, 3.0, 1.0, 4.0])
    J = [1.0 1.0 0.0 0.0; 0.0 1.0 1.0 1.0; 1.0 1.0 0.0 0.0]
    I, Jc, V = findnz(sparse(LowerTriangular([Matrix(H) J'; J zeros(m, m)])))
    append!(I, (n + 1):(n + m)); append!(Jc, (n + 1):(n + m)); append!(V, zeros(m))
    A = sparse(I, Jc, V, n + m, n + m)
    K = Symmetric(A, :L)

    # A scaling alone does not change the solution of a nonsingular system.
    A2 = copy(A); A2[n + 3, n + 3] = -1.0
    for scaler in (MadNLP.JacobiScaler(), MadNLP.MaxNormScaler(), MadNLP.RuizScaler())
        opt = MadNLP.default_options(MadNLP.CHOLMODSolver)
        opt.cholmod_algorithm = MadNLP.LDL
        S = MadNLP.create_kkt_linear_solver(MadNLP.CHOLMODSolver, A2, n; opt, kkt_scaler = scaler)
        MadNLP.factorize!(S)
        b = collect(1.0:(n + m))
        @test MadNLP.solve_linear_system!(S, copy(b)) ≈ Symmetric(A2, :L) \ b
    end

    # The dual shift and the pivot bound keep the inertia of the rank-deficient matrix free of zeros.
    opt = MadNLP.default_options(MadNLP.CHOLMODSolver)
    opt.cholmod_algorithm = MadNLP.LDL
    opt.cholmod_dbound = 1.0e-10
    S = MadNLP.create_kkt_linear_solver(MadNLP.CHOLMODSolver, A, n; opt, kkt_scaler = MadNLP.RuizScaler(), dual_shift = 1.0e-10)
    MadNLP.factorize!(S)
    @test MadNLP.inertia(S) == (n, 0, m)
end
