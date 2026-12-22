using Test, LinearAlgebra, SparseArrays, Random
using CUDA
using MadCore, MadNLPCore, cuMadNLP

# RoutedCholeskyBatchSolver with LDLᵀ factorizations (the augmented KKT systems of ShiftedPreset)
# against the eigenvalues and a dense solve, on the host, of the matrix that each member
# factorized last: calls of many members (the signed factorization of the kernels) and of few
# (cuDSS, one matrix per member), members with another inertia than the expected one in either,
# members whose values are not finite, and a batch without a call of few members against the
# kernels alone, bit for bit.

const RoutedSigned = Base.get_extension(MadCore, :MadCoreCUDSSExt).KernelCholesky

# The pattern of the lower triangle of a KKT matrix: a sparse primal block of order `np`, a
# diagonal dual block of order `nd`, and a coupling of full rank.
function routed_signed_pattern(rng, np, nd; density = 0.1)
    H = sprand(rng, np, np, density)
    H = tril(H + H') + I
    J = sprand(rng, nd, np, 2 * density) + sparse(1:nd, 1:nd, 1.0, nd, np)
    return SparseMatrixCSC{Float64, Cint}([H spzeros(np, nd); J sparse(1.0I, nd, nd)])
end

# Random values on the pattern: a diagonally dominant primal block and a negative dual
# diagonal, so that the matrix has `np` positive and `nd` negative eigenvalues. The primal
# diagonal entries `flips` are negative (another inertia).
function routed_signed_values(rng, P, np; flips = ())
    n, rows = size(P, 1), rowvals(P)
    v = 0.3 .* randn(rng, nnz(P))
    offdiagonal = zeros(n)
    for j in 1:n, k in nzrange(P, j)
        rows[k] == j && continue
        offdiagonal[rows[k]] += abs(v[k])
        offdiagonal[j] += abs(v[k])
    end
    for j in 1:n, k in nzrange(P, j)
        rows[k] == j || continue
        v[k] = j in flips ? -1.0 : j > np ? -1.0 - rand(rng) : 1.0 + offdiagonal[j]
    end
    return v
end

# The options: those of CUDSSSolver under ShiftedPreset (an LDLᵀ factorization with a bound on
# the pivots and matching), with the saddle-point partition of the matrices if `partition`, as a
# KKT system declares it, and those of the routing.
function routed_signed_options(np, nd; partition = true, kwargs...)
    opt = MadCore.default_options(MadCore.CUDSSSolver)
    opt.cudss_algorithm = MadCore.LDL
    opt.cudss_pivot_epsilon = 1.0e-10
    opt.cudss_matching = true
    opt.cudss_deferred_analysis = true
    for (name, value) in kwargs
        setproperty!(opt, name, value)
    end
    partition && MadCore.set_block_structure!(opt, np, nd)
    return opt
end

routed_signed_dense(P, v) = Symmetric(Matrix(SparseMatrixCSC(size(P)..., SparseArrays.getcolptr(P), rowvals(P), v)), :L)
routed_signed_eigen(dense) = (e = eigvals(dense); (count(>(0), e), 0, count(<(0), e)))
routed_signed_mask(B, idx) = MadCore.Mask([b in idx for b in 1:B])

# A routed solver of `B` members with the pattern `P`, whose matrices have a primal block of
# order `np`, and for each member the matrix that it factorized last (`missing` before the first
# one, `nothing` if that failed) and its inertia, from its eigenvalues.
mutable struct RoutedSignedCase
    S::Any
    A::MadCore.BatchCSC
    reference::Vector{Any}
    inertias::Vector{NTuple{3, Int}}
    P::SparseMatrixCSC{Float64, Cint}
    np::Int
    rng::MersenneTwister
end
function RoutedSignedCase(P, np, B; partition = true, seed = 1, options...)
    A = MadCore.BatchCSC(CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(P), CUDA.zeros(Float64, nnz(P), B))
    opt = routed_signed_options(np, size(P, 1) - np; partition, options...)
    S = MadCore.create_linear_solver(MadCore.RoutedCholeskyBatchSolver, A; opt)
    return RoutedSignedCase(S, A, Any[missing for _ in 1:B], fill((-1, -1, -1), B), P, np, MersenneTwister(seed))
end

# New values for the members `idx`, those of `odd` with an indefinite primal block (another
# inertia than the others), and their factorization: every member is factorized and has the
# inertia of its own matrix, whichever solver took the call.
function routed_signed_factorize!(c::RoutedSignedCase, idx, odd = ())
    P, np, B = c.P, c.np, length(c.reference)
    for b in idx
        v = routed_signed_values(c.rng, P, np; flips = b in odd ? rand(c.rng, 1:np, 1 + b % 3) : ())
        c.reference[b] = routed_signed_dense(P, v)
        c.inertias[b] = routed_signed_eigen(c.reference[b])
        @test (c.inertias[b] != (np, 0, size(P, 1) - np)) == (b in odd)
        copyto!(view(nonzeros(c.A), :, b), v)
    end
    MadCore.factorize!(c.S, routed_signed_mask(B, idx))
    return check_routed_signed(c)
end

# The accuracy asked of a solve: that of the tests of the signed factorization of the kernels
# (an indefinite primal block may have small pivots).
routed_signed_close(c::RoutedSignedCase, b, x, rhs) =
    (y = c.reference[b] \ rhs; norm(x - y) <= (c.inertias[b][1] == c.np ? 1.0e-8 : 1.0e-5) * norm(y))

# The solve of the members `idx`: each has the solution of the matrix it factorized last, or its
# right-hand side if that failed; the columns of the other members are not changed.
function routed_signed_solve!(c::RoutedSignedCase, idx)
    n, B = size(c.P, 1), length(c.reference)
    R = randn(c.rng, n, B)
    X = CuMatrix(R)
    @test MadCore.solve!(c.S, X, routed_signed_mask(B, idx)) === X
    x = Array(X)
    for b in 1:B
        if b in idx && c.reference[b] isa Symmetric
            @test routed_signed_close(c, b, x[:, b], R[:, b])
        else
            @test x[:, b] == R[:, b]
        end
    end
    return check_routed_signed(c)
end

# Each member has the inertia of the matrix that it factorized last.
function check_routed_signed(c::RoutedSignedCase)
    n = size(c.P, 1)
    for b in eachindex(c.reference)
        ismissing(c.reference[b]) && continue
        @test MadCore.is_factorized(c.S, b) == (c.reference[b] isa Symmetric)
        @test MadCore.inertia(c.S, b) == (c.reference[b] isa Symmetric ? c.inertias[b] : (0, 1, n))
    end
    return
end

@testset "RoutedCholeskyBatchSolver, LDLᵀ" begin
    rng = MersenneTwister(2)
    np, nd = 30, 12
    n = np + nd
    P = routed_signed_pattern(rng, np, nd)
    B = 24

    @testset "the calls go to the kernels or to cuDSS by their members, partition $partition" for partition in (true, false)
        c = RoutedSignedCase(P, np, B; partition, routed_threshold = 4, routed_patience = 0)
        S = c.S
        @test S.threshold == 4 && S.kernels.workspace.plan.signed
        # many members: the signed factorization of the kernels; each member has its inertia
        routed_signed_factorize!(c, 1:B, (5, 11))
        routed_signed_solve!(c, 1:B)
        @test (S.kernel_calls, S.cudss_calls) == (1, 0)
        # few members: cuDSS, one matrix per member, which tells the inertia of each
        routed_signed_factorize!(c, [5, 9, 13], (9,))
        @test (S.kernel_calls, S.cudss_calls) == (1, 1) && count(!isnothing, S.members) == 3
        @test all(m -> m === nothing || m.opt.cudss_algorithm == MadCore.LDL, S.members)
        routed_signed_solve!(c, [5, 9, 13])
        routed_signed_factorize!(c, [9])
        # a solve of the members of both
        routed_signed_solve!(c, 1:B)
        routed_signed_solve!(c, [11, 13])
        # the kernels factorize them again
        routed_signed_factorize!(c, 1:B, (2,))
        @test all(S.in_kernels) && S.kernel_calls == 2
        routed_signed_solve!(c, 1:B)
        @test occursin("kernel LDL", MadCore.introduce(S)) && occursin("cuDSS", MadCore.introduce(S))
        @test !any(b -> MadCore.improve!(S, b), 1:B)
    end

    @testset "a member whose values are not finite fails alone in a call of the kernels" begin
        c = RoutedSignedCase(P, np, B; routed_threshold = 4, routed_patience = 0)
        routed_signed_factorize!(c, 1:B)
        V = nonzeros(c.A)
        bad = Array(view(V, :, 3))
        bad[SparseArrays.getcolptr(P)[2]] = NaN
        copyto!(view(V, :, 3), bad)
        MadCore.factorize!(c.S, routed_signed_mask(B, 1:B))
        c.reference[3] = nothing
        check_routed_signed(c)
        routed_signed_solve!(c, 1:B)
        # factorized again, by cuDSS, and solved with a member of the kernels
        routed_signed_factorize!(c, [3])
        routed_signed_solve!(c, [3, 4])
        @test c.S.kernel_calls == 2 && c.S.cudss_calls == 1
    end

    @testset "a batch without a call of few members: the calls of the kernels alone" begin
        rng = MersenneTwister(3)
        Vh = reduce(hcat, [routed_signed_values(rng, P, np; flips = b == 11 ? (4,) : ()) for b in 1:40])
        rhs = randn(rng, n, 40)
        function solutions(S)
            copyto!(S.values, Vh)
            MadCore.factorize!(S, routed_signed_mask(40, 1:40))
            X = CuMatrix(rhs)
            MadCore.solve!(S, X, routed_signed_mask(40, 1:40))
            MadCore.factorize!(S, routed_signed_mask(40, 20:40))
            MadCore.solve!(S, X, routed_signed_mask(40, 17:40))
            return Array(X), [MadCore.inertia(S, b) for b in 1:40]
        end
        A() = MadCore.BatchCSC(CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(P), CUDA.zeros(Float64, nnz(P), 40))
        opt = routed_signed_options(np, nd)
        routed = MadCore.create_linear_solver(MadCore.RoutedCholeskyBatchSolver, A(); opt)
        kernels = RoutedSigned.KernelCholeskyState(A(); opt)
        x, inertias = solutions(routed)
        y, kernel_inertias = solutions(kernels)
        @test x == y && inertias == kernel_inertias
        @test routed.threshold == 2 && routed.cudss_calls == 0
    end

    @testset "a batch of no more members than the threshold: every call in cuDSS, without the kernels" begin
        c = RoutedSignedCase(P, np, 2)
        @test c.S.kernels === nothing
        routed_signed_factorize!(c, 1:2, (2,))
        routed_signed_solve!(c, 1:2)
        @test c.S.cudss_calls == 1 && occursin("one matrix per member", MadCore.introduce(c.S))
        # more members than the threshold of the pattern (2): the kernels
        @test RoutedSignedCase(P, np, 3).S.threshold == 2
    end

    @testset "the rule of the threshold, and what the solver takes and refuses" begin
        rule(nnz_factor) = RoutedSigned.routed_signed_threshold((; nnz_factor))
        @test rule.((100, 19_845, 211_157, 274_439, 520_637, 1_067_364, 1_970_239, 10^8)) == (2, 2, 4, 4, 4, 4, 4, 4)
        A = MadCore.BatchCSC(CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(P), CUDA.zeros(Float64, nnz(P), 5))
        new(opt) = MadCore.create_linear_solver(MadCore.RoutedCholeskyBatchSolver, A; opt)
        # the options of ShiftedPreset, and the defaults of CUDSSSolver
        @test new(routed_signed_options(np, nd)) isa RoutedSigned.RoutedCholeskyState
        @test new(MadCore.default_options(MadCore.CUDSSSolver)) isa RoutedSigned.RoutedCholeskyState
        # a pivoting factorization, an analysis for each matrix, another factorization
        @test_throws "without pivoting" new(routed_signed_options(np, nd; cudss_pivot_type = 'B'))
        @test_throws "cudss_analysis_each_factorization" new(routed_signed_options(np, nd; cudss_analysis_each_factorization = true))
        @test_throws "cudss_reanalyze_on_improve" new(routed_signed_options(np, nd; cudss_reanalyze_on_improve = true))
        @test_throws "cudss_pivot_epsilon" new(routed_signed_options(np, nd; cudss_pivot_epsilon = -1.0))
        @test_throws "cudss_algorithm" new(routed_signed_options(np, nd; cudss_algorithm = MadCore.LU))
    end
end
