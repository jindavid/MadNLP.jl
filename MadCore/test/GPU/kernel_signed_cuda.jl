using Test, LinearAlgebra, SparseArrays, Random
using CUDA
using MadCore, MadNLPCore, cuMadNLP

# The signed factorization of the kernel Cholesky (KernelCholeskyState with cudss_algorithm = LDL)
# against the eigenvalues and a dense solve of each matrix on the host: matrices of KKT type of
# one sparsity pattern, some with another inertia than the others, singular ones, whose pivots
# are bounded, and members whose values are not finite.

const KernelSigned = Base.get_extension(MadCore, :MadCoreCUDSSExt).KernelCholesky

# The pattern of the lower triangle of a KKT matrix: a sparse primal block of order `np`, a
# diagonal dual block of order `nd`, and a coupling of full rank.
function kernel_signed_pattern(rng, np, nd; density = 0.1)
    H = sprand(rng, np, np, density)
    H = tril(H + H') + I
    J = sprand(rng, nd, np, 2 * density) + sparse(1:nd, 1:nd, 1.0, nd, np)
    return SparseMatrixCSC{Float64, Cint}([H spzeros(np, nd); J sparse(1.0I, nd, nd)])
end

# Random values on the pattern: a diagonally dominant primal block and a negative dual
# diagonal, so that the matrix has `np` positive and `nd` negative eigenvalues. The primal
# diagonal entries `flips` are negative (another inertia); `dual` replaces the dual diagonal;
# the rows `empty` of the dual block are zero (a singular matrix if their diagonal is zero).
function kernel_signed_matrix(rng, P, np; flips = (), dual = nothing, empty = ())
    L = copy(P)
    n, rows, v = size(L, 1), rowvals(L), nonzeros(L)
    v .= 0.3 .* randn(rng, length(v))
    offdiagonal = zeros(n)
    for j in 1:n, k in nzrange(L, j)
        rows[k] in empty && rows[k] != j && (v[k] = 0.0)
        rows[k] == j && continue
        offdiagonal[rows[k]] += abs(v[k])
        offdiagonal[j] += abs(v[k])
    end
    for j in 1:n, k in nzrange(L, j)
        rows[k] == j || continue
        v[k] = j in flips ? -1.0 : j > np ? (dual === nothing ? -1.0 - rand(rng) : dual) : 1.0 + offdiagonal[j]
    end
    return L
end

# The options: those of CUDSSSolver for an LDLᵀ factorization with the bound of the pivots of
# ShiftedPreset; with `partition`, the saddle-point partition of the matrices, as a KKT system
# declares it to the options of its linear solver: the rows of the dual block are then paired
# with rows of the primal block in the pivot order.
function kernel_signed_options(; partition = nothing, kwargs...)
    opt = MadCore.default_options(MadCore.CUDSSSolver)
    opt.cudss_algorithm = MadCore.LDL
    opt.cudss_pivot_epsilon = 1.0e-10
    opt.cudss_matching = true
    opt.cudss_deferred_analysis = true
    for (name, value) in kwargs
        setproperty!(opt, name, value)
    end
    partition === nothing || MadCore.set_block_structure!(opt, partition...)
    return opt
end

function kernel_signed_device(Ls)
    P = first(Ls)
    return MadCore.BatchCSC(CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(P), CuMatrix(reduce(hcat, nonzeros.(Ls))))
end
kernel_signed_batch(Ls; partition = nothing, kwargs...) =
    KernelSigned.KernelCholeskyState(kernel_signed_device(Ls); opt = kernel_signed_options(; partition, kwargs...))
kernel_signed_inertias(S, idx = 1:MadCore.nbatch(S)) = [MadCore.inertia(S, b) for b in idx]

kernel_signed_dense(L) = Symmetric(Matrix(L), :L)
# The inertia of the matrix from its eigenvalues, none of which is near zero.
kernel_signed_eigen(L) = (e = eigvals(kernel_signed_dense(L)); (count(>(0), e), 0, count(<(0), e)))
kernel_signed_error(x, y) = norm(x - y) / norm(y)
# The accuracy asked of a solve: an LDLᵀ factorization without pivoting is stable for the
# matrices with the expected inertia (quasi-definite); an indefinite primal block may have
# small pivots.
kernel_signed_tolerance(L, np) = kernel_signed_eigen(L)[1] == np ? 1.0e-8 : 1.0e-5
kernel_signed_solved(x, L, np, rhs) = kernel_signed_error(x, kernel_signed_dense(L) \ rhs) <= kernel_signed_tolerance(L, np)

# Members `odd` of `B` have an indefinite primal block: each member has the inertia of its own
# matrix and its solution, through calls on all members and on some, without a member being
# factorized again. With `paired`, the partition of the matrices is declared (the pivot order
# with the pairing of the dual block).
function test_kernel_signed(P, np, B, odd; paired = false, rng = MersenneTwister(B + length(odd)))
    n = size(P, 1)
    nd = n - np
    Ls = [kernel_signed_matrix(rng, P, np; flips = b in odd ? rand(rng, 1:np, 1 + b % 3) : ()) for b in 1:B]
    rhs = randn(rng, n, B)
    inertias = kernel_signed_eigen.(Ls)
    @test [i != (np, 0, nd) for i in inertias] == [b in odd for b in 1:B]
    partition = paired ? (np, nd) : nothing

    # one launch, the inertia of each member, whatever it is
    S = kernel_signed_batch(Ls; partition)
    V = S.values
    @test MadCore.is_inertia(S) && S.workspace.plan.signed
    MadCore.factorize!(S, 1:B)
    @test S.factorization_calls == 1
    @test kernel_signed_inertias(S) == inertias
    @test all(b -> MadCore.is_factorized(S, b), 1:B)
    # no pivot of these matrices is near the bound
    @test all(iszero, Array(S.workspace.replaced))
    X = CuMatrix(rhs)
    @test MadCore.solve!(S, X, 1:B) === X
    x = Array(X)
    @test all(b -> kernel_signed_solved(x[:, b], Ls[b], np, rhs[:, b]), 1:B)

    # some members, with new values: the others keep their factors, their inertias and their columns
    some = sort(B == 1 ? [1] : unique([1, B, (B + 1) ÷ 2]))
    Ls2 = copy(Ls)
    for b in some
        Ls2[b] = kernel_signed_matrix(rng, P, np; flips = b in odd ? () : (1 + b % np,))
        copyto!(view(V, :, b), nonzeros(Ls2[b]))
    end
    MadCore.factorize!(S, some)
    @test kernel_signed_inertias(S) == kernel_signed_eigen.(Ls2)
    X = CuMatrix(rhs)
    MadCore.solve!(S, X, some)
    x2 = Array(X)
    @test all(b -> x2[:, b] == rhs[:, b], setdiff(1:B, some))
    @test all(b -> kernel_signed_solved(x2[:, b], Ls2[b], np, rhs[:, b]), some)
    X = CuMatrix(rhs)
    MadCore.solve!(S, X, 1:B)
    x3 = Array(X)
    @test all(b -> kernel_signed_solved(x3[:, b], Ls2[b], np, rhs[:, b]), 1:B)

    # a member whose values are not finite fails alone: its inertia is the dummy one of a
    # failed factorization, the others are factorized and solved
    if B > 1
        b = first(some)
        bad = copy(nonzeros(Ls2[b]))
        bad[SparseArrays.getcolptr(P)[1 + b % np]] = NaN
        copyto!(view(V, :, b), bad)
        MadCore.factorize!(S, 1:B)
        @test [MadCore.is_factorized(S, c) for c in 1:B] == [c != b for c in 1:B]
        @test MadCore.inertia(S, b) == (0, 1, n)
        @test kernel_signed_inertias(S, setdiff(1:B, b)) == kernel_signed_eigen.(Ls2[setdiff(1:B, b)])
        X = CuMatrix(rhs)
        MadCore.solve!(S, X, 1:B)
        x4 = Array(X)
        @test x4[:, b] == rhs[:, b]
        @test all(c -> c == b || kernel_signed_solved(x4[:, c], Ls2[c], np, rhs[:, c]), 1:B)
    end
    return
end

@testset "The kernel Cholesky, LDLᵀ" begin
    rng = MersenneTwister(2)
    np, nd = 30, 12
    small = kernel_signed_pattern(rng, np, nd)
    large = kernel_signed_pattern(rng, 300, 120; density = 0.01)
    K = KernelSigned

    @testset "each member against its eigenvalues: $name, $B members, $(length(odd)) with another inertia, paired $paired" for (name, P, p, sizes) in
            (("order 42", small, np, (1, 7, 33, 130, 300)), ("order 420", large, 300, (3, 70))),
            B in sizes, odd in unique((Int[], [min(3, B)], unique([1, B, (B + 1) ÷ 2]), collect(1:B))), paired in (false, true)
        test_kernel_signed(P, p, B, odd; paired)
    end

    @testset "launch geometry and the interleaved copy of the values" begin
        for switches in ((K.INTERLEAVED_INPUT => false,), (K.INTERLEAVED_SHARED_SOLVE => false,), (K.INTERLEAVED_FACTOR_GEOMETRY => (1, 256), K.INTERLEAVED_SOLVE_GEOMETRY => (1, 256)))
            saved = [ref[] for (ref, _) in switches]
            try
                foreach(((ref, value),) -> ref[] = value, switches)
                for B in (5, 70, 260), paired in (false, true)
                    test_kernel_signed(small, np, B, unique([1, B]); paired)
                end
            finally
                foreach(((ref, _), value) -> ref[] = value, switches, saved)
            end
        end
    end

    @testset "the bound of the pivots" begin
        # Member 2 has a row of zeros in its dual block and a zero dual diagonal: a pivot that is
        # exactly zero is replaced by the positive bound and counts as positive, as cuDSS counts
        # it. Member 3 has the same row with the diagonal -1e-12, below the bound: the pivot is
        # replaced by the negative bound, and the inertia is the expected one.
        rng = MersenneTwister(3)
        n = np + nd
        Ls = [
            kernel_signed_matrix(rng, small, np), kernel_signed_matrix(rng, small, np; dual = 0.0, empty = (np + 4,)),
            kernel_signed_matrix(rng, small, np; dual = -1.0e-12, empty = (np + 4,)), kernel_signed_matrix(rng, small, np),
        ]
        # only the empty row has the small diagonal
        for b in (2, 3), j in (np + 1):n
            j == np + 4 || (nonzeros(Ls[b])[SparseArrays.getcolptr(small)[j]] = -1.0 - rand(rng))
        end
        S = kernel_signed_batch(Ls)
        MadCore.factorize!(S, 1:4)
        @test all(b -> MadCore.is_factorized(S, b), 1:4)
        @test kernel_signed_inertias(S) == [(np, 0, nd), (np + 1, 0, nd - 1), (np, 0, nd), (np, 0, nd)]
        @test Array(S.workspace.replaced) == [0, 1, 1, 0]
        @test S.workspace.eps == 1.0e-10
        rhs = randn(rng, n, 4)
        X = CuMatrix(rhs)
        MadCore.solve!(S, X, 1:4)
        x = Array(X)
        @test all(isfinite, x)
        @test all(b -> kernel_signed_error(x[:, b], kernel_signed_dense(Ls[b]) \ rhs[:, b]) <= 1.0e-8, (1, 4))
        # the solutions of the bounded members are those of their matrices with the bound on the diagonal
        for (b, bound) in ((2, 1.0e-10), (3, -1.0e-10))
            M = Matrix(kernel_signed_dense(Ls[b]))
            M[np + 4, np + 4] = bound
            @test kernel_signed_error(x[:, b], Symmetric(M) \ rhs[:, b]) <= 1.0e-6
        end
        # the default bound of the options that leave it to cuDSS
        S = kernel_signed_batch(Ls[1:1]; cudss_pivot_epsilon = 0.0)
        @test S.workspace.eps == 1.0e-13
    end

    @testset "the pairing of the dual block" begin
        # A zero dual diagonal: in the order of the pattern alone, a row of the dual block that
        # is eliminated before its primal neighbors has a zero pivot, which is bounded; ordered
        # right after a partner, no pivot is bounded, and the factorization is that of the matrix.
        rng = MersenneTwister(4)
        n, B = np + nd, 9
        Ls = [kernel_signed_matrix(rng, small, np; dual = 0.0) for b in 1:B]
        rhs = randn(rng, n, B)
        @test all(==((np, 0, nd)), kernel_signed_eigen.(Ls))
        # options that declare the partition of the matrices: paired
        S = kernel_signed_batch(Ls; partition = (np, nd))
        MadCore.factorize!(S, 1:B)
        @test all(b -> MadCore.is_factorized(S, b), 1:B)
        p = S.workspace.plan
        # every row of the dual block follows a primal neighbor in the pivot order
        follows(p) = all(j -> p.permutation[j] <= np || p.forwardptr[j + 1] > p.forwardptr[j], 1:n)
        @test follows(p)
        @test all(iszero, Array(S.workspace.replaced))
        @test all(==((np, 0, nd)), kernel_signed_inertias(S))
        X = CuMatrix(rhs)
        MadCore.solve!(S, X, 1:B)
        x = Array(X)
        @test all(b -> kernel_signed_error(x[:, b], kernel_signed_dense(Ls[b]) \ rhs[:, b]) <= 1.0e-5, 1:B)
        # the order of the pattern alone: options that do not declare the partition, or that ask
        # for it; the inertia is still that of the matrices
        S = kernel_signed_batch(Ls)
        MadCore.factorize!(S, 1:B)
        pattern = S.workspace.plan.permutation
        @test !follows(S.workspace.plan)
        @test any(!iszero, Array(S.workspace.replaced))
        @test all(==((np, 0, nd)), kernel_signed_inertias(S))
        S = kernel_signed_batch(Ls; partition = (np, nd), kernel_pairing = false)
        MadCore.factorize!(S, 1:B)
        @test S.workspace.plan.permutation == pattern
        @test all(==((np, 0, nd)), kernel_signed_inertias(S))
        # a pivot order of the options is taken as it is
        perm = randperm(rng, n)
        S = kernel_signed_batch(Ls; partition = (np, nd), cudss_user_perm = perm)
        @test S.workspace.plan.permutation == perm
        # a partition that is not one of the matrices
        @test_throws "set_block_structure!" kernel_signed_batch(Ls; partition = (np + 1, nd))
        # Cholesky factorizations of options that declare a partition are not paired
        spd = [SparseMatrixCSC{Float64, Cint}(sparse(1.0I, n, n) * (n + 1.0) + tril(sparse(Symmetric(L, :L)) .!= 0, -1) * 0.5) for L in Ls[1:2]]
        S = kernel_signed_batch(spd; partition = (np, nd), cudss_algorithm = MadCore.CHOLESKY)
        MadCore.factorize!(S, [1, 2])
        @test all(b -> MadCore.is_factorized(S, b), 1:2)
        @test !S.workspace.plan.signed
    end

    @testset "repeated factorizations with new values" begin
        rng = MersenneTwister(5)
        n, B = np + nd, 40
        Ls = [kernel_signed_matrix(rng, small, np) for b in 1:B]
        S = kernel_signed_batch(Ls; partition = (np, nd))
        for round in 1:4
            Ls = [kernel_signed_matrix(rng, small, np; flips = (b + round) % 5 == 0 ? (1 + b % np,) : ()) for b in 1:B]
            copyto!(S.values, reduce(hcat, nonzeros.(Ls)))
            rhs = randn(rng, n, B)
            MadCore.factorize!(S, 1:B)
            @test all(b -> MadCore.is_factorized(S, b), 1:B)
            @test kernel_signed_inertias(S) == kernel_signed_eigen.(Ls)
            X = CuMatrix(rhs)
            MadCore.solve!(S, X, 1:B)
            x = Array(X)
            @test all(b -> kernel_signed_solved(x[:, b], Ls[b], np, rhs[:, b]), 1:B)
        end
        @test S.factorization_calls == 4 && S.solve_calls == 4
    end

    @testset "the pivot order of the options" begin
        rng = MersenneTwister(8)
        n, B = np + nd, 20
        Ls = [kernel_signed_matrix(rng, small, np; flips = b == 7 ? (3,) : ()) for b in 1:B]
        rhs = randn(rng, n, B)
        perm = randperm(rng, n)
        S = kernel_signed_batch(Ls; cudss_user_perm = perm)
        MadCore.factorize!(S, 1:B)
        @test all(b -> MadCore.is_factorized(S, b), 1:B)
        @test S.workspace.plan.permutation == perm
        @test kernel_signed_inertias(S) == kernel_signed_eigen.(Ls)
        X = CuMatrix(rhs)
        MadCore.solve!(S, X, 1:B)
        x = Array(X)
        @test all(b -> kernel_signed_solved(x[:, b], Ls[b], np, rhs[:, b]), 1:B)
    end

    @testset "what the kernels take and refuse" begin
        rng = MersenneTwister(9)
        Ls = [kernel_signed_matrix(rng, small, np) for b in 1:3]
        A = kernel_signed_device(Ls)
        new(opt) = K.KernelCholeskyState(A; opt)
        # the options of ShiftedPreset, and the defaults of CUDSSSolver
        @test new(kernel_signed_options()) isa K.KernelCholeskyState
        @test new(MadCore.default_options(MadCore.CUDSSSolver)) isa K.KernelCholeskyState
        @test new(kernel_signed_options(cudss_pivot_type = 'N', cudss_pivoting = false)) isa K.KernelCholeskyState
        # a pivoting factorization, an analysis for each matrix
        @test_throws "without pivoting" new(kernel_signed_options(cudss_pivot_type = 'B'))
        @test_throws "one symbolic analysis" new(kernel_signed_options(cudss_analysis_each_factorization = true))
        @test_throws "one symbolic analysis" new(kernel_signed_options(cudss_reanalyze_on_improve = true))
        @test_throws "cudss_pivot_epsilon" new(kernel_signed_options(cudss_pivot_epsilon = -1.0))
        @test_throws "cudss_algorithm" new(kernel_signed_options(cudss_algorithm = MadCore.LU))
        @test occursin("LDL", MadCore.introduce(new(kernel_signed_options())))
        # the pairing is of the signed factorization
        @test_throws "signed" K.kernel_cholesky_plan(np + nd, SparseArrays.getcolptr(small), rowvals(small); max_map_bytes = 2^30, pairing = true)
    end
end
