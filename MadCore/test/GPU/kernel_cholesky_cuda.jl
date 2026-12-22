using Test, LinearAlgebra, SparseArrays, Random
using CUDA
using MadCore, MadNLPCore, cuMadNLP

# The kernel Cholesky (KernelCholeskyState) against the Cholesky factorization of each matrix by
# CHOLMOD on the host: positive definite matrices of one sparsity pattern, some of them not
# positive definite.

const KernelCholesky = Base.get_extension(MadCore, :MadCoreCUDSSExt).KernelCholesky

# The pattern of the lower triangle of a matrix of order `n`, with every diagonal entry: random
# with a subdiagonal, or the five-point stencil of an `m × m` grid, whose factor has many levels
# and a long trailing chain.
function kernel_cholesky_pattern(rng, n, density)
    H = tril(sprand(rng, n, n, density), -1) + sparse(2:n, 1:(n - 1), 1.0, n, n)
    return SparseMatrixCSC{Float64, Cint}(H + sparse(1.0I, n, n))
end
function kernel_cholesky_grid(m)
    idx(i, j) = (j - 1) * m + i
    rows, cols = Int[], Int[]
    for j in 1:m, i in 1:m
        i < m && (push!(rows, idx(i + 1, j)); push!(cols, idx(i, j)))
        j < m && (push!(rows, idx(i, j + 1)); push!(cols, idx(i, j)))
    end
    return SparseMatrixCSC{Float64, Cint}(sparse(rows, cols, 1.0, m * m, m * m) + sparse(1.0I, m * m, m * m))
end

# Random values on the pattern: diagonally dominant, hence positive definite, except that the
# diagonal entries `flips` are negative.
function kernel_cholesky_matrix(rng, P; flips = ())
    L = copy(P)
    n, rows, v = size(L, 1), rowvals(L), nonzeros(L)
    v .= 0.3 .* randn(rng, length(v))
    offdiagonal = zeros(n)
    for j in 1:n, k in nzrange(L, j)
        rows[k] == j && continue
        offdiagonal[rows[k]] += abs(v[k])
        offdiagonal[j] += abs(v[k])
    end
    for j in 1:n, k in nzrange(L, j)
        rows[k] == j && (v[k] = j in flips ? -1.0 : 1.0 + offdiagonal[j])
    end
    return L
end

# The options: those of CUDSSSolver for a positive definite matrix.
function kernel_cholesky_options(; kwargs...)
    opt = MadCore.default_options(MadCore.CUDSSSolver)
    opt.cudss_algorithm = MadCore.CHOLESKY
    for (name, value) in kwargs
        setproperty!(opt, name, value)
    end
    return opt
end

# The matrices of a batch on the device: the pattern of the first, the values of member `b` in
# column `b`.
function kernel_cholesky_device(Ls)
    P = first(Ls)
    pattern = CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(P)
    return MadCore.BatchCSC(pattern, CuMatrix(reduce(hcat, nonzeros.(Ls))))
end
kernel_cholesky_batch(Ls, opt = kernel_cholesky_options()) = KernelCholesky.KernelCholeskyState(kernel_cholesky_device(Ls); opt)
kernel_cholesky_factorized(S) = [MadCore.is_factorized(S, b) for b in 1:MadCore.nbatch(S)]
kernel_cholesky_inertias(S) = [MadCore.inertia(S, b) for b in 1:MadCore.nbatch(S)]

# The reference of one matrix, by CHOLMOD on the host: whether it is positive definite, and its
# solutions (the right-hand sides themselves if it is not).
kernel_cholesky_host(L) = cholesky(Symmetric(SparseMatrixCSC{Float64, Int}(L), :L); check = false)
kernel_cholesky_solution(L, rhs) = kernel_cholesky_host(L) \ rhs
function kernel_cholesky_reference(L, rhs)
    F = kernel_cholesky_host(L)
    return issuccess(F) ? (; failed = false, x = F \ rhs) : (; failed = true, x = copy(rhs))
end
kernel_cholesky_error(x, y) = norm(x - y) / norm(y)

# Run `f` with the switches of the kernels set to `switches` (pairs of a `Ref` and a value).
function with_kernel_switches(f, switches...)
    saved = [ref[] for (ref, _) in switches]
    try
        foreach(((ref, value),) -> ref[] = value, switches)
        return f()
    finally
        foreach(((ref, _), value) -> ref[] = value, switches, saved)
    end
end

# Members `bad` of `B` are not positive definite: each member has the result of its own matrix,
# through calls on all members and on some.
function test_kernel_cholesky(P, B, bad; rng = MersenneTwister(B + length(bad)))
    n = size(P, 1)
    Ls = [kernel_cholesky_matrix(rng, P; flips = b in bad ? rand(rng, 1:n, 1 + b % 3) : ()) for b in 1:B]
    rhs = randn(rng, n, B)
    ref = [kernel_cholesky_reference(Ls[b], rhs[:, b]) for b in 1:B]
    @test [r.failed for r in ref] == [b in bad for b in 1:B]
    good = setdiff(1:B, bad)

    # the values in place, one launch, the result of each member
    S = kernel_cholesky_batch(Ls)
    V = S.values
    @test size(V) == (nnz(P), B) && MadCore.nbatch(S) == B && MadCore.is_inertia(S)
    MadCore.factorize!(S, 1:B)
    @test S.factorization_calls == 1
    @test kernel_cholesky_factorized(S) == [!r.failed for r in ref]
    @test kernel_cholesky_inertias(S) == [r.failed ? (n - 2, 1, 1) : (n, 0, 0) for r in ref]
    @test !any(b -> MadCore.improve!(S, b), 1:B)
    X = CuMatrix(rhs)
    @test MadCore.solve!(S, X, 1:B) === X
    x = Array(X)
    @test all(b -> x[:, b] == rhs[:, b], bad)
    @test all(b -> kernel_cholesky_error(x[:, b], ref[b].x) <= 1.0e-10, good)

    # some members: the columns of the others are not touched, and their factors are kept
    some = B == 1 ? [1] : unique([1, B, (B + 1) ÷ 2])
    sort!(some)
    X = CuMatrix(rhs)
    MadCore.solve!(S, X, some)
    x2 = Array(X)
    @test all(b -> x2[:, b] == rhs[:, b], union(setdiff(1:B, some), bad))
    @test all(b -> kernel_cholesky_error(x2[:, b], ref[b].x) <= 1.0e-10, setdiff(some, bad))
    # new values for some members, which the others do not read: the members that failed succeed
    Ls2 = copy(Ls)
    again = sort(unique(vcat(bad, some)))
    for b in again
        Ls2[b] = kernel_cholesky_matrix(rng, P)
        copyto!(view(V, :, b), nonzeros(Ls2[b]))
    end
    MadCore.factorize!(S, again)
    @test all(b -> MadCore.is_factorized(S, b), again)
    @test kernel_cholesky_factorized(S)[setdiff(1:B, again)] == [!ref[b].failed for b in setdiff(1:B, again)]
    X = CuMatrix(rhs)
    MadCore.solve!(S, X, 1:B)
    x3 = Array(X)
    for b in 1:B
        if b in again
            @test kernel_cholesky_error(x3[:, b], kernel_cholesky_solution(Ls2[b], rhs[:, b])) <= 1.0e-10
        elseif ref[b].failed
            @test x3[:, b] == rhs[:, b]
        else
            # the factors of the last factorization of the member
            @test kernel_cholesky_error(x3[:, b], ref[b].x) <= 1.0e-10
        end
    end
    # a member that fails among them leaves the others of the call factorized
    if B > 1
        b = first(again)
        copyto!(view(V, :, b), nonzeros(kernel_cholesky_matrix(rng, P; flips = (1 + b % n,))))
        MadCore.factorize!(S, again)
        @test [MadCore.is_factorized(S, c) for c in again] == [c != b for c in again]
        @test MadCore.inertia(S, b) == (n - 2, 1, 1)
        X = CuMatrix(rhs)
        MadCore.solve!(S, X, again)
        x4 = Array(X)
        @test x4[:, b] == rhs[:, b]
        @test all(c -> c == b || kernel_cholesky_error(x4[:, c], kernel_cholesky_solution(Ls2[c], rhs[:, c])) <= 1.0e-10, again)
    end
    return
end

@testset "The kernel Cholesky" begin
    rng = MersenneTwister(1)
    random42 = kernel_cholesky_pattern(rng, 42, 0.1)
    grid12 = kernel_cholesky_grid(12)
    grid40 = kernel_cholesky_grid(40)
    K = KernelCholesky

    @testset "the symbolic analysis and the layout" begin
        for P in (random42, grid12, grid40)
            n = size(P, 1)
            p = K.kernel_cholesky_plan(n, P.colptr, rowvals(P); max_map_bytes = 2^30)
            @test sort(p.permutation) == 1:n
            @test p.levelptr[1] == 1 && p.levelptr[end] == n + 1 && sort(p.levelcol) == 1:n
            @test p.dotptr[end] == length(p.left) + 1 == length(p.right) + 1
            @test K.kernel_cholesky_plan(n, P.colptr, rowvals(P); max_map_bytes = 2^30) === p
            h = K.cached_layout(p)
            @test h.entryptr[end] == p.nnz_factor + 1 && length(h.pairs) == length(p.left)
        end
        # the grid ends in a chain of levels of one column: the dense trailing block
        p = K.kernel_cholesky_plan(144, grid12.colptr, rowvals(grid12); max_map_bytes = 2^30)
        @test K.cached_layout(p).tail !== nothing
    end

    @testset "each member as CHOLMOD alone: $name, $B members, $(length(bad)) bad" for (name, P, sizes) in
            (("random pattern of order 42", random42, (1, 7, 33, 130)), ("grid of order 144", grid12, (1, 8, 33, 130, 300)), ("grid of order 1600", grid40, (3, 70, 260))),
            B in sizes, bad in unique((Int[], [min(3, B)], unique([1, B, (B + 1) ÷ 2]), collect(1:B)))
        test_kernel_cholesky(P, B, bad)
    end

    # The paths of the kernels: a batch takes one by its size and by the size of its factor; the
    # switches force the others.
    paths = (
        "interleaved factorization, without the factor in shared memory" => (K.SHARED_FACTOR => false,),
        "several blocks for each matrix (cooperative launch)" => (K.SHARED_FACTOR => false, K.SPLIT_FACTOR_MIN_NNZ => 1),
        "without the dense trailing block" => (K.SHARED_FACTOR => false, K.INTERLEAVED_TAIL => false),
        "without the walk of the trailing chain" => (K.SHARED_FACTOR => false, K.INTERLEAVED_TAIL => false, K.INTERLEAVED_CHAIN_SOLVE => false),
        "solves without shared memory" => (K.INTERLEAVED_SHARED_SOLVE => false, K.INTERLEAVED_TAIL => false),
        "without the interleaved copy of the values" => (K.SHARED_FACTOR => false, K.INTERLEAVED_INPUT => false),
    )
    @testset "$name" for (name, switches) in paths
        launches = K.SPLIT_FACTOR_LAUNCHES[]
        with_kernel_switches(switches...) do
            for (P, sizes) in ((grid12, (1, 3, 8, 33, 130, 300)), (grid40, (2, 70, 260))), B in sizes
                test_kernel_cholesky(P, B, unique([1, B]))
            end
        end
        occursin("cooperative", name) && @test K.SPLIT_FACTOR_LAUNCHES[] > launches
    end

    @testset "repeated factorizations with new values" begin
        rng = MersenneTwister(5)
        B, n = 40, size(grid12, 1)
        Ls = [kernel_cholesky_matrix(rng, grid12) for b in 1:B]
        S = kernel_cholesky_batch(Ls)
        for round in 1:4
            Ls = [kernel_cholesky_matrix(rng, grid12; flips = (round == 3 && b == 7) ? (5,) : ()) for b in 1:B]
            copyto!(S.values, reduce(hcat, nonzeros.(Ls)))
            rhs = randn(rng, n, B)
            MadCore.factorize!(S, 1:B)
            @test all(kernel_cholesky_factorized(S)) == (round != 3)
            X = CuMatrix(rhs)
            MadCore.solve!(S, X, 1:B)
            x = Array(X)
            for b in 1:B
                if round == 3 && b == 7
                    @test x[:, b] == rhs[:, b] && !MadCore.is_factorized(S, b)
                else
                    @test kernel_cholesky_error(x[:, b], kernel_cholesky_solution(Ls[b], rhs[:, b])) <= 1.0e-10
                end
            end
        end
        @test S.factorization_calls == 4 && S.solve_calls == 4
    end

    @testset "right-hand sides that the kernels cannot read in place" begin
        rng = MersenneTwister(7)
        B, n = 12, size(random42, 1)
        Ls = [kernel_cholesky_matrix(rng, random42) for b in 1:B]
        rhs = randn(rng, n, B)
        S = kernel_cholesky_batch(Ls)
        MadCore.factorize!(S, 1:B)
        X = CuMatrix(rhs)
        MadCore.solve!(S, X, 1:B)
        @test S.rhs === nothing  # solved in place
        x = Array(X)
        @test all(b -> kernel_cholesky_error(x[:, b], kernel_cholesky_solution(Ls[b], rhs[:, b])) <= 1.0e-10, 1:B)
        # some rows of a larger array
        W = CuMatrix(vcat(rhs, rhs))
        MadCore.solve!(S, view(W, 1:n, :), [2, 5])
        y = Array(W)
        @test y[(n + 1):(2n), :] == rhs && y[1:n, [1, 3, 4]] == rhs[:, [1, 3, 4]]
        @test all(b -> kernel_cholesky_error(y[1:n, b], kernel_cholesky_solution(Ls[b], rhs[:, b])) <= 1.0e-10, (2, 5))
        @test S.rhs !== nothing
        @test_throws DimensionMismatch MadCore.solve!(S, CUDA.zeros(Float64, n + 1, B), [1])
        @test_throws DimensionMismatch MadCore.solve!(S, CUDA.zeros(Float64, n, B + 1), [1])
    end

    @testset "the pivot order of the options" begin
        rng = MersenneTwister(8)
        B, n = 20, size(grid12, 1)
        Ls = [kernel_cholesky_matrix(rng, grid12) for b in 1:B]
        rhs = randn(rng, n, B)
        for perm in (collect(n:-1:1), randperm(rng, n))
            S = kernel_cholesky_batch(Ls, kernel_cholesky_options(cudss_user_perm = perm))
            MadCore.factorize!(S, 1:B)
            @test all(kernel_cholesky_factorized(S))
            @test S.workspace.plan.permutation == perm
            X = CuMatrix(rhs)
            MadCore.solve!(S, X, 1:B)
            x = Array(X)
            @test all(b -> kernel_cholesky_error(x[:, b], kernel_cholesky_solution(Ls[b], rhs[:, b])) <= 1.0e-10, 1:B)
        end
    end

    @testset "what the kernels refuse" begin
        rng = MersenneTwister(9)
        Ls = [kernel_cholesky_matrix(rng, random42) for b in 1:3]
        # a factorization that is neither Cholesky nor LDLᵀ (the LDLᵀ members: kernel_signed_cuda.jl)
        @test_throws "cudss_algorithm" kernel_cholesky_batch(Ls, kernel_cholesky_options(cudss_algorithm = MadCore.LU))
        @test_throws "kernel_map_limit" kernel_cholesky_batch(Ls, kernel_cholesky_options(kernel_map_limit = -1))
        # the limit of the maps follows the device by default: an eighth of its memory
        @test kernel_cholesky_options().kernel_map_limit == 0
        @test K.map_limit(kernel_cholesky_options()) == CUDA.total_memory() ÷ 8
        @test K.map_limit(kernel_cholesky_options(kernel_map_limit = 2^20)) == 2^20
        # the maps of the symbolic analysis over their limit: the kernels cannot take the batch
        K.clear_plan_cache!()
        @test_throws K.KernelsDoNotFit kernel_cholesky_batch(Ls, kernel_cholesky_options(kernel_map_limit = 1024))
        @test_throws "kernel_map_limit" kernel_cholesky_batch(Ls, kernel_cholesky_options(kernel_map_limit = 1024))
        # the values in the columns of a matrix of the device, a row per nonzero
        A = kernel_cholesky_device(Ls)
        @test_throws "a row per nonzero" K.KernelCholeskyState(MadCore.BatchCSC(A.pattern, vcat(A.nzval, A.nzval)); opt = kernel_cholesky_options())
        @test occursin("kernel Cholesky", MadCore.introduce(kernel_cholesky_batch(Ls)))
    end
end
