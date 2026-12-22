using Test, LinearAlgebra, SparseArrays, Random
using CUDA
using MadCore, MadNLPCore, cuMadNLP

# The split walks of the kernel Cholesky (several blocks for each matrix, for the
# factorizations, Cholesky and signed, and for the solves) against the one-block kernels and
# the host: the same result of each member (factorized or not, the negative pivots and the
# pivots replaced by the bound), factors equal up to the order of the sums split over a team,
# solutions; calls for all members and for some, members that fail alone, factorizations
# repeated with new values. Small matrices take the split walks by the switches of the kernels.

const KernelSplit = Base.get_extension(MadCore, :MadCoreCUDSSExt).KernelCholesky

function kernel_split_grid(m)
    idx(i, j) = (j - 1) * m + i
    rows, cols = Int[], Int[]
    for j in 1:m, i in 1:m
        i < m && (push!(rows, idx(i + 1, j)); push!(cols, idx(i, j)))
        j < m && (push!(rows, idx(i, j + 1)); push!(cols, idx(i, j)))
    end
    return SparseMatrixCSC{Float64, Cint}(sparse(rows, cols, 1.0, m * m, m * m) + sparse(1.0I, m * m, m * m))
end
# a KKT pattern: a primal block on a grid, a dual block whose rows each couple a node of the
# grid and its neighbors (local couplings, as the constraints of a network: little fill)
function kernel_split_kkt(rng, m, nd)
    H = kernel_split_grid(m)
    np = size(H, 1)
    rows, cols = Int[], Int[]
    for i in 1:nd
        c = rand(rng, 1:np)
        for j in (c, c + 1, c + m)
            j <= np && (push!(rows, i); push!(cols, j))
        end
    end
    J = sparse(rows, cols, 1.0, nd, np)
    return SparseMatrixCSC{Float64, Cint}([H spzeros(np, nd); J sparse(1.0I, nd, nd)]), np
end
# Values: a diagonally dominant primal block (all of the matrix for Cholesky members), a
# negative dual diagonal; the primal diagonal entries `flips` are negative.
function kernel_split_values(rng, P, np; flips = ())
    L = copy(P)
    n, rows, v = size(L, 1), rowvals(L), nonzeros(L)
    v .= 0.3 .* randn(rng, length(v))
    off = zeros(n)
    for j in 1:n, k in nzrange(L, j)
        rows[k] == j && continue
        off[rows[k]] += abs(v[k])
        off[j] += abs(v[k])
    end
    for j in 1:n, k in nzrange(L, j)
        rows[k] == j || continue
        v[k] = j in flips ? -1.0 : j > np ? -1.0 - rand(rng) : 1.0 + off[j]
    end
    return L
end
kernel_split_dense(L) = Symmetric(Matrix(L), :L)
kernel_split_negative(L) = count(<(0), eigvals(kernel_split_dense(L)))
kernel_split_error(x, y) = norm(x - y) / norm(y)

function kernel_split_with(f, switches...)
    saved = [ref[] for (ref, _) in switches]
    try
        foreach(((ref, value),) -> ref[] = value, switches)
        return f()
    finally
        foreach(((ref, _), value) -> ref[] = value, switches, saved)
    end
end

function kernel_split_batch(Ls, signed, partition)
    P = first(Ls)
    A = MadCore.BatchCSC(CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(P), CuMatrix(reduce(hcat, nonzeros.(Ls))))
    opt = MadCore.default_options(MadCore.CUDSSSolver)
    opt.cudss_algorithm = signed ? MadCore.LDL : MadCore.CHOLESKY
    signed && (opt.cudss_pivot_epsilon = 1.0e-10)
    partition === nothing || MadCore.set_block_structure!(opt, partition...)
    return KernelSplit.KernelCholeskyState(A; opt)
end
kernel_split_factorized(S) = [MadCore.is_factorized(S, b) for b in 1:MadCore.nbatch(S)]
kernel_split_inertias(S) = [MadCore.inertia(S, b) for b in 1:MadCore.nbatch(S)]

# What the members have after: a factorization of all of them and a solve; a factorization of
# some of them with new values and a solve of these; a solve of all.
function kernel_split_run(Ls, Ls2, some, rhs, signed, partition)
    B = length(Ls)
    S = kernel_split_batch(Ls, signed, partition)
    V = S.values
    w = S.workspace
    MadCore.factorize!(S, 1:B)
    r1 = (; ok = all(kernel_split_factorized(S)), factorized = kernel_split_factorized(S), inertia = kernel_split_inertias(S), replaced = Array(w.replaced), factors = Array(w.factors))
    X = CuMatrix(rhs)
    MadCore.solve!(S, X, 1:B)
    x1 = Array(X)
    for b in some
        copyto!(view(V, :, b), nonzeros(Ls2[b]))
    end
    MadCore.factorize!(S, some)
    r2 = (; factorized = kernel_split_factorized(S), inertia = kernel_split_inertias(S), factors = Array(w.factors))
    X = CuMatrix(rhs)
    MadCore.solve!(S, X, some)
    x2 = Array(X)
    X = CuMatrix(rhs)
    MadCore.solve!(S, X, 1:B)
    x3 = Array(X)
    return (; r1, r2, x1, x2, x3, plan = w.plan)
end

# Members `odd` have another inertia (signed) or are not positive definite (Cholesky); members
# `bad` have a value that is not finite.
function test_kernel_split(P, np, B, odd, bad; signed, paired = signed, switches = ())
    rng = MersenneTwister(B + 3 * length(odd) + 5 * length(bad) + size(P, 1))
    n = size(P, 1)
    Ls = [kernel_split_values(rng, P, signed ? np : n; flips = b in odd ? rand(rng, 1:np, 1 + b % 3) : ()) for b in 1:B]
    for b in bad
        nonzeros(Ls[b])[SparseArrays.getcolptr(P)[1 + b % n]] = NaN
    end
    some = sort(unique([1, B, (B + 1) ÷ 2]))
    Ls2 = copy(Ls)
    for b in some
        Ls2[b] = kernel_split_values(rng, P, signed ? np : n; flips = b == first(some) && B > 1 ? (1 + b % np,) : ())
    end
    rhs = randn(rng, n, B)
    partition = signed && paired ? (np, n - np) : nothing
    ref = kernel_split_with(() -> kernel_split_run(Ls, Ls2, some, rhs, signed, partition), KernelSplit.SPLIT_WALK => false, KernelSplit.SPLIT_FACTOR => false)
    launches = KernelSplit.SPLIT_WALK_LAUNCHES[]
    got = kernel_split_with(() -> kernel_split_run(Ls, Ls2, some, rhs, signed, partition), switches...)
    failed = [b in bad || (!signed && b in odd) for b in 1:B]
    # every call was split: two factorizations, and the solves of the calls with a member that is factorized
    @test KernelSplit.SPLIT_WALK_LAUNCHES[] - launches == 2 + any(.!failed) + any(b -> got.r2.factorized[b], some) + any(got.r2.factorized)
    @test got.r1.factorized == ref.r1.factorized == .!failed
    @test got.r1.ok == ref.r1.ok == !any(failed)
    @test got.r1.inertia == ref.r1.inertia
    @test got.r2.factorized == ref.r2.factorized
    @test got.r2.inertia == ref.r2.inertia
    if signed
        @test got.r1.replaced == ref.r1.replaced
        @test all(b -> failed[b] || got.r1.inertia[b][3] == kernel_split_negative(Ls[b]), 1:B)
    end
    # the factors of the members that are factorized, up to the order of the sums
    close(g, r, ok) = all(b -> !ok[b] || maximum(abs, g[b, :] .- r[b, :]) <= 1.0e-12 * maximum(abs, r[b, :]), 1:B)
    @test close(got.r1.factors, ref.r1.factors, .!failed)
    @test close(got.r2.factors, ref.r2.factors, got.r2.factorized)
    # the members that are not in the call keep their factors, bit for bit
    rest = setdiff(1:B, some)
    @test got.r2.factors[rest, :] == got.r1.factors[rest, :]
    # the solutions
    tol = signed ? 1.0e-8 : 1.0e-10
    solved(x, L, r) = kernel_split_error(x, kernel_split_dense(L) \ r) <= tol
    @test all(b -> failed[b] ? got.x1[:, b] == rhs[:, b] : solved(got.x1[:, b], Ls[b], rhs[:, b]) && kernel_split_error(got.x1[:, b], ref.x1[:, b]) <= 1.0e-10, 1:B)
    @test all(b -> got.x2[:, b] == rhs[:, b], rest)
    @test all(b -> !got.r2.factorized[b] ? got.x2[:, b] == rhs[:, b] : solved(got.x2[:, b], Ls2[b], rhs[:, b]), some)
    @test all(b -> !got.r2.factorized[b] ? got.x3[:, b] == rhs[:, b] : solved(got.x3[:, b], b in some ? Ls2[b] : Ls[b], rhs[:, b]), 1:B)
    return got.plan
end

@testset "The kernel Cholesky: several blocks for each matrix" begin
    rng = MersenneTwister(11)
    K = KernelSplit
    grid = kernel_split_grid(40)
    kkt, np = kernel_split_kkt(rng, 30, 400)
    # small matrices take the split walks: no bound on the size of the factor, whatever the
    # blocks of the one-block kernels
    forced = (K.SPLIT_WALK_MIN_NNZ => 1, K.SPLIT_WALK_SOLVE_MIN_NNZ => 1, K.SPLIT_WALK_IDLE => 0.0, K.SHARED_FACTOR => false)
    schedules = (
        "the default schedule" => (),
        "every level wide" => (K.SPLIT_WALK_WIDE_ROUNDS => 0.0, K.SPLIT_WALK_WIDE_WORK => 0.0),
        "no level wide" => (K.SPLIT_WALK_WIDE_ROUNDS => 1.0e9, K.SPLIT_WALK_WIDE_WORK => 1.0e9),
        "some levels wide" => (K.SPLIT_WALK_WIDE_ROUNDS => 0.02, K.SPLIT_WALK_WIDE_WORK => 0.5),
    )
    @testset "$kind, $sname, $B members" for (kind, P, p, signed) in (("Cholesky", grid, size(grid, 1), false), ("signed", kkt, np, true)),
            (sname, schedule) in schedules, B in (1, 3, 20)
        plan = test_kernel_split(P, p, B, unique([min(2, B), B]), Int[]; signed, switches = (forced..., schedule...))
        @test plan.signed == signed
    end
    @testset "$kind, a member whose values are not finite" for (kind, P, p, signed) in (("Cholesky", grid, size(grid, 1), false), ("signed", kkt, np, true))
        test_kernel_split(P, p, 6, [2], [4]; signed, switches = (forced..., schedules[4][2]...))
    end
    @testset "$kind, groups of $G members, $T threads, at most $kmax blocks" for (kind, P, p, signed) in (("Cholesky", grid, size(grid, 1), false), ("signed", kkt, np, true)),
            (G, T, kmax) in ((2, 512, 16), (4, 256, 4), (1, 1024, 2))
        test_kernel_split(P, p, 7, [3], Int[]; signed, switches = (forced..., schedules[4][2]..., K.SPLIT_WALK_GROUP => G, K.SPLIT_WALK_GROUP_BLOCKS => 10^6, K.SPLIT_WALK_THREADS => T, K.SPLIT_WALK_MAX_BLOCKS => kmax))
    end
    @testset "$kind, the barriers of the groups instead of those of the grid" for (kind, P, p, signed) in (("Cholesky", grid, size(grid, 1), false), ("signed", kkt, np, true))
        test_kernel_split(P, p, 7, [3], [5]; signed, switches = (forced..., schedules[4][2]..., K.SPLIT_WALK_GROUP_SYNC => true))
        test_kernel_split(P, p, 9, [1], Int[]; signed, switches = (forced..., K.SPLIT_WALK_GROUP_SYNC => true, K.SPLIT_WALK_GROUP => 2, K.SPLIT_WALK_GROUP_BLOCKS => 10^6, K.SPLIT_WALK_SLEEP => 32))
        # and the barriers of the grid for the solves
        test_kernel_split(P, p, 5, [2], Int[]; signed, switches = (forced..., K.SPLIT_WALK_GROUP_SYNC_SOLVE => false))
    end
    @testset "solves without the trailing chain; signed members in the order of the pattern" begin
        test_kernel_split(grid, size(grid, 1), 5, [1], Int[]; signed = false, switches = (forced..., K.INTERLEAVED_CHAIN_SOLVE => false))
        test_kernel_split(kkt, np, 5, [1], Int[]; signed = true, switches = (forced..., K.INTERLEAVED_SIGNED_TAIL => false))
        test_kernel_split(kkt, np, 5, [1], Int[]; signed = true, paired = false, switches = forced)
    end

    @testset "repeated factorizations with new values, $kind" for (kind, P, p, signed) in (("Cholesky", grid, size(grid, 1), false), ("signed", kkt, np, true))
        B, n = 9, size(P, 1)
        rng = MersenneTwister(12)
        Ls = [kernel_split_values(rng, P, signed ? p : n) for b in 1:B]
        S = kernel_split_batch(Ls, signed, signed ? (p, n - p) : nothing)
        kernel_split_with(forced...) do
            for round in 1:4
                Ls = [kernel_split_values(rng, P, signed ? p : n; flips = (b + round) % 4 == 0 ? (1 + b % p,) : ()) for b in 1:B]
                copyto!(S.values, reduce(hcat, nonzeros.(Ls)))
                rhs = randn(rng, n, B)
                launches = K.SPLIT_WALK_LAUNCHES[]
                MadCore.factorize!(S, 1:B)
                failed = [!signed && (b + round) % 4 == 0 for b in 1:B]
                @test kernel_split_factorized(S) == .!failed
                signed && @test all(b -> MadCore.inertia(S, b)[3] == kernel_split_negative(Ls[b]), 1:B)
                X = CuMatrix(rhs)
                MadCore.solve!(S, X, 1:B)
                x = Array(X)
                @test K.SPLIT_WALK_LAUNCHES[] - launches == 2
                @test all(b -> failed[b] ? x[:, b] == rhs[:, b] : kernel_split_error(x[:, b], kernel_split_dense(Ls[b]) \ rhs[:, b]) <= (signed ? 1.0e-8 : 1.0e-10), 1:B)
            end
        end
    end

    @testset "the calls that are not split" begin
        rng = MersenneTwister(13)
        B = 3
        Ls = [kernel_split_values(rng, grid, size(grid, 1)) for b in 1:B]
        S = kernel_split_batch(Ls, false, nothing)
        launches = K.SPLIT_WALK_LAUNCHES[]
        # the blocks of the one-block kernels leave no multiprocessor idle enough
        kernel_split_with(K.SPLIT_WALK_MIN_NNZ => 1, K.SPLIT_WALK_SOLVE_MIN_NNZ => 1, K.SPLIT_WALK_IDLE => 1.5, K.SHARED_FACTOR => false) do
            MadCore.factorize!(S, 1:B)
            @test all(kernel_split_factorized(S))
            MadCore.solve!(S, CUDA.rand(Float64, size(grid, 1), B), 1:B)
        end
        # factors below the bounds
        kernel_split_with(K.SPLIT_WALK_MIN_NNZ => 10^9, K.SPLIT_WALK_SOLVE_MIN_NNZ => 10^9) do
            MadCore.factorize!(S, [1, 2])
            @test all(kernel_split_factorized(S))
            MadCore.solve!(S, CUDA.rand(Float64, size(grid, 1), B), [1, 2])
        end
        @test K.SPLIT_WALK_LAUNCHES[] == launches
    end

    @testset "one-block solves with the vectors in the shared memory a block may opt in to, $kind" for (kind, signed) in (("Cholesky", false), ("signed", true))
        # order > 6144: the vectors of one member take more than 48 KiB
        rng = MersenneTwister(15)
        P, p = signed ? kernel_split_kkt(rng, 80, 2000) : (kernel_split_grid(80), 6400)
        B, n = 20, size(P, 1)
        Ls = [kernel_split_values(rng, P, signed ? p : n) for b in 1:B]
        S = kernel_split_batch(Ls, signed, signed ? (p, n - p) : nothing)
        rhs = randn(rng, n, B)
        xs = map((true, false)) do optin
            kernel_split_with(K.INTERLEAVED_SHARED_OPTIN => optin, K.SPLIT_WALK => false) do
                MadCore.factorize!(S, 1:B)
                @test all(kernel_split_factorized(S))
                X = CuMatrix(rhs)
                MadCore.solve!(S, X, 1:B)
                Array(X)
            end
        end
        w = S.workspace
        @test 8 * n > K.INTERLEAVED_SHARED_BYTES && (8 * n <= K._shared_solve_limit(w, B, 1)) == (w.shared_optin - 1024 >= 8 * n && B <= w.multiprocessors)
        # the same arithmetic, the vectors elsewhere
        @test xs[1] == xs[2]
        @test all(b -> norm(Symmetric(SparseMatrixCSC{Float64, Int}(Ls[b]), :L) * xs[1][:, b] - rhs[:, b]) <= 1.0e-8 * norm(rhs[:, b]), 1:B)
    end

    @testset "solves with teams of several warps for the rows of a dense trailing block" begin
        # rows and columns of hundreds of entries, walked level by level (neither the chain nor
        # the dense tail), one member per block: against teams of one warp at most
        rng = MersenneTwister(16)
        m, c = 300, 400
        H = tril(sprand(rng, m, m, 0.02), -1) + sparse(2:m, 1:(m - 1), 1.0, m, m)
        P = SparseMatrixCSC{Float64, Cint}([H spzeros(m, c); sprand(rng, c, m, 0.02) tril(sparse(ones(c, c)), -1)] + sparse(1.0I, m + c, m + c))
        n = size(P, 1)
        plain = (K.INTERLEAVED_TAIL => false, K.INTERLEAVED_CHAIN_SOLVE => false)
        test_kernel_split(P, n, 3, [2], Int[]; signed = false, switches = (forced..., plain...))
        B = 20
        Ls = [kernel_split_values(rng, P, n) for b in 1:B]
        rhs = randn(rng, n, B)
        S = kernel_split_batch(Ls, false, nothing)
        MadCore.factorize!(S, 1:B)
        @test all(kernel_split_factorized(S))
        w = S.workspace
        xs = map((true, false)) do block
            kernel_split_with(K.INTERLEAVED_BLOCK_TEAMS => block, plain...) do
                X = CuMatrix(rhs)
                MadCore.solve!(S, X, 1:B)
                Array(X)
            end
        end
        @test maximum(K._max_team(w, 1, 256, kind) for kind in (2, 3)) > 32
        @test all(b -> norm(xs[1][:, b] - xs[2][:, b]) <= 1.0e-12 * norm(xs[2][:, b]), 1:B)
        @test all(b -> norm(Symmetric(SparseMatrixCSC{Float64, Int}(Ls[b]), :L) * xs[1][:, b] - rhs[:, b]) <= 1.0e-10 * norm(rhs[:, b]), 1:B)
    end

    @testset "one-block signed solves: the trailing chain and the dense tail against the plain walk" begin
        rng = MersenneTwister(14)
        B, n = 4, size(kkt, 1)
        Ls = [kernel_split_values(rng, kkt, np) for b in 1:B]
        rhs = randn(rng, n, B)
        S = kernel_split_batch(Ls, true, (np, n - np))
        MadCore.factorize!(S, 1:B)
        @test all(kernel_split_factorized(S))
        @test S.workspace.tail !== nothing
        xs = map(((), (K.INTERLEAVED_TAIL => false,), (K.INTERLEAVED_TAIL => false, K.INTERLEAVED_CHAIN_SHARED => false), (K.INTERLEAVED_SIGNED_TAIL => false,))) do switches
            X = CuMatrix(rhs)
            kernel_split_with(() -> MadCore.solve!(S, X, 1:B), switches...)
            x = Array(X)
            @test all(b -> kernel_split_error(x[:, b], kernel_split_dense(Ls[b]) \ rhs[:, b]) <= 1.0e-8, 1:B)
            x
        end
        # the walk of the chain with its values in shared memory: the same operations, the same results
        @test xs[2] == xs[3]
    end
end
