# The host part of the kernel Cholesky of the CUDA extension (its symbolic analysis and the
# layout of its factors, which need no GPU): the files are included as they are, and the
# factorization and the solves that the kernels run on the device are followed on the host,
# entry by entry and row by row, on the maps of the layout.

module KernelCholeskyHost
    import LinearAlgebra: Symmetric, cholesky
    import SparseArrays: sparse, nnz, nonzeros, nzrange
    import MadCore
    const DIRECTORY = joinpath(pkgdir(MadCore), "ext", "MadCoreCUDSSExt", "kernel_cholesky")
    include(joinpath(DIRECTORY, "plan.jl"))
    include(joinpath(DIRECTORY, "layout.jl"))
end

# The factor of the matrix with the values `values`, at the positions of the layout `h`: each
# entry starts from its nonzero of the matrix and subtracts its products, level after level.
function kernel_cholesky_host_factor(p, h, values)
    F = zeros(p.nnz_factor)
    for level in 1:h.depth
        positions = h.entryptr[level]:(h.entryptr[level + 1] - 1)
        for q in positions
            v = h.source[q] == 0 ? 0.0 : values[h.source[q]]
            for k in h.dotptr[q]:(h.dotptr[q + 1] - 1)
                v -= F[h.pairs[k] % UInt32] * F[h.pairs[k] >> 32]
            end
            if h.diagonal[q] == q
                v > 0 || return nothing
                v = sqrt(v)
            end
            F[q] = v
        end
        for q in positions
            h.diagonal[q] == q || (F[q] /= F[h.diagonal[q]])
        end
    end
    return F
end

# The forward substitution with the factor `F`: the walk over the rows in the order of the
# levels, by the rows of the factor.
function kernel_cholesky_host_forward(p, h, F, b)
    W = zeros(p.n)
    for c in 1:p.n
        v = b[h.walk[4, c]]
        for k in h.walk[2, c]:(h.walk[3, c] - 1)
            v -= F[h.rowpairs[k] % UInt32] * W[h.rowpairs[k] >> 32]
        end
        W[h.walk[1, c]] = v / F[h.walk[5, c]]
    end
    return W
end
# The solution of the system: the backward substitution after it, by the columns of the factor.
function kernel_cholesky_host_solve(p, h, F, b)
    W = kernel_cholesky_host_forward(p, h, F, b)
    for c in p.n:-1:1
        j, q = h.walk[1, c], h.walk[5, c]
        v = W[j]
        for position in (q + 1):(q + h.walk[6, c] - 1)
            v -= F[position] * W[h.rows[position]]
        end
        W[j] = v / F[q]
    end
    x = zeros(p.n)
    x[p.permutation] = W
    return x
end

# The row and the column of the entry `d` of the lower triangle of order `K` packed by columns.
function kernel_cholesky_host_unpack(d, K)
    c = 1
    while d > c * K - (c * (c - 1)) ÷ 2
        c += 1
    end
    return d - ((c - 1) * K - ((c - 1) * (c - 2)) ÷ 2) + c - 1, c
end

# The signed factorization of the matrix with the values `values`, at the positions of the
# layout `h` of a signed plan: as the factor, with the sign of the diagonal entry of its column
# on each product, a pivot below `eps` in magnitude replaced by `eps` with its sign (the
# positive bound for zero), and the diagonal stored as the signed square root of the pivot.
# Returns the factor and the numbers of negative and of replaced pivots.
function kernel_cholesky_host_signed_factor(p, h, values, eps)
    F = zeros(p.nnz_factor)
    negative = replaced = 0
    for level in 1:h.depth
        positions = h.entryptr[level]:(h.entryptr[level + 1] - 1)
        for q in positions
            v = h.source[q] == 0 ? 0.0 : values[h.source[q]]
            for k in h.dotptr[q]:(h.dotptr[q + 1] - 1)
                y = F[h.pairs[k] >> 32]
                v -= F[h.pairs[k] % UInt32] * (signbit(F[h.pdiag[k]]) ? -y : y)
            end
            if h.diagonal[q] == q
                if abs(v) < eps
                    v = v < 0 ? -eps : eps
                    replaced += 1
                end
                negative += v < 0
                v = copysign(sqrt(abs(v)), v)
            end
            F[q] = v
        end
        for q in positions
            h.diagonal[q] == q || (F[q] /= F[h.diagonal[q]])
        end
    end
    return F, negative, replaced
end
# The solution of the system with the signed factor `F`: the walks of the solves, which divide
# by the magnitude of the diagonal and take its sign between the two sweeps.
function kernel_cholesky_host_signed_solve(p, h, F, b)
    W = zeros(p.n)
    for c in 1:p.n
        v = b[h.walk[4, c]]
        for k in h.walk[2, c]:(h.walk[3, c] - 1)
            v -= F[h.rowpairs[k] % UInt32] * W[h.rowpairs[k] >> 32]
        end
        W[h.walk[1, c]] = v / abs(F[h.walk[5, c]])
    end
    for c in p.n:-1:1
        j, q = h.walk[1, c], h.walk[5, c]
        v = W[j] * sign(F[q])
        for position in (q + 1):(q + h.walk[6, c] - 1)
            v -= F[position] * W[h.rows[position]]
        end
        W[j] = v / abs(F[q])
    end
    x = zeros(p.n)
    x[p.permutation] = W
    return x
end

function kernel_cholesky_host_pattern(n, density)
    H = tril(sprand(n, n, density), -1) + sparse(2:n, 1:(n - 1), 1.0, n, n)
    return SparseMatrixCSC{Float64, Cint}(H + sparse(1.0I, n, n))
end
function kernel_cholesky_host_grid(m)
    idx(i, j) = (j - 1) * m + i
    rows, cols = Int[], Int[]
    for j in 1:m, i in 1:m
        i < m && (push!(rows, idx(i + 1, j)); push!(cols, idx(i, j)))
        j < m && (push!(rows, idx(i, j + 1)); push!(cols, idx(i, j)))
    end
    return SparseMatrixCSC{Float64, Cint}(sparse(rows, cols, 1.0, m * m, m * m) + sparse(1.0I, m * m, m * m))
end
# random values on the pattern, diagonally dominant
function kernel_cholesky_host_matrix(P)
    L = copy(P)
    n, rows, v = size(L, 1), rowvals(L), nonzeros(L)
    v .= 0.3 .* randn(length(v))
    offdiagonal = zeros(n)
    for j in 1:n, k in nzrange(L, j)
        rows[k] == j && continue
        offdiagonal[rows[k]] += abs(v[k])
        offdiagonal[j] += abs(v[k])
    end
    for j in 1:n, k in nzrange(L, j)
        rows[k] == j && (v[k] = 1.0 + offdiagonal[j])
    end
    return L
end

@testset "Kernel Cholesky: symbolic analysis and layout (host part of the CUDA extension)" begin
    K = KernelCholeskyHost
    patterns = (
        ("order 1", kernel_cholesky_host_pattern(1, 0.0)), ("order 7", kernel_cholesky_host_pattern(7, 0.3)),
        ("order 60", kernel_cholesky_host_pattern(60, 0.05)), ("order 300", kernel_cholesky_host_pattern(300, 0.01)),
        ("grid of order 144", kernel_cholesky_host_grid(12)), ("grid of order 900", kernel_cholesky_host_grid(30)),
    )
    @testset "$name, $(ordering isa Symbol ? "ordering of CHOLMOD" : "a given pivot order")" for (name, P) in patterns,
            ordering in (:cholmod, collect(size(P, 1):-1:1), sortperm(rand(size(P, 1))))
        n = size(P, 1)
        K.clear_plan_cache!()
        p = K.kernel_cholesky_plan(n, P.colptr, rowvals(P); max_map_bytes = 2^30, ordering)
        # the plan of the last pattern is kept
        @test K.kernel_cholesky_plan(n, P.colptr, rowvals(P); max_map_bytes = 2^30, ordering) === p
        @test isperm(p.permutation)
        ordering isa Symbol || @test p.permutation == ordering
        @test all(j -> p.rowval[p.colptr[j]] == j, 1:n)
        @test p.levelptr[1] == 1 && p.levelptr[end] == n + 1 && sort(p.levelcol) == 1:n
        @test p.dotptr[end] == length(p.left) + 1 == length(p.right) + 1
        @test p.map_bytes == sizeof(Int32) * (2n + length(p.levelptr) + 3 + 5 * p.nnz_factor + 2 * length(p.left))
        # a column depends on columns of earlier levels only
        level = zeros(Int, n)
        for d in 1:(length(p.levelptr) - 1)
            level[p.levelcol[p.levelptr[d]:(p.levelptr[d + 1] - 1)]] .= d
        end
        @test all(j -> all(t -> level[p.forwardcol[t]] < level[j], p.forwardptr[j]:(p.forwardptr[j + 1] - 1)), 1:n)

        h = K.cached_layout(p)
        @test K.cached_layout(p) === h
        @test h.entryptr[end] == p.nnz_factor + 1 && length(h.pairs) == length(p.left)
        A = kernel_cholesky_host_matrix(P)
        b = randn(n)
        F = kernel_cholesky_host_factor(p, h, nonzeros(A))
        @test F !== nothing
        S = Symmetric(Matrix(A), :L)
        x = kernel_cholesky_host_solve(p, h, F, b)
        @test norm(x - S \ b) <= 1.0e-12 * norm(x)
        # the factor is that of the matrix in the pivot order
        lower = zeros(n, n)
        for j in 1:n, e in p.colptr[j]:(p.colptr[j + 1] - 1)
            lower[p.rowval[e], j] = F[h.colstart[j] + e - p.colptr[j]]
        end
        @test norm(lower * lower' - Matrix(S)[p.permutation, p.permutation]) <= 1.0e-12 * norm(Matrix(S))
        # The trailing chain of levels of one column is a dense block: its entries, from the
        # maps of the products with the columns before the chain, have the entries of the
        # factor as their Cholesky factor, and its right-hand sides those of the forward walk.
        if h.tail !== nothing
            t = h.tail
            @test t.K >= K.TAIL_MIN && t.cols == p.levelcol[(n - t.K + 1):n]
            block = zeros(t.K, t.K)
            coordinates = [kernel_cholesky_host_unpack(t.d[m], t.K) for m in 1:t.M]
            for m in 1:t.M
                v = t.src[m] == 0 ? 0.0 : nonzeros(A)[t.src[m]]
                for k in t.xptr[m]:(t.xptr[m + 1] - 1)
                    v -= F[t.xpairs[k] % UInt32] * F[t.xpairs[k] >> 32]
                end
                block[coordinates[m]...] = v
            end
            D = cholesky(Symmetric(block, :L)).L
            @test maximum(m -> abs(F[t.q[m]] - D[coordinates[m]...]), 1:t.M) <= 1.0e-12 * maximum(abs, F)
            W = kernel_cholesky_host_forward(p, h, F, b)
            y = map(1:t.K) do a
                v = b[p.permutation[t.cols[a]]]
                for k in t.rptr[a]:(t.rptr[a + 1] - 1)
                    v -= F[t.rpairs[k] % UInt32] * W[t.rpairs[k] >> 32]
                end
                return v
            end
            @test norm(D \ y - W[t.cols]) <= 1.0e-12 * max(1, norm(W))
        end
        # a matrix that is not positive definite has no factor
        nonzeros(A)[P.colptr[max(1, n ÷ 2)]] = -5.0
        @test kernel_cholesky_host_factor(p, h, nonzeros(A)) === nothing
        # the limit of the maps: what the plan takes, and one byte less
        K.clear_plan_cache!()
        @test K.kernel_cholesky_plan(n, P.colptr, rowvals(P); max_map_bytes = p.map_bytes, ordering).source == p.source
        K.clear_plan_cache!()
        @test_throws "kernel_map_limit" K.kernel_cholesky_plan(n, P.colptr, rowvals(P); max_map_bytes = p.map_bytes - 1, ordering)
    end
    @testset "patterns and orderings that the analysis refuses" begin
        plan(rowptr, colval; ordering = :cholmod) = K.kernel_cholesky_plan(2, rowptr, colval; max_map_bytes = 2^20, ordering)
        @test_throws "triangle" plan(Cint[1, 2, 3], Cint[1, 1])
        @test_throws "diagonal" plan(Cint[1, 2, 2], Cint[1])
        @test_throws "twice" plan(Cint[1, 3, 4], Cint[1, 1, 2])
        @test_throws "compressed pattern" plan(Cint[1, 3], Cint[1, 2, 2])
        @test_throws "permutation" plan(Cint[1, 3, 4], Cint[1, 2, 2]; ordering = [1, 1])
        @test_throws "kernel_map_limit" K.kernel_cholesky_plan(2, Cint[1, 3, 4], Cint[1, 2, 2]; max_map_bytes = 0)
    end
end

@testset "Kernel Cholesky: signed plan of a saddle-point pattern (host part of the CUDA extension)" begin
    K = KernelCholeskyHost
    @testset "primal block of order $np, dual block of order $m with the diagonal $dual" for (np, m, dual) in ((6, 3, -1.0e-3), (12, 5, -1.0e-2), (12, 5, 0.0))
        n = np + m
        # The same matrix at every run (a linear congruential sequence in (-1, 1)): the
        # accuracy of a factorization without pivoting depends on its pivots.
        state = UInt64(np + m)
        next() = (state = state * 6364136223846793005 + 1442695040888963407; 2 * (Float64(state >> 11) / 2.0^53) - 1)
        A = zeros(n, n)
        for i in 1:np, j in i:np
            (i == j || abs(next()) < 0.3) && (A[i, j] = A[j, i] = i == j ? 2.5 + 0.5 * next() : 1.5 * next())
        end
        for c in 1:m, j in 1:np
            (j == c || abs(next()) < 0.3) && (A[np + c, j] = A[j, np + c] = 1.5 * next())
        end
        for c in 1:m
            A[np + c, np + c] = dual
        end
        # the lower triangle by columns, with every diagonal entry, zero or not
        rows = [i for j in 1:n for i in j:n if A[i, j] != 0 || i == j]
        cols = [j for j in 1:n for i in j:n if A[i, j] != 0 || i == j]
        P = SparseMatrixCSC{Float64, Cint}(sparse(rows, cols, [A[i, j] for (i, j) in zip(rows, cols)], n, n))
        @test nnz(P) == length(rows)
        b = [next() for _ in 1:n]
        inertia = (e = eigvals(Symmetric(A)); (count(>(0), e), count(<(0), e)))
        plan(; kwargs...) = (K.clear_plan_cache!(); K.kernel_cholesky_plan(n, P.colptr, rowvals(P); max_map_bytes = 2^30, kwargs...))
        unsigned = plan()
        @test !unsigned.signed && isempty(K.cached_layout(unsigned).pdiag)
        p = plan(signed = true)
        @test p.signed && isperm(p.permutation)
        # the products of a signed plan carry four more bytes each
        @test p.map_bytes == unsigned.map_bytes + sizeof(Int32) * length(p.left)
        h = K.cached_layout(p)
        @test length(h.pdiag) == length(h.pairs)
        # the diagonal entry of the column of the left entry of each product
        @test all(k -> h.diagonal[h.pairs[k] % UInt32] == h.pdiag[k], eachindex(h.pairs))
        function check(p, h)
            F, negative, replaced = kernel_cholesky_host_signed_factor(p, h, nonzeros(P), 1.0e-10)
            lower = zeros(n, n)
            for j in 1:n, e in p.colptr[j]:(p.colptr[j + 1] - 1)
                lower[p.rowval[e], j] = e == p.colptr[j] ? abs(F[h.colstart[j]]) : F[h.colstart[j] + e - p.colptr[j]]
            end
            signs = [sign(F[h.colstart[j]]) for j in 1:n]
            @test count(<(0), signs) == negative
            permuted = A[p.permutation, p.permutation]
            E = lower * Diagonal(signs) * lower' - permuted
            scale = max(1, norm(abs.(lower) * abs.(lower)', Inf))  # the rounding grows with the replaced pivots
            @test norm(E - Diagonal(diag(E)), Inf) < 1.0e-12 * scale
            if replaced == 0
                # the signs of the pivots are the inertia of the matrix, and the factors solve its systems
                @test (n - negative, negative) == inertia
                @test norm(E, Inf) < 1.0e-10 * max(1, norm(permuted, Inf))
                x = kernel_cholesky_host_signed_solve(p, h, F, b)
                @test norm(A * x - b) <= 1.0e-8 * norm(lower, Inf)^2 * norm(b)
            end
            return replaced
        end
        check(p, h)
        # the pairing: every row of the dual block follows a matched primal neighbor, so that no
        # pivot of the dual block is zero by structure, and a zero dual diagonal needs no bound
        @test_throws "signed" plan(pairing = true)
        @test_throws "n_primal" plan(signed = true, pairing = true, n_primal = n + 1)
        @test_throws "pivot order" plan(signed = true, pairing = true, n_primal = np, ordering = collect(1:n))
        pp = plan(signed = true, pairing = true, n_primal = np)
        @test isperm(pp.permutation)
        @test all(j -> pp.permutation[j] <= np || pp.forwardptr[j + 1] > pp.forwardptr[j], 1:n)
        @test check(pp, K.cached_layout(pp)) == 0
        # a primal row that is no partner is not matched
        priority = fill(Int32(0), np)
        priority[1] = typemax(Int32)
        pq = plan(signed = true, pairing = true, n_primal = np, pair_priority = priority)
        @test isperm(pq.permutation)
        mate = K.kkt_matching(rows, cols, n, np, priority)
        @test mate[1] == 0 && all(d -> mate[d] == 0 || (mate[d] <= np && mate[mate[d]] == d), (np + 1):n)
        @test_throws "pair_priority" plan(signed = true, pairing = true, n_primal = np, pair_priority = priority[1:(end - 1)])
    end
end
