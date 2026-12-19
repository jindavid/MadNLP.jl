using MadCore: BatchMatrix, BatchVector, Mask, @masked, allcolumns, batch, colmap!, column, foreach_column, nbatch, onecolumn, similar_batch

# the bits of an array, to compare results bit for bit
bits(x) = reinterpret(UInt64, vec(collect(Float64, x)))

@testset "Batches" begin
    @testset "A batch of one is its vector" begin
        v = randn(7)
        A = batch(v)
        @test size(A) == (7, 1) && nbatch(A) == 1
        @test column(A, 1) === v
        A .= 2 .* A .+ 1
        @test v == A[:, 1]
        # a view of rows: of the vector, or the batch of that view of the vector
        @test view(A, [1, 3]) == view(v, [1, 3])
        @test view(A, [1, 3]) isa SubArray{Float64, 1, Vector{Float64}}
        @test column(view(A, [1, 3], :), 1) == view(v, [1, 3])
        w = MadCore._madnlp_unsafe_wrap(A, 3, 2)
        @test column(w, 1) == v[2:4]
        @test nbatch(v) == 1 && column(v, 2) === v
    end

    @testset "A batch of several columns" begin
        X = randn(6, 3)
        A = BatchMatrix(X)
        @test nbatch(A) == 3 && size(A) == (6, 3)
        @test column(A, 2) isa Vector{Float64} && column(A, 2) == X[:, 2]
        column(A, 2)[1] = 7.0
        @test X[1, 2] == 7.0
        R = view(A, [2, 5], :)
        @test nbatch(R) == 3 && column(R, 3) == X[[2, 5], 3]
        S = similar_batch(A, 4)
        @test S isa typeof(A) && size(S) == (4, 3)
        @test similar_batch(batch(randn(5)), 2) isa typeof(batch(randn(2)))
    end

    X = BatchMatrix(randn(100, 4))
    Y = BatchMatrix(randn(100, 4))
    M = Mask([true, false, true, true])
    @test collect(M) == [1, 3, 4] && length(M) == 3

    @testset "colmap! is the function of each column, bit for bit" begin
        out = fill(-1.0, 4)
        colmap!(out, norm, M, X, Inf)
        @test out[2] == -1.0
        @test all(b -> out[b] === norm(X[:, b], Inf), M)
        colmap!(out, dot, allcolumns(X), X, Y)
        @test all(b -> out[b] === dot(X[:, b], Y[:, b]), 1:4)
        f(out, X, Y) = colmap!(out, dot, allcolumns(X), X, Y)
        f(out, X, Y)
        @test (@allocated f(out, X, Y)) == 0
        @test onecolumn(norm, batch(X[:, 1]), 1) === norm(X[:, 1], 1)
        @test_throws ArgumentError onecolumn(norm, X)
        # a value per instance: each column gets its own, into a value per instance
        v = BatchVector([1.0, 2.0, 3.0, 4.0])
        @test nbatch(v) == 4 && column(v, 3) === 3.0
        w = BatchVector{Float64}(4)
        g(w, X, v) = colmap!(w, (x, a) -> a * norm(x, 1), allcolumns(X), X, v)
        g(w, X, v)
        @test all(b -> w[b] === v[b] * norm(X[:, b], 1), 1:4)
        @test (@allocated g(w, X, v)) == 0
    end

    @testset "foreach_column calls on the active columns only" begin
        Z = copy(Y.data)
        foreach_column(axpy!, M, 0.5, X, Y)
        for b in 1:4
            z = Z[:, b]
            b in M && axpy!(0.5, X.data[:, b], z)
            @test bits(Y[:, b]) == bits(z)
        end
        g(X, Y) = foreach_column(axpy!, allcolumns(X), 0.5, X, Y)
        g(X, Y)
        @test (@allocated g(X, Y)) == 0
    end

    @testset "@masked broadcasts on the active columns only" begin
        Z = BatchMatrix(copy(Y.data))
        s = 0.3
        @masked M begin
            Y .= s .* X .+ exp.(Y)
            Y .-= X
        end
        for b in 1:4
            z = Z[:, b]
            if b in M
                z .= s .* X.data[:, b] .+ exp.(z)
                z .-= X.data[:, b]
            end
            @test bits(Y[:, b]) == bits(z)
        end
        # all columns: the broadcast itself
        @masked allcolumns(Y) Z .= sqrt.(abs.(Y))
        @test Z.data == sqrt.(abs.(Y.data))
        # an inactive column is not computed: no DomainError from its entries
        Y.data .= abs.(Y.data)
        Y.data[:, 2] .= -1.0
        z2 = Z.data[:, 2]
        @masked M Z .= sqrt.(Y)
        @test Z.data[:, 2] == z2
        @test Z.data[:, [1, 3, 4]] == sqrt.(Y.data[:, [1, 3, 4]])
        h(M, Z, Y) = (@masked M Z .= Y .+ 1)
        h(allcolumns(Y), Z, Y)
        @test (@allocated h(allcolumns(Y), Z, Y)) == 0
    end

    @testset "The linear solver of a batch of one is the solver" begin
        n = 8
        A = Matrix(Symmetric(randn(n, n) + 2n * I))
        ls = MadCore.LapackCPUSolver(Matrix(LowerTriangular(A)))
        ls2 = MadCore.LapackCPUSolver(Matrix(LowerTriangular(A)))
        @test MadCore.member(ls, 1) === ls
        @test_throws BoundsError MadCore.member(ls, 2)
        MadCore.factorize!(ls, allcolumns(1))
        MadCore.factorize!(ls2)
        b = randn(n)
        x, x2 = batch(copy(b)), copy(b)
        MadCore.solve!(ls, x, allcolumns(x))
        MadCore.solve_linear_system!(ls2, x2)
        @test bits(x) == bits(x2)
        @test MadCore.inertia(ls, 1) == MadCore.inertia(ls2)
        @test MadCore.is_factorized(ls, 1)
    end
end
