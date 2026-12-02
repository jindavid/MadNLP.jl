using Test, LinearAlgebra, SparseArrays, Random
using CUDA
using MadCore, MadNLPCore, cuMadNLP

# CUDSSBatchSolver against CUDSSSolver on each matrix: random matrices of one sparsity pattern,
# positive definite or of KKT type, some of them not positive definite or with an indefinite
# primal block.

# The pattern of the lower triangle: a sparse primal block of order `np`, a diagonal dual block
# of order `nd`, and a coupling of full rank.
function cudss_batch_pattern(rng, np, nd)
    H = sprand(rng, np, np, 0.1)
    H = tril(H + H') + I
    J = sprand(rng, nd, np, 0.2) + sparse(1:nd, 1:nd, 1.0, nd, np)
    return SparseMatrixCSC{Float64, Cint}([H spzeros(np, nd); J sparse(1.0I, nd, nd)])
end

# Random values on the pattern. The matrix is diagonally dominant, hence positive definite; with
# `kkt`, its dual diagonal is negative instead, so that it has `np` positive eigenvalues. The
# diagonal entries `flips` are negative: the matrix is not positive definite, or its primal
# block is indefinite.
function cudss_batch_matrix(rng, P, np; kkt, flips = ())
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
        rows[k] == j || continue
        v[k] = j in flips ? -1.0 : kkt && j > np ? -1.0 - rand(rng) : 1.0 + offdiagonal[j]
    end
    return L
end

function cudss_batch_options(; kwargs...)
    opt = MadCore.default_options(MadCore.CUDSSSolver)
    for (name, value) in kwargs
        setproperty!(opt, name, value)
    end
    return opt
end

# The matrices on the device. With `shared`, their values are the columns of one array, member
# after member; otherwise every other column of one, so that they do not follow each other.
function cudss_batch_device(Ls; shared)
    P = first(Ls)
    stride = shared ? 1 : 2
    flat = CUDA.zeros(Float64, nnz(P), stride * length(Ls))
    colptr, rowval = CuVector(SparseArrays.getcolptr(P)), CuVector(rowvals(P))
    return map(enumerate(Ls)) do (b, L)
        values = view(flat, :, stride * (b - 1) + 1)
        copyto!(values, nonzeros(L))
        CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(colptr, rowval, values, size(P))
    end
end

# CUDSSSolver on one matrix: its inertia, and its solution of each column of `rhs` (the columns
# themselves if the factorization failed).
function cudss_single(L, opt, rhs)
    M = MadCore.create_linear_solver(MadCore.CUDSSSolver, CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(L); opt = deepcopy(opt))
    MadCore.factorize!(M)
    inertia = MadCore.inertia(M)
    failed = inertia in ((size(L, 1) - 2, 1, 1), (0, 1, size(L, 1)))
    x = copy(rhs)
    failed || for j in axes(x, 2)
        xj = CuVector(x[:, j])
        MadCore.solve_linear_system!(M, xj)
        x[:, j] = Array(xj)
    end
    return (; inertia, failed, x)
end

cudss_batch_error(x, y) = norm(x - y) / norm(y)
cudss_eigen_inertia(L) = (e = eigvals(Symmetric(Matrix(L), :L)); (count(>(0), e), count(==(0), e), count(<(0), e)))

function cudss_batch(As, opt)
    batch = MadCore.CUDSSBatchSolver{Float64}(MadCore.BatchScheduler())
    members = [MadCore.add_member!(batch, MadCore.CUDSSSolver, A; opt = deepcopy(opt)) for A in As]
    return batch, members
end

# solve_members! for the right-hand sides `xs` of `members`
function cudss_batch_solve!(batch, members, xs)
    foreach((member, x) -> member.rhs = x, members, xs)
    MadCore.solve_members!(batch, members)
    foreach(member -> member.rhs = nothing, members)
    return xs
end

function test_cudss_batch(opt, kkt; B = 7, np = 30, nd = 12)
    n = np + nd
    cholesky = opt.cudss_algorithm == MadCore.CHOLESKY
    rng = MersenneTwister(1)
    P = cudss_batch_pattern(rng, np, nd)

    cases = [(bad, shared) for bad in (Int[], [3], [3, 6], [1, 2, 7], collect(1:B)) for shared in (false, true)]
    @testset "each member as CUDSSSolver alone: $(length(bad)) of $B bad, shared values $shared" for (bad, shared) in cases
        Ls = [cudss_batch_matrix(rng, P, np; kkt, flips = b in bad ? rand(rng, 1:np, 1 + b % 3) : ()) for b in 1:B]
        rhs = randn(rng, n, B)
        ref = [cudss_single(Ls[b], opt, rhs[:, b]) for b in 1:B]
        # the premise: the bad members fail under Cholesky, and cuDSS reports the inertia of the others
        @test [r.failed for r in ref] == [cholesky && b in bad for b in 1:B]
        cholesky || @test [r.inertia for r in ref] == cudss_eigen_inertia.(Ls)

        batch, members = cudss_batch(cudss_batch_device(Ls; shared), opt)
        @test MadCore.is_inertia(batch) && all(MadCore.is_inertia, members)
        MadCore.factorize_members!(batch, members)
        @test batch.cudss.shared == shared
        @test MadCore.inertia.(members) == [r.inertia for r in ref]
        @test MadCore.is_factorized.(members) == [!r.failed for r in ref]
        @test !any(MadCore.improve!, members)
        # the members that succeeded hold their factorization, whatever calls it took to find
        # the others; those that failed are not solved
        xs = cudss_batch_solve!(batch, members, [CuVector(rhs[:, b]) for b in 1:B])
        for b in 1:B
            if ref[b].failed
                @test Array(xs[b]) == rhs[:, b]
            else
                @test cudss_batch_error(Array(xs[b]), ref[b].x) <= 1.0e-10
            end
        end
    end

    Ls = [cudss_batch_matrix(rng, P, np; kkt, flips = b in (3, 6) ? (b, 2b) : ()) for b in 1:B]
    rhs = randn(rng, n, B)
    ref = [cudss_single(Ls[b], opt, rhs[:, b]) for b in 1:B]
    good = findall(r -> !r.failed, ref)

    @testset "some members, shared values $shared" for shared in (false, true)
        As = cudss_batch_device(Ls; shared)
        batch, members = cudss_batch(As, opt)
        # the first factorization, of some members only: the others have no values yet
        first_members = [2, 4, 7]
        others = setdiff(1:B, first_members)
        foreach(b -> fill!(nonzeros(As[b]), NaN), others)
        MadCore.factorize_members!(batch, members[first_members])
        @test MadCore.inertia.(members[first_members]) == [ref[b].inertia for b in first_members]
        @test !any(MadCore.is_factorized, members[others])
        @test all(b -> all(isnan, Array(nonzeros(As[b]))), others)
        foreach(b -> copyto!(nonzeros(As[b]), nonzeros(Ls[b])), others)
        MadCore.factorize_members!(batch, members[others])
        @test MadCore.inertia.(members) == [r.inertia for r in ref]
        xs = cudss_batch_solve!(batch, members, [CuVector(rhs[:, b]) for b in 1:B])
        @test all(b -> cudss_batch_error(Array(xs[b]), ref[b].x) <= 1.0e-10, good)

        # new matrices for members 2 and 5, factorized alone: the factors of the others are
        # not touched and their values not read (they are destroyed meanwhile, in the matrices
        # and in the array that cuDSS reads)
        changed = [5, 2]
        kept = setdiff(1:B, changed)
        new_Ls = copy(Ls)
        foreach(b -> new_Ls[b] = cudss_batch_matrix(rng, P, np; kkt), changed)
        new_ref = [b in changed ? cudss_single(new_Ls[b], opt, rhs[:, b]) : ref[b] for b in 1:B]
        foreach(b -> copyto!(nonzeros(As[b]), nonzeros(new_Ls[b])), changed)
        foreach(b -> fill!(nonzeros(As[b]), NaN), kept)
        V = MadCore.batch_values(batch)
        foreach(b -> fill!(view(V, :, b), NaN), kept)
        MadCore.factorize_members!(batch, members[changed])
        @test MadCore.inertia.(members) == [r.inertia for r in new_ref]
        xs = cudss_batch_solve!(batch, members, [CuVector(rhs[:, b]) for b in 1:B])
        for b in 1:B
            if new_ref[b].failed
                @test Array(xs[b]) == rhs[:, b]
            else
                @test cudss_batch_error(Array(xs[b]), new_ref[b].x) <= 1.0e-10
            end
        end
        # a solve of some members: one with a right-hand side of several columns
        R = randn(rng, n, 3)
        r4 = cudss_single(new_Ls[4], opt, R)
        x1, X4 = CuVector(rhs[:, 1]), CuMatrix(R)
        cudss_batch_solve!(batch, members[[4, 1]], [X4, x1])
        @test cudss_batch_error(Array(x1), new_ref[1].x) <= 1.0e-10
        @test cudss_batch_error(Array(X4), r4.x) <= 1.0e-10
        # a right-hand side of another length is an error of its member only
        x1 = CuVector(rhs[:, 1])
        members[2].rhs, members[1].rhs = CUDA.zeros(Float64, n + 1), x1
        MadCore.solve_members!(batch, members[[2, 1]])
        @test members[2].error isa DimensionMismatch && members[1].error === nothing
        @test cudss_batch_error(Array(x1), new_ref[1].x) <= 1.0e-10
        members[2].error = members[2].rhs = members[1].rhs = nothing
    end

    @testset "factorize_batch!, solve_batch!, shared values $shared" for shared in (false, true)
        As = cudss_batch_device(Ls; shared)
        batch, members = cudss_batch(As, opt)
        V = MadCore.batch_values(batch)
        @test size(V) == (nnz(P), B)
        @test (pointer(V) == pointer(nonzeros(As[1]))) == shared
        @test_throws ArgumentError MadCore.add_member!(batch, MadCore.CUDSSSolver, As[1]; opt = deepcopy(opt))
        # the values in place: the array of the solver is written here, as a later caller would
        shared || copyto!(V, reduce(hcat, nonzeros.(Ls)))
        active = good[1:(end - 1)]
        @test MadCore.factorize_batch!(batch, active)
        inertias = [ref[b].inertia for b in active]
        @test MadCore.batch_inertia(batch) == (sum(first, inertias), sum(last, inertias))
        if cholesky
            # a failure is reported for the members of the call together, and the others are factorized
            @test !MadCore.factorize_batch!(batch, collect(1:B))
            @test !MadCore.factorize_batch!(batch, [3])
            @test MadCore.inertia(members[3]) == ref[3].inertia
            @test MadCore.factorize_batch!(batch, [good[end]])
        else
            @test MadCore.factorize_batch!(batch, collect(1:B))
            inertias = [r.inertia for r in ref]
            @test MadCore.batch_inertia(batch) == (sum(first, inertias), sum(last, inertias))
            # the inertia of a member is that of a call for it alone
            @test_throws ErrorException MadCore.inertia(members[3])
            @test MadCore.factorize_batch!(batch, [3])
            @test MadCore.inertia(members[3]) == ref[3].inertia
            @test MadCore.batch_inertia(batch) == (ref[3].inertia[1], ref[3].inertia[3])
        end
        @test MadCore.factorize_batch!(batch, Int[])
        # one solve in place for some members: the other columns are not changed
        X = CuMatrix(rhs)
        @test MadCore.solve_batch!(batch, X, active) === X
        solution = Array(X)
        for b in 1:B
            if b in active
                @test cudss_batch_error(solution[:, b], ref[b].x) <= 1.0e-10
            else
                @test solution[:, b] == rhs[:, b]
            end
        end
        # some rows of a larger array, which cuDSS cannot read in place
        W = CuMatrix(vcat(rhs, ones(2, B)))
        MadCore.solve_batch!(batch, view(W, 1:n, :), good)
        solution = Array(W)
        @test all(b -> cudss_batch_error(solution[1:n, b], ref[b].x) <= 1.0e-10, good)
        @test all(isone, solution[(n + 1):end, :])
        @test_throws DimensionMismatch MadCore.solve_batch!(batch, CUDA.zeros(Float64, n, B + 1), good)
    end

    @testset "requests of tasks, right-hand sides in one array" begin
        Ls = [cudss_batch_matrix(rng, P, np; kkt) for b in 1:B]
        rhs = randn(rng, n, B)
        ref = [cudss_single(Ls[b], opt, rhs[:, b]) for b in 1:B]
        batch, members = cudss_batch(cudss_batch_device(Ls; shared = true), opt)
        X = CuMatrix(rhs)
        MadCore.run_tasks!(batch.scheduler, members) do member
            MadCore.factorize!(member)
            MadCore.solve_linear_system!(member, view(X, :, member.index))
        end
        @test MadCore.inertia.(members) == [r.inertia for r in ref]
        @test all(b -> cudss_batch_error(Array(X)[:, b], ref[b].x) <= 1.0e-10, 1:B)
        # the right-hand sides of all members, one after the other in memory, are solved in place
        foreach(member -> member.rhs = view(X, :, member.index), members)
        ext = Base.get_extension(MadCore, :MadCoreCUDSSExt)
        @test pointer(ext.shared_columns(members, 1, n, B, Float64)) == pointer(X)
        @test ext.shared_columns(members[2:end], 1, n, B, Float64) === nothing
        @test ext.shared_columns(reverse(members), 1, n, B, Float64) isa CuMatrix
        members[1].rhs = CuVector(rhs[:, 1])
        @test ext.shared_columns(members, 1, n, B, Float64) === nothing
        foreach(member -> member.rhs = nothing, members)
    end
    return
end

@testset "CUDSSBatchSolver" begin
    @testset "Cholesky" begin
        test_cudss_batch(cudss_batch_options(cudss_algorithm = MadCore.CHOLESKY, cudss_pivoting = false, cudss_deferred_analysis = true), false)
    end
    @testset "LDL" begin
        test_cudss_batch(cudss_batch_options(cudss_algorithm = MadCore.LDL), true)
    end
    @testset "LDL with matching and a pivot epsilon" begin
        opt = cudss_batch_options(cudss_algorithm = MadCore.LDL, cudss_matching = true, cudss_pivot_epsilon = 1.0e-10, cudss_deferred_analysis = true)
        test_cudss_batch(opt, true)
    end
    @testset "LDL with Bunch-Kaufman pivoting at every factorization" begin
        opt = cudss_batch_options(
            cudss_algorithm = MadCore.LDL, cudss_pivot_type = 'B', cudss_matching = true, cudss_matching_alg = "algo6",
            cudss_deferred_analysis = true, cudss_refactorization = false,
        )
        test_cudss_batch(opt, true)
    end

    @testset "LDL: the inertia of each member, not of their sum" begin
        # cuDSS counts the zero eigenvalue of a singular KKT matrix (a dual row and column of
        # zeros) as positive. Next to a matrix with a negative eigenvalue too many, the sum of
        # the two inertias is that of two matrices of the correct inertia: the inertia of a
        # member is that of a factorization of its matrix alone.
        rng = MersenneTwister(4)
        np, nd = 30, 12
        P = cudss_batch_pattern(rng, np, nd)
        opt = cudss_batch_options(cudss_algorithm = MadCore.LDL)
        Ls = [cudss_batch_matrix(rng, P, np; kkt = true, flips = b in (2, 3) ? rand(rng, 1:np, 1) : ()) for b in 1:5]
        for j in 1:(np + nd), k in nzrange(Ls[1], j)
            (rowvals(Ls[1])[k] == np + 1 || j == np + 1) && (nonzeros(Ls[1])[k] = 0.0)
        end
        ref = [cudss_single(L, opt, randn(rng, np + nd)) for L in Ls]
        @testset "shared values $shared" for shared in (false, true)
            batch, members = cudss_batch(cudss_batch_device(Ls; shared), opt)
            MadCore.factorize_members!(batch, members)
            @test MadCore.inertia.(members) == [r.inertia for r in ref]
            @test MadCore.factorize_batch!(batch, collect(1:5))
            @test MadCore.batch_inertia(batch) == (sum(r -> r.inertia[1], ref), sum(r -> r.inertia[3], ref))
        end
    end

    @testset "members" begin
        rng = MersenneTwister(2)
        np, nd = 12, 5
        P = cudss_batch_pattern(rng, np, nd)
        L = cudss_batch_matrix(rng, P, np; kkt = true)
        A = only(cudss_batch_device([L]; shared = true))
        opt = cudss_batch_options()
        batch = MadCore.CUDSSBatchSolver{Float64}(MadCore.BatchScheduler())
        @test batch isa MadCore.AbstractBatchLinearSolver{Float64}
        @test occursin("cuDSS", MadCore.introduce(batch))
        member = MadCore.add_member!(batch, MadCore.CUDSSSolver, A; opt)
        @test member isa MadCore.BatchMemberSolver && member.index == 1
        # another pattern, of the same size and number of nonzeros
        Q = copy(P)
        k = findfirst(k -> rowvals(Q)[k] > 1, nzrange(Q, 1))
        rowvals(Q)[nzrange(Q, 1)[k]] = setdiff(2:(np + nd), rowvals(Q)[nzrange(Q, 1)])[end]
        sort!(view(rowvals(Q), nzrange(Q, 1)))
        other = only(cudss_batch_device([Q]; shared = true))
        @test_throws "one sparsity pattern" MadCore.add_member!(batch, MadCore.CUDSSSolver, other; opt)
        @test_throws ArgumentError MadCore.add_member!(batch, MadCore.CUDSSSolver, A; opt = cudss_batch_options(cudss_pivot_epsilon = 1.0e-8))
        @test_throws ArgumentError MadCore.add_member!(batch, MadCore.LapackCUDASolver, A; opt)
        @test_throws ArgumentError MadCore.add_member!(batch, MadCore.CUDSSSolver, P; opt)
        for unsupported in ((; cudss_algorithm = MadCore.LU), (; cudss_analysis_each_factorization = true), (; cudss_reanalyze_on_improve = true))
            empty_batch = MadCore.CUDSSBatchSolver{Float64}(MadCore.BatchScheduler())
            @test_throws ArgumentError MadCore.add_member!(empty_batch, MadCore.CUDSSSolver, A; opt = cudss_batch_options(; unsupported...))
        end
        @test length(batch.matrices) == 1
        # one member: its values are read in place, and it is the solver of its matrix
        rhs = randn(rng, np + nd)
        ref = cudss_single(L, opt, rhs)
        MadCore.factorize!(member)
        @test batch.cudss.shared
        @test MadCore.inertia(member) == ref.inertia == (np, 0, nd)
        x = CuVector(rhs)
        @test MadCore.solve_linear_system!(member, x) === x
        @test cudss_batch_error(Array(x), ref.x) <= 1.0e-10
        @test_throws ArgumentError MadCore.add_member!(batch, MadCore.CUDSSSolver, A; opt)
    end

    @testset "madnlp" begin
        starts = ([0.0, 0.0], [-2.0, 1.0], [0.5, 2.0], [1.0, -1.0], [-1.0, 3.0], [2.0, 2.0])
        models = [MadCore.SparseWrapperModel(CuVector, MadNLPCore.HS15Model(; x0)) for x0 in starts]
        @testset "$name" for (name, options) in (("default preset", (;)), ("CondensedPreset", (; preset = MadNLPCore.CondensedPreset)))
            singles = [madnlp(model; print_level = MadNLPCore.ERROR, options...) for model in models]
            solver = MadNLPBatchSolver(models; batch_linear_solver = MadCore.CUDSSBatchSolver, print_level = MadNLPCore.ERROR, options...)
            @test solver.linear_solver isa MadCore.CUDSSBatchSolver{Float64}
            @test length(solver.linear_solver.matrices) == length(models)
            results = MadNLPCore.solve!(solver)
            @test solver.linear_solver.cudss.analyzed
            for (single, result) in zip(singles, results)
                @test result.status == single.status
                @test result.iter == single.iter
                @test result.objective ≈ single.objective rtol = 1.0e-8
            end
        end
    end
end
