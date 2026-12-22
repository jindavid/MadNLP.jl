using Test, LinearAlgebra, SparseArrays, Random
using CUDA
using MadCore, MadNLPCore, cuMadNLP

# RoutedCholeskyBatchSolver against the Cholesky factorization, on the host, of the matrix that
# each member factorized last: calls of many members (the kernels) and of few (cuDSS, one matrix
# per member), members that are not positive definite in either, a batch without a call of few
# members against the kernels alone, bit for bit, batches whose calls all go to cuDSS, the solves
# of a scaled KKT system, and batches of models solved with it.

const RoutedExt = Base.get_extension(MadCore, :MadCoreCUDSSExt)
const Routed = RoutedExt.KernelCholesky

# The pattern of the lower triangle of the five-point stencil of an `m × m` grid, and random
# values on a pattern: diagonally dominant, hence positive definite, or with a negative
# diagonal entry if `bad`.
function routed_grid(m)
    idx(i, j) = (j - 1) * m + i
    rows, cols = Int[], Int[]
    for j in 1:m, i in 1:m
        i < m && (push!(rows, idx(i + 1, j)); push!(cols, idx(i, j)))
        j < m && (push!(rows, idx(i, j + 1)); push!(cols, idx(i, j)))
    end
    return SparseMatrixCSC{Float64, Cint}(sparse(rows, cols, 1.0, m * m, m * m) + sparse(1.0I, m * m, m * m))
end
function routed_values(rng, P, bad::Bool)
    n, rows = size(P, 1), rowvals(P)
    v = 0.3 .* randn(rng, nnz(P))
    offdiagonal = zeros(n)
    for j in 1:n, k in nzrange(P, j)
        rows[k] == j && continue
        offdiagonal[rows[k]] += abs(v[k])
        offdiagonal[j] += abs(v[k])
    end
    flipped = bad ? rand(rng, 1:n) : 0
    for j in 1:n, k in nzrange(P, j)
        rows[k] == j && (v[k] = j == flipped ? -1.0 : 1.0 + offdiagonal[j])
    end
    return v
end

function routed_options(; kwargs...)
    opt = MadCore.default_options(MadCore.CUDSSSolver)
    opt.cudss_algorithm = MadCore.CHOLESKY
    for (name, value) in kwargs
        setproperty!(opt, name, value)
    end
    return opt
end
routed_mask(B, idx) = MadCore.Mask([b in idx for b in 1:B])

# A routed solver of `B` members with the pattern `P`, and the reference of each member: the
# Cholesky factorization on the host of the matrix that it factorized last, `nothing` if that
# failed, `missing` before the first one.
mutable struct RoutedCase
    S::Any
    A::MadCore.BatchCSC
    reference::Vector{Any}
    P::SparseMatrixCSC{Float64, Cint}
    rng::MersenneTwister
end
function RoutedCase(P, B; seed = 1, options...)
    A = MadCore.BatchCSC(CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(P), CUDA.zeros(Float64, nnz(P), B))
    S = MadCore.create_linear_solver(MadCore.RoutedCholeskyBatchSolver, A; opt = routed_options(; options...))
    return RoutedCase(S, A, Any[missing for _ in 1:B], P, MersenneTwister(seed))
end

# New values for the members `idx`, those of `bad` not positive definite, and their
# factorization: each member has the result of its own matrix.
function routed_factorize!(c::RoutedCase, idx, bad = ())
    P, n, B = c.P, size(c.P, 1), length(c.reference)
    for b in idx
        v = routed_values(c.rng, P, b in bad)
        host = cholesky(Symmetric(SparseMatrixCSC{Float64, Int}(SparseMatrixCSC(n, n, SparseArrays.getcolptr(P), rowvals(P), v)), :L); check = false)
        @test issuccess(host) == !(b in bad)
        c.reference[b] = issuccess(host) ? host : nothing
        copyto!(view(nonzeros(c.A), :, b), v)
    end
    MadCore.factorize!(c.S, routed_mask(B, idx))
    for b in idx
        @test MadCore.is_factorized(c.S, b) == !(b in bad)
        @test MadCore.inertia(c.S, b) == (b in bad ? (n - 2, 1, 1) : (n, 0, 0))
    end
    return
end

# The solve of the members `idx`: each has the solution of the matrix it factorized last, or its
# right-hand side if that failed; the columns of the other members are not changed.
function routed_solve!(c::RoutedCase, idx)
    n, B = size(c.P, 1), length(c.reference)
    R = randn(c.rng, n, B)
    X = CuMatrix(R)
    @test MadCore.solve!(c.S, X, routed_mask(B, idx)) === X
    x = Array(X)
    for b in 1:B
        if b in idx && c.reference[b] isa SparseArrays.CHOLMOD.Factor
            @test norm(x[:, b] - c.reference[b] \ R[:, b]) <= 1.0e-9 * norm(x[:, b])
        else
            @test x[:, b] == R[:, b]
        end
    end
    return
end
routed_in_cudss(S) = count(!isnothing, S.members)

@testset "RoutedCholeskyBatchSolver" begin
    grid9, grid14 = routed_grid(9), routed_grid(14)
    B = 24

    @testset "the calls go to the kernels or to cuDSS by their members" begin
        c = RoutedCase(grid9, B; routed_threshold = 4, routed_patience = 0)
        S = c.S
        @test S.threshold == 4 && S.kernels isa Routed.KernelCholeskyState && MadCore.nbatch(S) == B
        @test MadCore.is_inertia(S) && routed_in_cudss(S) == 0
        # many members: the kernels; a member that is not positive definite fails alone
        routed_factorize!(c, 1:B, (5,))
        routed_solve!(c, 1:B)
        @test (S.kernel_calls, S.cudss_calls) == (1, 0) && all(S.in_kernels)
        # few members: cuDSS, one matrix per member, set up at its first call
        routed_factorize!(c, [5, 9, 13], (9,))
        @test (S.kernel_calls, S.cudss_calls) == (1, 1) && routed_in_cudss(S) == 3
        @test !S.in_kernels[5] && !S.in_kernels[9] && !S.in_kernels[13] && S.in_kernels[1]
        routed_solve!(c, [5, 9, 13])
        routed_factorize!(c, [9])
        @test S.cudss_calls == 2 && routed_in_cudss(S) == 3
        # a solve of the members of both: each by the solver of its last factorization
        routed_solve!(c, 1:B)
        routed_solve!(c, [2, 13])
        routed_factorize!(c, 6:B, (7,))
        @test S.kernel_calls == 2 && S.in_kernels[13] && !S.in_kernels[5]
        routed_solve!(c, 1:B)
        routed_solve!(c, [1, 2, 3])
        @test occursin("kernel Cholesky", MadCore.introduce(S)) && occursin("cuDSS", MadCore.introduce(S))
        @test !any(b -> MadCore.improve!(S, b), 1:B)
    end

    @testset "a batch without a call of few members: the calls of the kernels alone" begin
        rng = MersenneTwister(3)
        P, n = grid14, size(grid14, 1)
        Vh = reduce(hcat, [routed_values(rng, P, b == 11) for b in 1:40])
        rhs = randn(rng, n, 40)
        function solutions(S)
            copyto!(S.values, Vh)
            MadCore.factorize!(S, routed_mask(40, 1:40))
            X = CuMatrix(rhs)
            MadCore.solve!(S, X, routed_mask(40, 1:40))
            MadCore.factorize!(S, routed_mask(40, 20:40))
            MadCore.solve!(S, X, routed_mask(40, 17:40))
            return Array(X), [MadCore.is_factorized(S, b) for b in 1:40], [MadCore.inertia(S, b) for b in 1:40]
        end
        A() = MadCore.BatchCSC(CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(P), CUDA.zeros(Float64, nnz(P), 40))
        routed = MadCore.create_linear_solver(MadCore.RoutedCholeskyBatchSolver, A(); opt = routed_options())
        kernels = Routed.KernelCholeskyState(A(); opt = routed_options())
        x, factorized, inertias = solutions(routed)
        y, kernel_factorized, kernel_inertias = solutions(kernels)
        @test x == y && factorized == kernel_factorized && inertias == kernel_inertias
        @test routed.threshold == 4 && routed.cudss_calls == 0 && routed_in_cudss(routed) == 0
        @test (routed.kernels.factorization_calls, routed.kernels.solve_calls) == (kernels.factorization_calls, kernels.solve_calls) == (2, 2)
    end

    @testset "a member has cuDSS set up at its routed_patience-th call of few members" begin
        c = RoutedCase(grid9, 8; routed_threshold = 4, routed_patience = 3)
        S = c.S
        routed_factorize!(c, 1:8)
        # the calls of few members go to the kernels until each of their members is set up
        routed_factorize!(c, [2, 3])
        routed_factorize!(c, [2, 3], (3,))
        @test (S.kernel_calls, S.cudss_calls) == (3, 0)
        routed_factorize!(c, [2])
        @test (S.kernel_calls, S.cudss_calls) == (3, 1) && S.members[2] !== nothing && !S.in_kernels[2]
        routed_factorize!(c, [2, 4])
        @test (S.kernel_calls, S.cudss_calls) == (4, 1) && S.in_kernels[2]
        routed_factorize!(c, [3], (3,))
        @test (S.kernel_calls, S.cudss_calls) == (4, 2) && S.members[3] !== nothing && S.members[4] === nothing
        routed_solve!(c, 1:8)
    end

    @testset "routed_threshold = 0: every factorization by the kernels" begin
        c = RoutedCase(grid9, 6; routed_threshold = 0)
        routed_factorize!(c, [3], (3,))
        routed_factorize!(c, 1:6)
        routed_solve!(c, [2])
        @test c.S.kernel_calls == 2 && c.S.cudss_calls == 0 && routed_in_cudss(c.S) == 0
    end

    @testset "a batch of no more members than the threshold: every call in cuDSS, without the kernels" begin
        # grid9: threshold 4 by the rule; a batch of 2 members is not analyzed for the kernels
        for B in (2, 4)
            c = RoutedCase(grid9, B)
            @test c.S.kernels === nothing && c.S.threshold == B
            routed_factorize!(c, 1:B, (2,))
            routed_solve!(c, 1:B)
            routed_factorize!(c, [2])
            routed_solve!(c, [1, 2])
            @test c.S.kernel_calls == 0 && c.S.cudss_calls == 2 && routed_in_cudss(c.S) == B
            @test occursin("one matrix per member", MadCore.introduce(c.S))
        end
        # more members than that: the kernels
        c = RoutedCase(grid9, 5)
        @test c.S.kernels !== nothing && c.S.threshold == 4
    end

    @testset "a batch that the kernels cannot take goes to cuDSS, one matrix per member" begin
        Routed.clear_plan_cache!()
        c = @test_logs (:warn, r"cuDSS, one matrix per member") RoutedCase(grid9, 5; kernel_map_limit = 1024)
        @test c.S.kernels === nothing
        routed_factorize!(c, 1:5, (2,))
        routed_solve!(c, 1:5)
        routed_factorize!(c, [3, 5])
        routed_solve!(c, 1:5)
        @test c.S.kernel_calls == 0 && c.S.cudss_calls == 2
    end

    @testset "the scaled solves of a KKT system" begin
        # the solver of the batch of a KKT system with a scaling: the routed solver factorizes the
        # scaled matrices, and the solves scale the columns as they copy them
        rng = MersenneTwister(4)
        P, n, B = grid9, size(grid9, 1), 8
        Vh = reduce(hcat, [routed_values(rng, P, b == 3) for b in 1:B])
        A = MadCore.BatchCSC(CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(P), CuMatrix(Vh))
        S = MadCore.create_kkt_linear_solver(
            MadCore.RoutedCholeskyBatchSolver, A, n; opt = routed_options(routed_threshold = 2, routed_patience = 0), kkt_scaler = MadCore.RuizScaler(),
        )
        @test S isa MadCore.ScaledShiftedSolver && S.inner isa Routed.RoutedCholeskyState
        rhs = randn(rng, n, B)
        for idx in (1:B, [3, 6])
            MadCore.factorize!(S, routed_mask(B, idx))
            @test [MadCore.is_factorized(S, b) for b in idx] == [b != 3 for b in idx]
            X = CuMatrix(rhs)
            MadCore.solve!(S, X, routed_mask(B, idx))
            x = Array(X)
            for b in 1:B
                L = SparseMatrixCSC{Float64, Int}(SparseMatrixCSC(n, n, SparseArrays.getcolptr(P), rowvals(P), Vh[:, b]))
                if b in idx && b != 3
                    @test norm(Symmetric(L, :L) * x[:, b] - rhs[:, b]) <= 1.0e-10 * norm(rhs[:, b])
                elseif !(b in idx)
                    @test x[:, b] == rhs[:, b]
                end
            end
        end
        @test S.inner.kernel_calls == 1 && S.inner.cudss_calls == 1
    end

    @testset "the rule of the threshold, and what the solver refuses" begin
        @test Routed.ROUTED_THRESHOLD == 4
        A = MadCore.BatchCSC(CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(grid9), CUDA.zeros(Float64, nnz(grid9), 3))
        new(opt) = MadCore.create_linear_solver(MadCore.RoutedCholeskyBatchSolver, A; opt)
        # a factorization that is neither Cholesky nor LDLᵀ (the LDLᵀ members: routed_signed_cuda.jl)
        @test_throws "cudss_algorithm" new(routed_options(cudss_algorithm = MadCore.LU))
        @test_throws "routed_threshold" new(routed_options(routed_threshold = -2))
        @test_throws "routed_patience" new(routed_options(routed_patience = -1))
        @test_throws "Float64" MadCore.create_linear_solver(
            MadCore.RoutedCholeskyBatchSolver, MadCore.BatchCSC(CUDA.CUSPARSE.CuSparseMatrixCSC{Float32, Cint}(grid9), CUDA.zeros(Float32, nnz(grid9), 3));
            opt = routed_options(),
        )
        # the marker: cuDSS for one matrix, the routed solver for the matrices of a batch
        @test MadCore.factorizes_batches(MadCore.RoutedCholeskyBatchSolver, routed_options())
        single = MadCore.create_linear_solver(MadCore.RoutedCholeskyBatchSolver, CUDA.CUSPARSE.CuSparseMatrixCSC{Float64, Cint}(grid9); opt = routed_options())
        @test single isa RoutedExt.CUDSSState
    end

    @testset "madnlp, $(nameof(preset))" for preset in (MadNLPCore.CondensedPreset, MadNLPCore.ShiftedPreset)
        # A batch of models on the device: the instances end as their single solves (cuDSS), with
        # every call of few members in cuDSS, with the default options, and with no call in cuDSS
        function chain(a)
            model = MadNLPCore.PrecompileChainModel(100, CUDA.zeros(Float64, 0); fixed = true)
            copyto!(model.meta.x0, 0.5 .+ a .* sin.(1:100))
            return model
        end
        models = [chain(a) for a in (0.0, 0.3, 0.45, -0.2, 0.1, -0.35, 0.25, -0.1, 0.4, 0.05)]
        options = (; preset, print_level = MadNLPCore.ERROR)
        singles = [madnlp(model; options...) for model in models]
        cases = (
            ("calls of up to 4 members in cuDSS", (; routed_threshold = 4, routed_patience = 0)), ("default options", (;)),
            ("the kernels alone", (; routed_threshold = 0)),
        )
        @testset "$name" for (name, routing) in cases
            solver = MadNLPCore.MadNLPSolver(models; linear_solver = MadCore.RoutedCholeskyBatchSolver, options..., routing...)
            results = MadNLPCore.solve!(solver)
            S = solver.kkt.linear_solver.wrapped.inner
            @test S isa Routed.RoutedCholeskyState && S.kernels.workspace.plan.signed == (preset == MadNLPCore.ShiftedPreset)
            for (single, result) in zip(singles, results)
                @test result.status == single.status
                @test abs(result.iter - single.iter) <= 3
                @test result.objective ≈ single.objective rtol = (result.iter == single.iter ? 1.0e-8 : 1.0e-6)
            end
            name == "the kernels alone" && @test S.cudss_calls == 0
            println(
                "   routed batch on the GPU, ", nameof(preset), ", ", name, ": iterations ", [x.iter for x in results], ", single solves ",
                [s.iter for s in singles], " | factorization calls: kernels ", S.kernel_calls, ", cuDSS ", S.cudss_calls,
            )
        end
    end
end
