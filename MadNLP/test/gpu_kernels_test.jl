# The kernels that MadCore's GPU extension adds for the batched stages, run on `Array`s with the
# CPU backend of KernelAbstractions, against the methods for `Array`s that the batched stages
# use on the CPU (and that the tests of the batched stages compare with the single solves).
import GPUArrays # loads, with its dependencies, the GPU extension of MadCore
using Random: MersenneTwister

@testset "Batched kernels of the GPU extension" begin
    ext = Base.get_extension(MadNLP.MadCore, :MadCoreGPUExt)
    @test ext !== nothing
    rng = MersenneTwister(2)
    B = 5
    mask = reshape([true, true, false, true, false], 1, B)
    # the transfer of the COO values to the CSC nonzeros, with entries to add up
    I, J = rand(rng, 1:60, 500), rand(rng, 1:50, 500)
    coo = MadNLP.SparseMatrixCOO(60, 50, Int32.(I), Int32.(J), zeros(500))
    csc, csc_map = MadNLP.coo_to_csc(coo)
    @test length(csc.nzval) < 500
    values = randn(rng, 520, B)
    V = view(values, 11:510, :) # a part of a matrix, as the values of the KKT systems
    NZ, NZ_kernel = fill(NaN, length(csc.nzval), B), fill(NaN, length(csc.nzval), B)
    MadNLP.batch_coo_to_csc_values!(NZ, V, csc_map, mask)
    ext._batch_coo_to_csc_values!(NZ_kernel, V, csc_map, mask)
    @test isequal(NZ_kernel, NZ)
    @test all(isnan, NZ[:, 3]) && !any(isnan, NZ[:, 4])
    # the products with a sparse matrix and with its adjoint; the rows of the result beyond
    # those of the matrix, and the columns of the instances that are masked, are left
    for (A, n) in ((csc, 50), (csc', 60))
        rows = MadNLP.sparse_rows(A)
        X = randn(rng, n, B)
        Y, Y_kernel = fill(NaN, size(A, 1) + 3, B), fill(NaN, size(A, 1) + 3, B)
        MadNLP.batch_mul!(Y, rows, NZ, X, mask)
        ext._batch_mul!(Y_kernel, rows, NZ, X, mask)
        @test isequal(Y_kernel, Y)
        @test all(isnan, Y[:, 5]) && all(isnan, Y[(end - 2):end, 1]) && !any(isnan, Y[1:(end - 3), 1])
    end
end
