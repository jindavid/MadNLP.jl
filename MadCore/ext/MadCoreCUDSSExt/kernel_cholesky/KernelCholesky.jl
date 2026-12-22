# The kernel Cholesky: batch linear solvers for NVIDIA GPUs whose factorization and triangular
# solves are CUDA kernels written in Julia, for the matrices of one sparsity pattern of the
# instances of a batch (a `MadCore.BatchCSC`): positive definite matrices by Cholesky (the
# condensed KKT systems of CondensedPreset), indefinite ones by a signed Cholesky factorization
# (the augmented KKT systems of ShiftedPreset). Ported from the prototype BatchMadNLP through
# the batch stack; self-contained in this directory:
#   plan.jl           the symbolic analysis on the host (CHOLMOD), once per sparsity pattern
#   layout.jl         the layout of the interleaved factors, on the host
#   interleaved.jl    the device workspace, the kernels of the factorization and of the solves
#   shared_factor.jl  the factorization of a few matrices whose factor fits shared memory
#   split_factor.jl   the factorization of a few matrices with large factors, several blocks each
#   signed.jl         the signed factorization L S Lᵀ of indefinite matrices (LDLᵀ members)
#   split_walk.jl     the factorizations and the solves of large matrices, several blocks each
#   batch_solver.jl   the linear solver of a batch by the kernels alone (KernelCholeskyState)
#   routed.jl         the kernels for the calls of many members and cuDSS for those of few
#                     (MadCore.RoutedCholeskyBatchSolver, RoutedCholeskyState)
# It uses the options (CudssSolverOptions) and the solver of one matrix (CUDSSState) of cudss.jl.
module KernelCholesky

import SparseArrays: sparse, nnz, nonzeros, nzrange

import ..LinearAlgebra: Symmetric, cholesky
import ..MadCore
using ..CUDACore
import ..cuSPARSE
import ..CUDSS
import ..CudssSolverOptions, ..CUDSSState

const CUDA = CUDACore

include("plan.jl")
include("layout.jl")
include("interleaved.jl")
include("shared_factor.jl")
include("split_factor.jl")
include("signed.jl")
include("split_walk.jl")
include("batch_solver.jl")
include("routed.jl")

end
