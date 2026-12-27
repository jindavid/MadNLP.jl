module MadCoreGPUExt

import LinearAlgebra
import SparseArrays: SparseMatrixCSC, nonzeros, nnz, getcolptr, rowvals
import LinearAlgebra: Symmetric, mul!, norm, dot

# GPU abstractions
import Adapt
import Adapt: adapt
import KernelAbstractions
import GPUArraysCore: AbstractGPUVector, AbstractGPUMatrix, AbstractGPUArray, @allowscalar
import GPUArrays: AbstractGPUSparseMatrixCSC
# Kernels
import KernelAbstractions: @kernel, @index, @Const, get_backend, @localmem, @synchronize

import MadCore: NLPModels
import MadCore
import MadCore:
    @kwdef, MadNLPLogger, @debug, @warn, @error,
    AbstractOptions, AbstractLinearSolver, AbstractNLPModel, set_options!,
    SymbolicException, FactorizationException, SolveException, InertiaException,
    introduce, factorize!, solve!, improve!, is_inertia, inertia, tril_to_full!,
    LapackOptions, input_type, is_supported, default_options,
    setup_cholesky!, setup_lu!, setup_qr!, setup_evd!, setup_bunchkaufman!,
    factorize_cholesky!, factorize_lu!, factorize_qr!, factorize_evd!, factorize_bunchkaufman!,
    solve_cholesky!, solve_lu!, solve_qr!, solve_evd!, solve_bunchkaufman!
import MadCore:
    get_inf_du, get_inf_compl, get_min_complementarity, get_average_complementarity,
    get_alpha_max, get_alpha_z, get_sd, get_sc, get_theta, get_barrier_term, get_varphi, get_varphi_d, get_rel_search_norm,
    get_convergence_values, get_line_search_values, get_trial_values, get_quality_steps, get_quality_compl,
    get_unscaled_values, _norms_inf, SubVector, count_lu_bounds,
    _rows, column, colmap, column_reductions, ColumnReductions, foreach_column, @masked

const AbstractGPUVectorOrSubVector{T, VT <: AbstractGPUVector{T}} = Union{AbstractGPUVector{T}, SubVector{T, VT}}

include("KKT/kernels_dense.jl")
include("KKT/kernels_sparse.jl")
include("KKT/kernels_qn.jl")
include("utils.jl")
include("batch.jl")
include("KKT/gpu_dense.jl")
include("KKT/gpu_sparse.jl")
include("KKT/gpu_qn.jl")
include("IPM/utils.jl")
include("IPM/kernels.jl")
include("scaling.jl")
include("gmres.jl")

# Fallback that fires when a GPU array reaches sparse-matrix construction but no
# backend extension is active. The real overrides (CuSparseMatrixCSC /
# ROCSparseMatrixCSC) are strictly more specific and win once their extension
# loads; without them the call would otherwise hit the generic CPU
# `SparseMatrixCSC` constructor and fail with a cryptic MethodError.
function MadCore._get_sparse_csc(dims, colptr::AbstractGPUVector, rowval, nzval)
    error(
        "MadCore: cannot build a GPU sparse KKT system because the GPU backend " *
            "extension is not loaded. Load the GPU package (CUDA, AMDGPU, oneAPI or Metal) before " *
            "solving a model with GPU arrays.",
    )
end

end # module
