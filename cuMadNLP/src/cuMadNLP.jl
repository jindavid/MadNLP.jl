"""
    cuMadNLP

Entry point of MadNLP on NVIDIA GPUs. Loads MadNLPCore with the GPU KKT systems of
MadCore's GPU extensions and the cuSOLVER and cuDSS linear solvers. Models on `CuVector` are
solved by default with the augmented KKT system and cuDSS, after Ruiz scaling and a dual
shift of the factorized matrix, with GMRES refinement, the quality-function barrier rule and
slack reset: the default preset, [`ShiftedPreset`](@ref).
"""
module cuMadNLP

import MadCore, MadNLPCore
import CUDACore, CUDSS, cuBLAS, cuSOLVER, cuSPARSE
using CUDACore: CuVector, CUDABackend
import PrecompileTools

using MadNLPCore
for name in names(MadNLPCore)
    name === :MadNLPCore && continue
    @eval export $name
end
using MadCore: LapackCUDASolver, CUDSSSolver, RoutedCholeskyBatchSolver
export LapackCUDASolver, CUDSSSolver, RoutedCholeskyBatchSolver, CUDABackend

include("precompile.jl")

end # module
