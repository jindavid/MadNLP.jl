module MadNLPCoreGPUExt

import MadNLPCore
import MadCore: SubVector, SDSSolver, BatchMatrix, ColumnReductions, column, colmap, column_reductions
import LinearAlgebra: norm
import GPUArraysCore: AbstractGPUVector, AbstractGPUMatrix, AbstractGPUArray

const AbstractGPUVectorOrSubVector{T, VT <: AbstractGPUVector{T}} = Union{AbstractGPUVector{T}, SubVector{T, VT}}
# As in MadCoreGPUExt: the arrays of a batch of several instances, and the columns that a kernel
# reduces, those of a batch of any size and the vector of one instance
const GPUBatch{T} = BatchMatrix{T, <:Union{AbstractGPUMatrix{T}, SubArray{T, 2, <:AbstractGPUArray{T}}}}
const GPUColumns{T} = Union{GPUBatch{T}, BatchMatrix{T, <:AbstractGPUVectorOrSubVector{T}}, AbstractGPUVectorOrSubVector{T}}
import MadNLPCore: get_obj_val_R, get_theta_R, get_inf_pr_R, get_inf_du_R, get_inf_compl_R,
    get_alpha_max_R, get_alpha_z_R, get_varphi_R, get_F, get_varphi_d_R,
    get_theta, get_varphi, _get_varphi, get_varphi_d, get_rel_search_norm,
    _quality_compl_lb, _quality_compl_ub

include("line_search.jl")
include("restoration.jl")
include("options.jl")

end # module
