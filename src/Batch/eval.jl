# Batched evaluation glue: unpack the solver's primal/dual vectors into the model's
# variable space and call the batched `NLPModels` evaluators, applying per-instance
# objective/constraint/jacobian scaling. Columns are batch instances throughout.
# Ported from MadIPM.jl `src/batch/madnlp/nlpmodels.jl` (`_eval_*` + unpack helpers).
#
# Fixed variables: methods that differ between "no fixed vars" and `MakeParameter` dispatch
# on DISJOINT handler types — `NoFixBatchCallback` (no-fixed) vs the `FH<:MakeParameter`
# variant — to avoid a Julia method-specificity pitfall where a constrained-parameter
# method is not preferred over the unconstrained `UniformBatchCallback` one.
const NoFixBatchCallback = UniformBatchCallback{T,VT,MT,VI,BM,NoFixedVariables,EH} where {T,VT,MT,VI,BM,EH}

function _update_x!(bcb::NoFixBatchCallback, x)
    return x
end

function _update_x!(
    bcb::UniformBatchCallback{T,VT,MT,VI,BM,FH,EH}, x,
) where {T,VT,MT,VI,BM,FH<:MakeParameter,EH}
    fh = bcb.fixed_handler
    nvar_nlp = bcb.nlp.meta.nvar
    bs = bcb.batch_size
    BX = reshape(fh.x_full, nvar_nlp, bs)
    view(BX, fh.fixed, :) .= view(bcb.nlp.meta.lvar, fh.fixed, :)
    view(BX, fh.free, :) .= x
    return BX
end

unpack_x!(X_full::AbstractMatrix, bcb::NoFixBatchCallback, x::BatchPrimalVector) =
    (X_full .= variable(x); X_full)

function unpack_x!(
    X_full::AbstractMatrix, bcb::UniformBatchCallback{T,VT,MT,VI,BM,FH,EH}, x::BatchPrimalVector,
) where {T,VT,MT,VI,BM,FH<:MakeParameter,EH}
    fh = bcb.fixed_handler
    X_full[fh.free, :] .= variable(x)
    X_full[fh.fixed, :] .= view(bcb.nlp.meta.lvar, fh.fixed, :)
    X_full
end

unpack_z!(Z_full::AbstractMatrix, bcb::NoFixBatchCallback, z_free) =
    (Z_full .= z_free ./ bcb.obj_scale; Z_full)

function unpack_z!(
    Z_full::AbstractMatrix, bcb::UniformBatchCallback{T,VT,MT,VI,BM,FH,EH}, z_free,
) where {T,VT,MT,VI,BM,FH<:MakeParameter,EH}
    fill!(Z_full, zero(T))
    Z_full[bcb.fixed_handler.free, :] .= z_free ./ bcb.obj_scale
    Z_full
end

get_x0(bcb::NoFixBatchCallback) = bcb.nlp.meta.x0
get_x0(bcb::UniformBatchCallback{T,VT,MT,VI,BM,FH,EH}) where {T,VT,MT,VI,BM,FH<:MakeParameter,EH} =
    view(bcb.nlp.meta.x0, bcb.fixed_handler.free, :)

get_y0(bcb::UniformBatchCallback) = bcb.nlp.meta.y0

get_lvar(bcb::NoFixBatchCallback) = bcb.nlp.meta.lvar
get_lvar(bcb::UniformBatchCallback{T,VT,MT,VI,BM,FH,EH}) where {T,VT,MT,VI,BM,FH<:MakeParameter,EH} =
    view(bcb.nlp.meta.lvar, bcb.fixed_handler.free, :)

get_uvar(bcb::NoFixBatchCallback) = bcb.nlp.meta.uvar
get_uvar(bcb::UniformBatchCallback{T,VT,MT,VI,BM,FH,EH}) where {T,VT,MT,VI,BM,FH<:MakeParameter,EH} =
    view(bcb.nlp.meta.uvar, bcb.fixed_handler.free, :)

get_lcon(bcb::UniformBatchCallback) = bcb.nlp.meta.lcon
get_ucon(bcb::UniformBatchCallback) = bcb.nlp.meta.ucon

unpack_y!(y_full, bcb::UniformBatchCallback, y) =
    (@. y_full = y * bcb.con_scale * bcb.obj_sign / bcb.obj_scale; y_full)

function unpack_obj!(dst, bcb::UniformBatchCallback, obj_val)
    dst_mat = reshape(dst, 1, length(dst))
    @. dst_mat = bcb.obj_sign * obj_val / bcb.obj_scale
    dst
end

function unpack_cons!(c_full, bcb::UniformBatchCallback, c, rhs, ind_ineq, slack)
    c_full .= c ./ bcb.con_scale .+ rhs
    if length(ind_ineq) > 0
        view(c_full, ind_ineq, :) .+= slack
    end
    c_full
end

function _eval_f_wrapper(bcb::UniformBatchCallback, bx::AbstractMatrix, bf::AbstractVector)
    NLPModels.obj!(bcb.nlp, bx, bf)
    bf .*= vec(bcb.obj_scale)
    return bf
end

function _eval_cons_wrapper!(bcb::UniformBatchCallback, bx::AbstractMatrix, bc_mat::AbstractMatrix)
    NLPModels.cons!(bcb.nlp, bx, bc_mat)
    bc_mat .*= bcb.con_scale
    return bc_mat
end

function _eval_grad_f_wrapper!(bcb::NoFixBatchCallback, bx::AbstractMatrix, bg::AbstractMatrix)
    NLPModels.grad!(bcb.nlp, bx, bg)
    bg .*= bcb.obj_scale
    return bg
end

function _eval_grad_f_wrapper!(
    bcb::UniformBatchCallback{T,VT,MT,VI,BM,FH,EH}, bx::AbstractMatrix, bg::AbstractMatrix,
) where {T,VT,MT,VI,BM,FH<:MakeParameter,EH}
    fh = bcb.fixed_handler
    nvar_nlp = bcb.nlp.meta.nvar
    bs = bcb.batch_size
    GF = reshape(fh.g_full, nvar_nlp, bs)
    NLPModels.grad!(bcb.nlp, bx, GF)
    view(bg, 1:bcb.nvar, :) .= view(GF, fh.free, :) .* bcb.obj_scale
    return bg
end

function _eval_jac_wrapper!(bcb::NoFixBatchCallback, bx::AbstractMatrix, jac_buffer::AbstractMatrix)
    NLPModels.jac_coord!(bcb.nlp, bx, jac_buffer)
    jac_buffer .*= bcb.jac_scale
    return jac_buffer
end

function _eval_jac_wrapper!(
    bcb::UniformBatchCallback{T,VT,MT,VI,BM,FH,EH}, bx::AbstractMatrix, jac_buffer::AbstractMatrix,
) where {T,VT,MT,VI,BM,FH<:MakeParameter,EH}
    NLPModels.jac_coord!(bcb.nlp, bx, jac_buffer)
    jac_free = view(jac_buffer, bcb.fixed_handler.ind_jac_free, :)
    jac_free .*= bcb.jac_scale
    return jac_free
end

function _eval_lag_hess_wrapper!(
    bcb::NoFixBatchCallback,
    bx::AbstractMatrix,
    y_mat::AbstractMatrix,
    bv::AbstractMatrix,
    hess::AbstractMatrix;
    obj_weight::AbstractVector = vec(bcb.obj_scale),
)
    bv .= y_mat .* bcb.con_scale
    NLPModels.hess_coord!(bcb.nlp, bx, bv, obj_weight, hess)
    return hess
end

function _eval_lag_hess_wrapper!(
    bcb::UniformBatchCallback{T,VT,MT,VI,BM,FH,EH},
    bx::AbstractMatrix,
    y_mat::AbstractMatrix,
    bv::AbstractMatrix,
    hess::AbstractMatrix;
    obj_weight::AbstractVector = vec(bcb.obj_scale),
) where {T,VT,MT,VI,BM,FH<:MakeParameter,EH}
    bv .= y_mat .* bcb.con_scale
    NLPModels.hess_coord!(bcb.nlp, bx, bv, obj_weight, bcb.hess_buffer)
    hess .= view(bcb.hess_buffer, bcb.fixed_handler.ind_hess_free, :)
    return hess
end
