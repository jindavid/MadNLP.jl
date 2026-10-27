######################################################
##### CUDA stubs for SparseCondensedKKTSystem    #####
##### (functions requiring concrete CUSPARSE types) ##
######################################################

const _DET_TRANSFER_CACHE = IdDict{Any, Any}()

# Deterministic grouped transfer (CUDSS_DET_TRANSFER=true): one work-item per
# CSC target sums its COO sources sequentially — bit-identical across runs,
# unlike the atomic scatter whose rounding order varies (enough to flip
# borderline IPM runs).
function _det_transfer_groups(map)
    get!(_DET_TRANSFER_CACHE, map) do
        mh = Array(map)
        ord = sortperm(mh)
        pairs = Vector{Tuple{Int32, Int32}}(undef, length(mh))
        ptrptr = Int64[1]
        prev = zero(eltype(mh))
        for (pos, k) in enumerate(ord)
            pairs[pos] = (Int32(mh[k]), Int32(k))
            if pos > 1 && mh[k] != prev
                push!(ptrptr, pos)
            end
            prev = mh[k]
        end
        push!(ptrptr, length(mh) + 1)
        (CuVector{Tuple{Int32, Int32}}(pairs), CuVector{Int64}(ptrptr))
    end
end

function MadNLP.transfer!(
        dest::cuSPARSE.CuSparseMatrixCSC,
        src::MadNLP.SparseMatrixCOO,
        map,
    )
    fill!(dest.nzVal, zero(eltype(dest.nzVal)))
    if !isempty(map)
        backend = get_backend(dest.nzVal)
        if get(ENV, "CUDSS_DET_TRANSFER", "false") == "true"
            ptr, ptrptr = _det_transfer_groups(map)
            MadNLPGPU._transfer_to_csc_kernel!(backend)(
                dest.nzVal,
                ptr,
                ptrptr,
                src.V;
                ndrange = length(ptrptr) - 1,
            )
        else
            MadNLPGPU._transfer_to_csc_atomic_kernel!(backend)(
                dest.nzVal,
                map,
                src.V;
                ndrange = length(map),
            )
        end
    end
    return dest
end

MadNLP.nzval(H::cuSPARSE.CuSparseMatrixCSC) = H.nzVal

function MadNLP._get_sparse_csc(dims, colptr::CuVector, rowval, nzval)
    return cuSPARSE.CuSparseMatrixCSC(colptr, rowval, nzval, dims)
end

function MadNLP._sym_length(Jt::cuSPARSE.CuSparseMatrixCSC)
    return mapreduce(
        (x, y) -> begin
            z = x - y
            div(z^2 + z, 2)
        end,
        +,
        @view(Jt.colPtr[2:end]),
        @view(Jt.colPtr[1:(end - 1)])
    )
end

function MadNLP.get_tril_to_full(csc::cuSPARSE.CuSparseMatrixCSC{Tv, Ti}) where {Tv, Ti}
    cscind = MadNLP.SparseMatrixCSC{Int, Ti}(
        Symmetric(
            MadNLP.SparseMatrixCSC{Int, Ti}(
                size(csc)...,
                Array(csc.colPtr),
                Array(csc.rowVal),
                collect(1:MadNLP.nnz(csc)),
            ),
            :L,
        ),
    )
    return cuSPARSE.CuSparseMatrixCSC{Tv, Ti}(
            CuArray(cscind.colptr),
            CuArray(cscind.rowval),
            CuVector{Tv}(undef, MadNLP.nnz(cscind)),
            size(csc),
        ),
        view(csc.nzVal, CuArray(cscind.nzval))
end



# ---------------------------------------------------------------------------
# GPU-correct symmetric SpMV for SparseKKTSystem.
#
# CUSPARSE has no symmetric SpMV: mul!(y, Symmetric(A::CuSparseMatrixCSC, :L),
# x) SILENTLY multiplies by the lower triangle only (verified: result matches
# tril(A)*x to machine precision). MadNLP's residual operator mul!(w, kkt, x)
# for SparseKKTSystem uses exactly that call, so on GPU the Richardson
# residual was computed with half the Hessian and refinement diverged.
# Compute y = A_sym*x as tril*x + tril'*x - diag.*x instead.
const _KKT_DIAG_IDX_CACHE = IdDict{Any, Any}()

function _diag_gather_index(A::cuSPARSE.CuSparseMatrixCSC)
    get!(_KKT_DIAG_IDX_CACHE, A) do
        colptr = Array(A.colPtr)
        rowval = Array(A.rowVal)
        n = size(A, 2)
        idx = zeros(Int, n)
        for c in 1:n
            for k in colptr[c]:(colptr[c + 1] - 1)
                if rowval[k] == c
                    idx[c] = k
                    break
                end
            end
        end
        # columns without an explicit diagonal (e.g. slacks in hess_com)
        # contribute zero; keep only present entries
        cols = findall(!iszero, idx)
        (CuVector{Int}(idx[cols]), CuVector{Int}(cols),
            CUDACore.CuVector{eltype(A.nzVal)}(undef, n))
    end
end

function _sym_tril_mul!(y, A::cuSPARSE.CuSparseMatrixCSC, x, alpha, beta)
    T = eltype(y)
    idx, cols, d = _diag_gather_index(A)
    fill!(d, zero(T))
    view(d, cols) .= view(A.nzVal, idx)
    LinearAlgebra.mul!(y, A, x, alpha, beta)
    LinearAlgebra.mul!(y, adjoint(A), x, alpha, one(T))
    y .-= alpha .* d .* x
    return y
end

function LinearAlgebra.mul!(
        w::MadNLP.AbstractKKTVector{T},
        kkt::MadNLP.SparseKKTSystem{T, VT, MT, QN},
        x::MadNLP.AbstractKKTVector,
        alpha = one(T),
        beta = zero(T),
    ) where {T, VT <: CuVector{T}, MT <: cuSPARSE.CuSparseMatrixCSC{T}, QN <: MadNLP.ExactHessian}
    _sym_tril_mul!(MadNLP.primal(w), kkt.hess_com, MadNLP.primal(x), alpha, beta)
    LinearAlgebra.mul!(MadNLP.primal(w), adjoint(kkt.jac_com), MadNLP.dual(x), alpha, one(T))
    LinearAlgebra.mul!(MadNLP.dual(w), kkt.jac_com, MadNLP.primal(x), alpha, beta)
    MadNLP._kktmul!(
        w, x, kkt.reg, kkt.du_diag, kkt.l_lower, kkt.u_lower,
        kkt.l_diag, kkt.u_diag, alpha, beta,
    )
    return w
end


# InertiaFree curvature test needs the symmetric Hessian block product; the
# generic GPU method in gpu_sparse.jl only covers SparseCondensedKKTSystem
# (it relies on kkt.ext diag maps). Use the tril-corrected symmetric SpMV.
function MadNLP.mul_hess_blk!(
        wx,
        kkt::MadNLP.SparseKKTSystem{T, VT, MT, QN},
        t,
    ) where {T, VT <: CuVector{T}, MT <: cuSPARSE.CuSparseMatrixCSC{T}, QN <: MadNLP.ExactHessian}
    n = size(kkt.hess_com, 1)
    _sym_tril_mul!(@view(wx[1:n]), kkt.hess_com, @view(t[1:n]), one(T), zero(T))
    fill!(@view(wx[(n + 1):end]), 0)
    wx .+= t .* kkt.pr_diag
    return
end

# Feed the barrier parameter to the cuDSS floor schedule (set every time
# MadNLP rebuilds the augmented diagonal).
function MadNLP.stash_mu!(
        kkt::MadNLP.SparseKKTSystem{T, VT},
        mu,
    ) where {T, VT <: CuVector{T}}
    MadNLPGPUCUDAExt._CUDSS_MU[] = Float64(mu)
    MadNLPGPUCUDAExt._CUDSS_NVAR[] = length(kkt.pr_diag)
    return
end

function MadNLP.stash_alpha!(
        kkt::MadNLP.SparseKKTSystem{T, VT},
        alpha,
    ) where {T, VT <: CuVector{T}}
    MadNLPGPUCUDAExt._cudss_alpha_feedback!(Float64(alpha))
    return
end
