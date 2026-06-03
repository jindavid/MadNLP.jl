# GPU backend for MadNLP's batched (uniform-batch) KKT solve. cuDSS 0.7 natively supports
# uniform batches: a CuSparseMatrixCSC whose nzVal has length nnz*nbatch over a single
# shared (colPtr,rowVal) pattern is processed as `nbatch` systems in one factorization /
# solve (ubatch). This makes the GPU batch linear solver a thin wrapper over the existing
# `CUDSSSolver`, plugging into the same `factorize_active!`/`solve_active!` interface the
# CPU `LoopedBatchLinearSolver` uses (see src/Batch/linear_solver.jl).

# Batched constructor: pack `nzvals_mat` (nnz × nbatch, device) into one CuSparseMatrixCSC
# sharing `aug_com`'s pattern; cuDSS infers nbatch = length(nzVal) ÷ length(rowVal).
# `aug_com` arrives as a host SparseMatrixCSC (coo_to_csc is CPU-only); its structure is
# moved to the device here, while `nzvals_mat` already lives on the GPU.
function CUDSSSolver(
    aug_com::SparseMatrixCSC{T, <:Integer},
    nzvals_mat::CuMatrix{T},
    n::Int;
    opt::CudssSolverOptions = CudssSolverOptions(),
) where {T}
    colPtr = CuVector{Cint}(aug_com.colptr)
    rowVal = CuVector{Cint}(aug_com.rowval)
    batch_csc = cuSPARSE.CuSparseMatrixCSC(colPtr, rowVal, vec(nzvals_mat), (n, n))
    return CUDSSSolver(batch_csc; opt = opt)
end

MadNLP.is_factorized(::CUDSSSolver) = true

function MadNLP.factorize_active!(s::CUDSSSolver, factor_view::MadNLP.BatchView)
    na = MadNLP.local_batch_size(factor_view)
    CUDSS.cudss_set(s.inner, "ubatch_size", na)
    MadNLP.factorize!(s)
    return s
end

function MadNLP.solve_active!(s::CUDSSSolver{T}, rhs::CuMatrix{T}, active::MadNLP.BatchView) where {T}
    na = MadNLP.local_batch_size(active)
    na == 0 && return rhs
    n = size(rhs, 1)
    CUDSS.cudss_set(s.inner, "ubatch_size", na)
    # Active columns are compacted to the front of `rhs`; solve the leading n*na block.
    xb = reshape(view(rhs, :, 1:na), n * na)
    MadNLP.solve_linear_system!(s, xb)
    return rhs
end

# --- GPU-offload batch linear solver -----------------------------------------------
# Keeps the batched KKT system (and all the IPM control logic) on the CPU, but offloads
# the factorization + triangular solve of the whole batch to cuDSS on the GPU. Plugs into
# the same factorize_active!/solve_active! interface as LoopedBatchLinearSolver, so
# `madnlp_batch(bnlp; uniformbatch_linear_solver = CuDSSOffloadBatchSolver)` runs the
# Newton solves on the GPU each iteration (upload values, ubatch factor+solve, download).
mutable struct CuDSSOffloadBatchSolver{T, INNER} <: MadNLP.AbstractLinearSolver{T}
    host_nzvals::Matrix{T}     # aliases bkkt.aug_com_nzvals (CPU, updated by build_kkt!)
    inner::INNER               # CUDSSSolver over a device batched CSC
    d_nzvals::CuMatrix{T}      # device nz buffer (aliased by inner.tril.nzVal)
    d_rhs::CuMatrix{T}         # device rhs buffer (n × bs)
    n::Int
end

MadNLP.default_options(::Type{CuDSSOffloadBatchSolver}) = CudssSolverOptions()

function CuDSSOffloadBatchSolver(
    aug_com::SparseMatrixCSC{T, <:Integer},
    nzvals_mat::Matrix{T},
    n::Int;
    opt::CudssSolverOptions = CudssSolverOptions(),
) where {T}
    bs = size(nzvals_mat, 2)
    d_nzvals = CuMatrix{T}(nzvals_mat)
    inner = CUDSSSolver(aug_com, d_nzvals, n; opt = opt)
    d_rhs = CuMatrix{T}(undef, n, bs)
    return CuDSSOffloadBatchSolver{T, typeof(inner)}(nzvals_mat, inner, d_nzvals, d_rhs, n)
end

MadNLP.is_factorized(::CuDSSOffloadBatchSolver) = true

function MadNLP.factorize_active!(s::CuDSSOffloadBatchSolver, factor_view::MadNLP.BatchView)
    # Upload only the active (front-compacted) leading na columns via a bulk linear copy
    # (column-major ⇒ leading na columns are the first na·nnz elements; avoids scalar
    # SubArray copies and shrinks the transfer as instances drop out of the active set).
    na = MadNLP.local_batch_size(factor_view)
    nnz = size(s.host_nzvals, 1)
    copyto!(s.d_nzvals, 1, s.host_nzvals, 1, na * nnz)
    MadNLP.factorize_active!(s.inner, factor_view)
    return s
end

function MadNLP.solve_active!(s::CuDSSOffloadBatchSolver{T}, rhs::AbstractMatrix{T}, active::MadNLP.BatchView) where {T}
    na = MadNLP.local_batch_size(active)
    na == 0 && return rhs
    n = size(rhs, 1)
    copyto!(s.d_rhs, 1, rhs, 1, na * n)             # H2D, active block only
    MadNLP.solve_active!(s.inner, s.d_rhs, active)
    copyto!(rhs, 1, s.d_rhs, 1, na * n)             # D2H, active block only
    return rhs
end
