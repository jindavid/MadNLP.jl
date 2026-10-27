MadNLP.@kwdef mutable struct CudssSolverOptions <: MadNLP.AbstractOptions
    # Use LDLᵀ by default in CUDSS as Cholesky can lead to undefined behavior.
    cudss_algorithm::MadNLP.LinearFactorization = MadNLP.LDL
    cudss_ordering::ORDERING = DEFAULT_ORDERING
    cudss_perm::Vector{Cint} = Cint[]
    cudss_ir::Int = 0
    cudss_ir_tol::Float64 = 1.0e-8  # currently ignored by cuDSS
    cudss_pivot_threshold::Float64 = 0.0
    cudss_pivot_epsilon::Float64 = 0.0
    cudss_matching_alg::String = "default"
    cudss_reordering_alg::String = "default"
    cudss_factorization_alg::String = "default"
    cudss_solve_alg::String = "default"
    cudss_matching::Bool = false
    cudss_pivoting::Bool = true
    cudss_hybrid_execute::Bool = false
    cudss_hybrid_memory::Bool = false
    cudss_hybrid_memory_limit::Int = 0
    cudss_superpanels::Bool = true
    cudss_schur::Bool = false
    cudss_deterministic::Bool = false
    cudss_device_indices::Vector{Cint} = Cint[]
    cudss_asynchronous::Bool = true
end

function set_cudss_options!(solver::CUDSS.CudssSolver, opt::CudssSolverOptions)
    if opt.cudss_ir > 0
        CUDSS.cudss_set(solver, "ir_n_steps", opt.cudss_ir)
        CUDSS.cudss_set(solver, "ir_tol", opt.cudss_ir_tol)
    end
    if opt.cudss_hybrid_memory
        CUDSS.cudss_set(solver, "hybrid_memory_mode", 1)
        if opt.cudss_hybrid_memory_limit > 0
            CUDSS.cudss_set(solver, "hybrid_device_memory_limit", opt.cudss_hybrid_memory_limit)
        end
    end
    if opt.cudss_hybrid_execute
        CUDSS.cudss_set(solver, "hybrid_execute_mode", 1)
    end
    if !opt.cudss_pivoting
        CUDSS.cudss_set(solver, "pivot_type", 'N')
    end
    if opt.cudss_pivot_epsilon > 0.0
        CUDSS.cudss_set(solver, "pivot_epsilon", opt.cudss_pivot_epsilon)
    end
    if opt.cudss_pivot_threshold > 0.0
        CUDSS.cudss_set(solver, "pivot_threshold", opt.cudss_pivot_threshold)
    end
    if opt.cudss_matching
        if pkgversion(CUDSS) < v"0.8"
            CUDSS.cudss_set(solver, "use_matching", 1)
            if opt.cudss_matching_alg != "default"
                CUDSS.cudss_set(solver, "matching_alg", opt.cudss_matching_alg)
            end
        else
            # cuDSS 0.8 dropped "use_matching": matching is enabled by selecting a
            # matching algorithm ("default" disables it), so fall back to "algo1".
            matching_alg = opt.cudss_matching_alg == "default" ? "algo1" : opt.cudss_matching_alg
            CUDSS.cudss_set(solver, "matching_alg", matching_alg)
        end
    end
    if opt.cudss_reordering_alg != "default"
        CUDSS.cudss_set(solver, "reordering_alg", opt.cudss_reordering_alg)
    end
    if opt.cudss_factorization_alg != "default"
        CUDSS.cudss_set(solver, "factorization_alg", opt.cudss_factorization_alg)
    end
    if opt.cudss_solve_alg != "default"
        CUDSS.cudss_set(solver, "solve_alg", opt.cudss_solve_alg)
    end
    if !opt.cudss_superpanels
        CUDSS.cudss_set(solver, "use_superpanels", 0)
    end
    if opt.cudss_schur
        CUDSS.cudss_set(solver, "schur_mode", 1)
    end
    if opt.cudss_deterministic
        CUDSS.cudss_set(solver, "deterministic_mode", 1)
    end
    return if !isempty(opt.cudss_device_indices)
        cudss_device_count = length(opt.cudss_device_indices)
        CUDSS.cudss_set(solver, "device_count", cudss_device_count)
        CUDSS.cudss_set(solver, "device_indices", opt.cudss_device_indices)
    end
end

mutable struct CUDSSSolver{T, V} <: MadNLP.AbstractLinearSolver{T}
    inner::CUDSS.CudssSolver{T}
    tril::cuSPARSE.CuSparseMatrixCSC{T, Cint}
    x_gpu::CUDSS.CudssMatrix{T}
    b_gpu::CUDSS.CudssMatrix{T}
    buffer::V
    scale_d::Any            # Ruiz scaling vector of the factored copy, or nothing

    opt::CudssSolverOptions
    logger::MadNLP.MadNLPLogger
end

function CUDSSSolver(
        csc::cuSPARSE.CuSparseMatrixCSC{T, Cint};
        opt = CudssSolverOptions(),
        logger = MadNLP.MadNLPLogger(),
    ) where {T}
    n, m = size(csc)
    @assert n == m

    view = 'U'
    structure = 'G'
    # We need view = 'F' for the sparse LU decomposition
    (opt.cudss_algorithm == MadNLP.LU) && error(logger, "The sparse LU of cuDSS is not supported.")
    (opt.cudss_algorithm == MadNLP.CHOLESKY) && (structure = "SPD")
    (opt.cudss_algorithm == MadNLP.LDL) && (structure = "S")

    solver = CUDSS.CudssSolver(csc.colPtr, csc.rowVal, csc.nzVal, structure, view)
    set_cudss_options!(solver, opt)

    if opt.cudss_ordering != DEFAULT_ORDERING
        if opt.cudss_ordering == METIS_ORDERING
            A = SparseMatrixCSC(csc)
            A = A + A' - LinearAlgebra.Diagonal(A)
            G = Metis.graph(A, check_hermitian = false)
            opt.cudss_perm, _ = Metis.permutation(G)
        elseif opt.cudss_ordering == AMD_ORDERING
            A = SparseMatrixCSC(csc)
            opt.cudss_perm = AMD.amd(A)
        elseif opt.cudss_ordering == SYMAMD_ORDERING
            A = SparseMatrixCSC(csc)
            opt.cudss_perm = AMD.symamd(A)
        elseif opt.cudss_ordering == COLAMD_ORDERING
            A = SparseMatrixCSC(csc)
            opt.cudss_perm = AMD.colamd(A)
        elseif opt.cudss_ordering == USER_ORDERING
            (!isempty(opt.cudss_perm) && isperm(opt.cudss_perm)) || error(logger, "The vector opt.cudss_perm is not a valid permutation.")
        else
            error(logger, "The ordering $(opt.cudss_ordering) is not supported.")
        end
        CUDSS.cudss_set(solver, "user_perm", opt.cudss_perm)
    end

    # Check if we want to use the batch solver for matrices with a common sparsity pattern
    nbatch = solver.matrix.nbatch
    if nbatch > 1
        CUDSS.cudss_set(solver, "ubatch_size", nbatch)
    end

    # The phase "analysis" is "reordering" combined with "symbolic_factorization"
    x_gpu = CUDSS.CudssMatrix(T, n; nbatch = nbatch)
    b_gpu = CUDSS.CudssMatrix(T, n; nbatch = nbatch)
    CUDSS.cudss("analysis", solver, x_gpu, b_gpu, asynchronous = opt.cudss_asynchronous)

    # Allocate additional buffer for iterative refinement
    # Always allocate it to support dynamic updates to opt.cudss_ir
    buffer = CuVector{T}(undef, n * nbatch)

    return CUDSSSolver(
        solver, csc,
        x_gpu, b_gpu, buffer, nothing,
        opt, logger,
    )
end

# Factor-only SQD-style diagonal floors (CUDSS_DIAG_FLOOR=delta): cuDSS LDL
# without pivoting cannot factor matrices with (near-)zero diagonal entries —
# classic augmented KKT systems have many (zero (2,2) block, free variables).
# Pushing tiny diagonals to +/-delta in the values handed to cuDSS makes the
# factorization accurate, while MadNLP's iterative refinement runs against the
# UNMODIFIED system, so the floored factor acts as a preconditioner and the
# final direction is exact: no problem perturbation, no dual bias.
const _CUDSS_DIAG_CACHE = IdDict{Any, Any}()

# Barrier parameter for the mu-scheduled floor (CUDSS_DIAG_FLOOR_MODE=mu):
# delta_k = clamp(c*mu, floor_min, floor_max). Large floors early buy factor
# robustness; shrinking with mu removes the endgame accuracy plateau.
const _CUDSS_MU = Ref(0.0)
# Variable-block dimension of the augmented KKT (set by stash_mu!): floor
# signs become layout-aware — variable diagonals -> +delta, constraint
# diagonals -> -delta — so no sign-marker dual regularization is needed.
const _CUDSS_NVAR = Ref(0)
# Adaptive dual-regularization trigger (the 65/66 -> 66/66 item): sigma-type
# regularization is HARMFUL on most cases (measured: disjoint failure sets
# for every constant sigma) but NECESSARY on line-search-collapse cases
# (case240 class). So engage sigma = CUDSS_SIGMA_C * mu on the FACTOR COPY
# dual diagonal only after CUDSS_SIGMA_PATIENCE consecutive collapsed steps
# (alpha < CUDSS_SIGMA_ALPHA), and disengage after the same number of
# healthy steps. Factor-side only: the true system is untouched, refinement
# certifies against it, so accuracy is not floored by sigma (the design law).
const _CUDSS_ALPHA_BAD = Ref(0)
const _CUDSS_ALPHA_GOOD = Ref(0)
const _CUDSS_SIGMA_ON = Ref(false)

function _cudss_alpha_feedback!(alpha::Float64)
    get(ENV, "CUDSS_SIGMA_ADAPTIVE", "false") == "true" || return
    athr = parse(Float64, get(ENV, "CUDSS_SIGMA_ALPHA", "1e-3"))
    pat = parse(Int, get(ENV, "CUDSS_SIGMA_PATIENCE", "3"))
    if alpha < athr
        _CUDSS_ALPHA_BAD[] += 1
        _CUDSS_ALPHA_GOOD[] = 0
        if !_CUDSS_SIGMA_ON[] && _CUDSS_ALPHA_BAD[] >= pat
            _CUDSS_SIGMA_ON[] = true
            MadNLP.SIGMA_MU_FACTOR[] = parse(Float64, get(ENV, "CUDSS_SIGMA_C", "1e-7"))
            _CUDSS_ALPHA_BAD[] = 0
        elseif _CUDSS_SIGMA_ON[] && _CUDSS_ALPHA_BAD[] >= 5 * pat
            # Escalation rung: persistent line-search collapse after engagement
            # means the current damping is too weak (BLOCKQP1-class degenerate
            # QPs need 1e-4 where case240 needs 1e-7). x100 per rung, capped.
            cap = parse(Float64, get(ENV, "CUDSS_SIGMA_MAX", "1e-4"))
            if MadNLP.SIGMA_MU_FACTOR[] < cap
                MadNLP.SIGMA_MU_FACTOR[] = min(MadNLP.SIGMA_MU_FACTOR[] * 100, cap)
                _CUDSS_ALPHA_BAD[] = 0
            end
        end
    else
        _CUDSS_ALPHA_GOOD[] += 1
        _CUDSS_ALPHA_BAD[] = 0
        # No disengage: engagement LATCHES for the remainder of the solve.
        # Measured (case240): engage->recover->disengage->collapse oscillates
        # for 500 iterations; sigma = c*mu is central-path-consistent, so
        # keeping it after recovery costs nothing measurable.
    end
    return
end
const _CUDSS_DEBUG_NZ = IdDict{Any, Any}()
Base.setproperty!(M::Any, ::Val{:_debug_nz}, v) = nothing

# Residual-feedback factor controller (CUDSS_ADAPTIVE=true): after every
# solve, measure the raw relative residual r = |Ax-b|/|b| of the factor
# (device-side, two SpMVs). If r exceeds the escalation threshold, deepen
# the factor treatment for the NEXT factorization (Ruiz sweeps 0 -> 3 -> 10,
# then floor coefficient x10); if r stays excellent, relax one level after a
# patience window. One configuration then adapts itself per case and per
# IPM phase — no global tuning. Levels: (sweeps, floor_c multiplier).
const _CUDSS_ADAPT = IdDict{Any, Any}()   # M => Dict(:level, :calm, state...)
# v2: two levels — plain, or Ruiz-equilibrated. Floors stay mu-scheduled at
# both levels (inflated floors measured harmful with Ruiz). Escalation is
# MONOTONE within a solver instance: cases with clean solves never leave
# level 1 (so equilibration cannot hurt them), degraded cases move to
# level 2 and stay.
const _CUDSS_ADAPT_LEVELS = ((0, 1.0), (10, 1.0))

function _adapt_state(M)
    get!(_CUDSS_ADAPT, M) do
        Dict{Symbol, Any}(:level => 1, :calm => 0, :fresh => false)
    end
end

function _adaptive_feedback!(M, ratio::Float64)
    st = _adapt_state(M)
    up = parse(Float64, get(ENV, "CUDSS_ADAPT_UP", "1e-5"))
    if !isfinite(ratio) || ratio > up
        if st[:level] < length(_CUDSS_ADAPT_LEVELS)
            st[:level] += 1
        end
    end
    return
end

# Symmetric Ruiz equilibration of the FACTOR COPY (CUDSS_RUIZ=k sweeps):
# nz_scaled = d[i]*nz*d[j] with d from iterated row-norm balancing of the
# symmetric expansion. Congruence D*A*D preserves inertia exactly, and the
# solve is unscaled via x = D*((DAD)^-1)*(D*b), so MadNLP's refinement still
# certifies against the true system. Combined with the diagonal floor (which
# then acts on ~unit-scaled rows, where an absolute delta is meaningful),
# this is what makes no-pivot LDL survive power-grid scale spreads (~1e10).
function _ruiz_state(M::CUDSSSolver{T}) where T
    get!(_CUDSS_DIAG_CACHE, (M, :ruiz)) do
        A = SparseMatrixCSC(M.tril)
        n = size(A, 1)
        colidx = zeros(Int32, nnz(A))
        for c in 1:n
            for k in A.colptr[c]:(A.colptr[c + 1] - 1)
                colidx[k] = c
            end
        end
        rowidx = Vector{Int32}(A.rowval)
        # deterministic grouped accumulation: each nz k contributes |v[k]| to
        # r[row] and r[col]; group the 2*nnz (target, source) pairs by target
        pairs = Vector{Tuple{Int32, Int32}}(undef, 2 * nnz(A))
        for k in 1:nnz(A)
            pairs[2k - 1] = (rowidx[k], Int32(k))
            pairs[2k] = (colidx[k], Int32(k))
        end
        sort!(pairs; by = first)
        ptrptr = Int64[1]
        for pos in 2:length(pairs)
            first(pairs[pos]) != first(pairs[pos - 1]) && push!(ptrptr, pos)
        end
        push!(ptrptr, length(pairs) + 1)
        (CUDACore.CuVector{Int32}(colidx),            # col of each nz
         CUDACore.CuVector{Int32}(rowidx),            # row of each nz
         CUDACore.CuVector{T}(undef, n),              # d
         CUDACore.CuVector{T}(undef, n),              # rownorm buffer
         CUDACore.CuVector{T}(undef, nnz(A)),         # scaled nz buffer
         CUDACore.CuVector{Tuple{Int32, Int32}}(pairs),
         CUDACore.CuVector{Int64}(ptrptr),
         CUDACore.CuVector{T}(undef, nnz(A)))         # |nz| buffer
    end
end

function _equilibrated_nonzeros(M::CUDSSSolver{T}, sweeps::Int) where T
    colidx, rowidx, d, r, buf, pairs, ptrptr, absbuf = _ruiz_state(M)
    nz = nonzeros(M.tril)
    copyto!(buf, nz)
    fill!(d, one(T))
    backend = get_backend(r)
    for _ in 1:sweeps
        # 1-norm row scale of the symmetric expansion (diag counted twice —
        # harmless for balancing); grouped deterministic accumulation
        fill!(r, zero(T))
        absbuf .= abs.(buf)
        MadNLPGPU._transfer_to_csc_kernel!(backend)(
            r, pairs, ptrptr, absbuf; ndrange = length(ptrptr) - 1)
        r .= one(T) ./ sqrt.(max.(r, eps(T)))
        buf .= buf .* r[rowidx] .* r[colidx]
        d .= d .* r
    end
    return buf, d
end

function _diag_cache(M::CUDSSSolver)
    get!(_CUDSS_DIAG_CACHE, M) do
        A = SparseMatrixCSC(M.tril)
        n = size(A, 1)
        idx = zeros(Int, n)
        for c in 1:n
            for k in A.colptr[c]:(A.colptr[c + 1] - 1)
                if A.rowval[k] == c
                    idx[c] = k
                    break
                end
            end
        end
        idx_dev = CUDACore.CuVector{Int}(filter(!iszero, idx))
        (idx_dev, similar(nonzeros(M.tril)))
    end
end

function _floor_sign(M::CUDSSSolver{T}) where T
    get!(_CUDSS_DIAG_CACHE, (M, :floorsign)) do
        n = size(M.tril, 1)
        nvar = _CUDSS_NVAR[]
        if 0 < nvar < n
            CUDACore.CuVector{T}([c <= nvar ? one(T) : -one(T) for c in 1:n])
        else
            nothing
        end
    end
end

function _apply_diag_floor!(buf, M::CUDSSSolver{T}, floor_val::T) where T
    diag_idx, _ = _diag_cache(M)
    dv = view(buf, diag_idx)
    sgn = _floor_sign(M)
    if sgn === nothing
        dv .= ifelse.(abs.(dv) .< floor_val,
            ifelse.(dv .< zero(T), -floor_val, floor_val), dv)
    else
        # layout-aware: keep entries above the floor; push tiny ones to
        # +delta on variable rows, -delta on constraint rows
        dv .= ifelse.(abs.(dv) .< floor_val, sgn .* floor_val, dv)
        if _CUDSS_SIGMA_ON[] && _CUDSS_MU[] > 0
            # engaged only on measured line-search collapse: strengthen the
            # dual block of the factor copy by sigma = c_sigma * mu
            sig = T(parse(Float64, get(ENV, "CUDSS_SIGMA_C", "1e-7")) * _CUDSS_MU[])
            dv .= ifelse.(sgn .< zero(T), dv .- sig, dv)
        end
    end
    return buf
end

function _floored_nonzeros(M::CUDSSSolver{T}, floor_val::T) where T
    _, buf = _diag_cache(M)
    copyto!(buf, nonzeros(M.tril))
    return _apply_diag_floor!(buf, M, floor_val)
end

function _resid_buffers(M::CUDSSSolver, x)
    get!(_CUDSS_DIAG_CACHE, (M, :residbuf)) do
        (similar(x), similar(x), similar(x))
    end
end

# Raw solve quality r = |A x - b| / |b| against the TRUE (unscaled, unfloored)
# matrix, computed device-side: A_sym x = tril*x + tril'*x - diag.*x.
# Assumes every column of the augmented KKT has an explicit diagonal (true by
# construction), so diag_idx is dense and in column order.
function _sym_resid_ratio(M::CUDSSSolver{T}, x) where T
    r1, dfull, b = _resid_buffers(M, x)
    A = M.tril
    diag_idx, _ = _diag_cache(M)
    length(diag_idx) == length(x) || return 0.0   # needs dense diagonal
    LinearAlgebra.mul!(r1, A, x)
    LinearAlgebra.mul!(r1, adjoint(A), x, one(T), one(T))
    dfull .= view(nonzeros(A), diag_idx) .* x
    r1 .-= dfull
    r1 .-= b
    nb = LinearAlgebra.norm(b)
    return nb > 0 ? Float64(LinearAlgebra.norm(r1) / nb) : 0.0
end

function MadNLP.factorize!(M::CUDSSSolver)
    dump_path = get(ENV, "CUDSS_DUMP_TRIL", "")
    if !isempty(dump_path)
        cnt = get(_CUDSS_DEBUG_NZ, (M, :dumpcnt), 0) + 1
        _CUDSS_DEBUG_NZ[(M, :dumpcnt)] = cnt
    end
    # dump on the 4th factorization: past dual-init, layout stashed, real iterate
    if !isempty(dump_path) && !isfile(dump_path) &&
            get(_CUDSS_DEBUG_NZ, (M, :dumpcnt), 0) == 4
        Ah = SparseMatrixCSC(M.tril)
        open(dump_path, "w") do io
            println(io, size(Ah, 1))
            println(io, _CUDSS_NVAR[])   # variable-block dimension (0 if unset)
            println(io, length(Ah.colptr)); foreach(v -> println(io, v), Ah.colptr)
            println(io, length(Ah.rowval)); foreach(v -> println(io, v), Ah.rowval)
            foreach(v -> println(io, v), Ah.nzval)
        end
    end
    floor_val = parse(Float64, get(ENV, "CUDSS_DIAG_FLOOR", "0"))
    if get(ENV, "CUDSS_DIAG_FLOOR_MODE", "static") == "mu" && _CUDSS_MU[] > 0
        c = parse(Float64, get(ENV, "CUDSS_DIAG_FLOOR_C", "0.1"))
        fmin = parse(Float64, get(ENV, "CUDSS_DIAG_FLOOR_MIN", "1e-11"))
        floor_val = clamp(c * _CUDSS_MU[], fmin, floor_val)
    end
    ruiz = parse(Int, get(ENV, "CUDSS_RUIZ", "0"))
    if get(ENV, "CUDSS_ADAPTIVE", "false") == "true"
        st = _adapt_state(M)
        sweeps, fmul = _CUDSS_ADAPT_LEVELS[st[:level]]
        ruiz = sweeps
        floor_val = min(floor_val * fmul, 1.0e-6)
        st[:fresh] = true      # measure quality on the next (main) solve only
    end
    M.scale_d = nothing
    nz_used = if ruiz > 0 && M.inner.matrix.nbatch == 1
        buf, d = _equilibrated_nonzeros(M, ruiz)
        M.scale_d = d
        floor_val > 0 && _apply_diag_floor!(buf, M, eltype(buf)(floor_val))
        buf
    elseif floor_val > 0 && M.inner.matrix.nbatch == 1
        _floored_nonzeros(M, floor_val)
    else
        nonzeros(M.tril)
    end
    CUDSS.cudss_update(M.inner.matrix, nz_used)
    if get(ENV, "CUDSS_DEBUG_INERTIA", "false") == "true"
        _CUDSS_DEBUG_NZ[M] = Array(nz_used)
    end
    # CUDSS_ALWAYS_FRESH=true forces the full numerical factorization phase on
    # every call instead of the pivot-reusing "refactorization" fast path
    # (diagnostic for stiff condensed systems where stale pivots destabilize
    # the refined solve).
    if M.inner.fresh_factorization || get(ENV, "CUDSS_ALWAYS_FRESH", "false") == "true"
        CUDSS.cudss("factorization", M.inner, M.x_gpu, M.b_gpu, asynchronous = M.opt.cudss_asynchronous)
    else
        CUDSS.cudss("refactorization", M.inner, M.x_gpu, M.b_gpu, asynchronous = M.opt.cudss_asynchronous)
    end
    return M
end

function MadNLP.solve_linear_system!(M::CUDSSSolver{T, V}, xb::V) where {T, V}
    debug_resid = get(ENV, "CUDSS_DEBUG_RESIDUAL", "false") == "true" &&
        M.inner.matrix.nbatch == 1
    adaptive = get(ENV, "CUDSS_ADAPTIVE", "false") == "true" &&
        M.inner.matrix.nbatch == 1
    if debug_resid
        b_save = copy(xb)
    end
    if adaptive
        r1, dfull, b_unscaled = _resid_buffers(M, xb)
        copyto!(b_unscaled, xb)            # xb IS b on entry (pre-scaling)
    end
    # Factor holds D*A*D: solve x = D * (DAD)^{-1} * (D*b)
    d_scale = M.scale_d
    d_scale === nothing || (xb .*= d_scale)
    if M.opt.cudss_ir > 0
        copyto!(M.buffer, xb)
        CUDSS.cudss_update(M.b_gpu, M.buffer)
    else
        CUDSS.cudss_update(M.b_gpu, xb)
    end
    CUDSS.cudss_update(M.x_gpu, xb)
    CUDSS.cudss("solve", M.inner, M.x_gpu, M.b_gpu, asynchronous = M.opt.cudss_asynchronous)
    d_scale === nothing || (xb .*= d_scale)
    if adaptive
        st = _adapt_state(M)
        if st[:fresh]
            # Only the first solve after a factorization carries a meaningful
            # rhs; refinement solves have near-noise rhs and give spurious
            # O(1) ratios that would escalate every case.
            st[:fresh] = false
            r = _sym_resid_ratio(M, xb)
            _adaptive_feedback!(M, r)
            if get(ENV, "CUDSS_ADAPT_TRACE", "false") == "true" && r > 1.0e-5
                println("    [adapt] ratio=", r, " -> level ", st[:level])
            end
        end
    end
    if debug_resid
        # raw backward quality of THIS solve, measured on host (debug only):
        # r = A x - b with A the symmetric expansion of the stored triangle
        Ah = SparseMatrixCSC(M.tril)
        Sym = Ah + transpose(Ah) - LinearAlgebra.Diagonal(Ah)
        xh = Array(xb)
        bh = Array(b_save)
        rel = LinearAlgebra.norm(Sym * xh - bh) /
            max(LinearAlgebra.norm(bh), eps(T))
        println("    [cudss-ldl] n=", size(Ah, 1), " raw_rel_resid=", rel)
    end
    return xb
end

MadNLP.input_type(::Type{CUDSSSolver}) = :csc
MadNLP.default_options(::Type{CUDSSSolver}) = CudssSolverOptions()
MadNLP.is_inertia(M::CUDSSSolver) = (M.inner.matrix.nbatch == 1)  # Uncomment if MadNLP.LU is supported -- (M.opt.cudss_algorithm ∈ (MadNLP.CHOLESKY, MadNLP.LDL))
function MadNLP.inertia(M::CUDSSSolver)
    @assert M.inner.matrix.nbatch == 1
    n = size(M.tril, 1)
    info = CUDSS.cudss_get(M.inner, "info")

    # cudss_set(M.inner, "diag", buffer)  # specify the vector to update in `cudss_get`
    # cudss_get(M.inner, "diag")          # update the vector specified in `cudss_set`
    #
    # `buffer` contains the diagonal of the factorized matrix.

    if get(ENV, "CUDSS_DEBUG_INERTIA", "false") == "true" &&
            M.opt.cudss_algorithm == MadNLP.LDL && haskey(_CUDSS_DEBUG_NZ, M)
        Ah = SparseMatrixCSC(M.tril)
        Bh = SparseMatrixCSC(Ah.m, Ah.n, Vector(Ah.colptr), Vector(Ah.rowval),
            _CUDSS_DEBUG_NZ[M])
        S = Bh + transpose(Bh) - LinearAlgebra.Diagonal(Bh)
        ev = LinearAlgebra.eigvals(LinearAlgebra.Symmetric(Array(S)))
        tpos = count(>(0), ev); tneg = count(<(0), ev)
        U = Ah + transpose(Ah) - LinearAlgebra.Diagonal(Ah)   # unfloored
        evu = LinearAlgebra.eigvals(LinearAlgebra.Symmetric(Array(U)))
        upos = count(>(0), evu); uneg = count(<(0), evu)
        nearz = count(x -> abs(x) < 2.0e-6, evu)
        (ck, cl) = info == 0 ? CUDSS.cudss_get(M.inner, "inertia") : (-1, -1)
        println("    [inertia] cudss=(", ck, ",", cl, ") floored=(", tpos, ",",
            tneg, ") unfloored=(", upos, ",", uneg, ") |ev|<2e-6:", nearz,
            " info=", info)
    end
    return if M.opt.cudss_algorithm == MadNLP.CHOLESKY
        if info == 0
            return (n, 0, 0)
        else
            return (n - 2, 1, 1) # if factorization fails, return a dummy inertia
        end
    elseif M.opt.cudss_algorithm == MadNLP.LDL
        # N.B.: cuDSS does not always return the correct inertia.
        if info == 0
            (k, l) = CUDSS.cudss_get(M.inner, "inertia")
            @assert 0 ≤ k + l ≤ n
            return (k, n - k - l, l)
        else
            return (0, 1, n) # if factorization fails, return a dummy inertia
        end
    else
        error(M.logger, "Unsupported cudss_algorithm")
    end
end
MadNLP.improve!(M::CUDSSSolver) = false
MadNLP.is_supported(::Type{CUDSSSolver}, ::Type{Float32}) = true
MadNLP.is_supported(::Type{CUDSSSolver}, ::Type{Float64}) = true
MadNLP.introduce(M::CUDSSSolver) = "cuDSS v$(CUDSS.version())"
MadNLP.is_async(M::CUDSSSolver) = M.opt.cudss_asynchronous
