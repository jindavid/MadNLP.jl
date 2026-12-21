# Scaling and diagonal shifts of the matrix a sparse KKT system hands to its linear solver.

"""
    create_kkt_linear_solver(linear_solver, A, n_primal; opt, logger, kkt_scaler, primal_shift, dual_shift, kkt_ordering)

Create the linear solver of a sparse KKT system for its matrix `A` (lower triangle, CSC), whose
first `n_primal` rows and columns are the primal block. With a scaler or a nonzero shift, the
solver factorizes

```math
W A W + \\begin{bmatrix} σ_p I & 0 \\\\ 0 & -σ_d I \\end{bmatrix}
```

(`σ_p = primal_shift`, `σ_d = dual_shift`) instead of `A`; without, it factorizes `A` itself.
With an ordering other than [`DefaultOrdering`](@ref), the solver factorizes the matrix in the
pivot order of `kkt_ordering`, handed to it with [`set_permutation!`](@ref).
"""
function create_kkt_linear_solver(
        linear_solver, A, n_primal;
        opt = default_options(linear_solver), logger = MadNLPLogger(),
        kkt_scaler::AbstractScaler = NoScaler(), primal_shift = 0.0, dual_shift = 0.0,
        kkt_ordering::AbstractOrdering = DefaultOrdering(),
    )
    set_block_structure!(opt, n_primal, size(A, 1) - n_primal)
    if kkt_scaler isa NoScaler && iszero(primal_shift) && iszero(dual_shift)
        return _create_ordered_solver(linear_solver, A, kkt_ordering; opt, logger)
    end
    return ScaledShiftedSolver(linear_solver, A, n_primal; opt, logger, kkt_scaler, primal_shift, dual_shift, kkt_ordering)
end

"""
    ScaledShiftedSolver

The linear solver `create_kkt_linear_solver` returns for a scaled or shifted
factorization: it keeps the scaled and shifted copy of the KKT matrix, factorizes it with the
selected solver, and reads the inertia from that factorization.
"""
mutable struct ScaledShiftedSolver{T, MT, VT, VI, LS, SC <: AbstractScaler} <: AbstractLinearSolver{T}
    A::MT                    # the KKT matrix, read only
    fac::MT                  # its scaled and shifted copy, factorized by `inner`
    inner::LS
    scaler::SC
    primal_shift::T
    dual_shift::T
    n_primal::Int
    d::VT                    # the scaling W
    dnew::VT
    absnz::VT                # |A| on the pattern with both triangles
    fmap::VI                 # nonzero of that pattern -> nonzero of A
    fcolptr::VI
    frow::VI
    long_cols::VI            # columns of that pattern with more than SCALING_LONG_COLUMN nonzeros
    arow::VI                 # row and column of each nonzero of A
    acol::VI
    adiag::VI                # nonzero of each diagonal entry of A
    logger::MadNLPLogger
end

function ScaledShiftedSolver(
        linear_solver, A, n_primal;
        opt, logger, kkt_scaler, primal_shift, dual_shift, kkt_ordering = DefaultOrdering(),
    )
    T = eltype(nonzeros(A))
    n = size(A, 1)
    colptr = Vector{Int}(host_array(getcolptr(A)))
    rows = Vector{Int}(host_array(rowvals(A)))
    cols = similar(rows)
    adiag = zeros(Int, n)
    for j in 1:n, k in colptr[j]:(colptr[j + 1] - 1)
        cols[k] = j
        rows[k] == j && (adiag[j] = k)
    end
    any(iszero, adiag) && error(logger, "a scaled or shifted factorization needs every diagonal entry of the KKT matrix in its pattern")
    # the pattern with both triangles, each nonzero mapped to its nonzero of A
    off = rows .!= cols
    S = sparse(vcat(rows, cols[off]), vcat(cols, rows[off]), vcat(1:length(rows), findall(off)), n, n)
    Ti = eltype(rowvals(A))
    dv(v) = device_array(A, v)
    # the values of each instance: for the matrices of a batch, a column per instance
    di(v) = _per_instance(A, dv(v))
    fac = copy(A)
    inner = _create_ordered_solver(linear_solver, fac, kkt_ordering; opt, logger)
    return ScaledShiftedSolver(
        A, fac, inner, kkt_scaler, T(primal_shift), T(dual_shift), n_primal,
        di(ones(T, n)), di(ones(T, n)), di(zeros(T, nnz(S))), dv(Ti.(nonzeros(S))), dv(Ti.(S.colptr)),
        dv(Ti.(S.rowval)), dv(Ti.(findall(>(SCALING_LONG_COLUMN), diff(S.colptr)))), dv(Ti.(rows)), dv(Ti.(cols)), dv(Ti.(adiag)), logger,
    )
end

# A GPU sweep gives each column with more nonzeros than this a work group of its own.
const SCALING_LONG_COLUMN = 1024

# One sweep of symmetric infinity-norm scaling over the pattern with both triangles, stored by
# columns: dnew_j = d_j / sqrt(max_i |A_ij| d_i d_j). On the host every column is handled
# alike and `long_cols` is not used.
function scaling_sweep!(dnew::Vector, d, colptr, rowval, absnz, long_cols)
    for j in eachindex(dnew)
        r = zero(eltype(d))
        for k in colptr[j]:(colptr[j + 1] - 1)
            r = max(r, absnz[k] * d[rowval[k]])
        end
        r *= d[j]
        dnew[j] = r > 0 ? d[j] / sqrt(r) : d[j]
    end
    return dnew
end

function update_scaling!(M::ScaledShiftedSolver{T}, ::JacobiScaler) where {T}
    a = _entries(nonzeros(M.A), M.adiag)
    M.d .= ifelse.(a .== 0, one(T), one(T) ./ sqrt.(abs.(a)))
    return
end

function update_scaling!(M::ScaledShiftedSolver{T}, scaler::AbstractScaler) where {T}
    fill!(M.d, one(T))
    sweeps = scaler_sweeps(scaler)
    sweeps > 0 || return
    M.absnz .= abs.(_entries(nonzeros(M.A), M.fmap))
    for _ in 1:sweeps
        scaling_sweep!(M.dnew, M.d, M.fcolptr, M.frow, M.absnz, M.long_cols)
        M.d, M.dnew = M.dnew, M.d
    end
    return
end

# The scaled and shifted matrix `fac`, from `A` and the new scaling.
function scale_and_shift!(M::ScaledShiftedSolver)
    update_scaling!(M, M.scaler)
    nonzeros(M.fac) .= nonzeros(M.A) .* _entries(M.d, M.arow) .* _entries(M.d, M.acol)
    np = M.n_primal
    iszero(M.primal_shift) || (_entries(nonzeros(M.fac), view(M.adiag, 1:np)) .+= M.primal_shift)
    iszero(M.dual_shift) || (_entries(nonzeros(M.fac), view(M.adiag, (np + 1):length(M.adiag))) .-= M.dual_shift)
    return
end

function factorize!(M::ScaledShiftedSolver)
    scale_and_shift!(M)
    factorize!(M.inner)
    return M
end

# x = W (W A W + shifts)⁻¹ W b
function solve_linear_system!(M::ScaledShiftedSolver, b::AbstractVector)
    b .*= M.d
    solve_linear_system!(M.inner, b)
    b .*= M.d
    return b
end

#=
    The matrices of a batch (`A` a `BatchCSC`): the scaling of each instance in a column of `d`,
    the scaled and shifted matrices `fac` factorized together by the batch solver `inner`.
=#
_per_instance(A, v) = v
_per_instance(A::BatchCSC, v) = repeat(v, 1, nbatch(A))
# the entries `i` of a vector, or of each column of a matrix
_entries(v::AbstractVector, i) = view(v, i)
_entries(V::AbstractMatrix, i) = _rows(V, i)

nbatch(M::ScaledShiftedSolver) = nbatch(M.A)
# all instances are scaled; those of the mask `mask` factorized
function factorize!(M::ScaledShiftedSolver{T, <:BatchCSC}, mask) where {T}
    scale_and_shift!(M)
    factorize!(M.inner, mask)
    return M
end
# the columns `b` of `X` (k × B) for `b` in `mask`
solve!(M::ScaledShiftedSolver{T, <:BatchCSC}, X::AbstractMatrix, mask) where {T} = solve_scaled!(M.inner, X, mask, M.d)

"""
    solve_scaled!(ls, X, M, d)

`solve!(ls, X, M)` of the systems scaled by the diagonal matrices of the columns of `d` on both
sides: column `b` of `X` becomes `d[:, b] .* (A_b \\ (d[:, b] .* X[:, b]))`. A batch linear
solver may scale the columns as it copies them to and from its right-hand sides.
"""
function solve_scaled!(ls, X, M, d)
    @masked M X .*= d
    solve!(ls, X, M)
    @masked M X .*= d
    return X
end
inertia(M::ScaledShiftedSolver{T, <:BatchCSC}, b) where {T} = inertia(M.inner, b)
is_factorized(M::ScaledShiftedSolver{T, <:BatchCSC}, b) where {T} = is_factorized(M.inner, b)
improve!(M::ScaledShiftedSolver{T, <:BatchCSC}, b) where {T} = improve!(M.inner, b)

is_inertia(M::ScaledShiftedSolver) = is_inertia(M.inner)
inertia(M::ScaledShiftedSolver) = inertia(M.inner)
improve!(M::ScaledShiftedSolver) = improve!(M.inner)
is_factorized(M::ScaledShiftedSolver) = is_factorized(M.inner)
is_async(M::ScaledShiftedSolver) = is_async(M.inner)
introduce(M::ScaledShiftedSolver) = "$(introduce(M.inner)) (scaled and shifted)"
