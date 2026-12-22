# The tolerances have the type `T` of the solver, which can be any `Real`
# (e.g. a `ForwardDiff.Dual`), not only a type that converts to `Float64`.
@kwdef mutable struct RichardsonOptions{T <: Real} <: AbstractOptions
    richardson_max_iter::Int = 10
    richardson_tol::T
    richardson_acceptable_tol::T
end

Base.convert(::Type{RichardsonOptions{T}}, opt::RichardsonOptions) where {T} =
    RichardsonOptions{T}(opt.richardson_max_iter, opt.richardson_tol, opt.richardson_acceptable_tol)

struct RichardsonIterator{T, KKT <: AbstractKKTSystem{T}, MK <: Mask} <: AbstractIterator{T}
    kkt::KKT
    opt::RichardsonOptions{T}
    cnt::MadNLPCounters
    icnt::BatchVector{MadNLPCounters} # the counters of each instance
    logger::MadNLPLogger
    # of each instance: the residual ratio, the norms of the right-hand side, the residual and
    # the solution, and whether its solve succeeded
    residual_ratio::BatchVector{T}
    norm_b::BatchVector{T}
    norm_w::BatchVector{T}
    norm_x::BatchVector{T}
    solved::BatchVector{Bool}
    refining::MK # the instances whose refinement goes on
    retry::MK # the instances whose solve is tried again (solve_refine_wrapper!)
end

function RichardsonIterator(
    kkt::AbstractKKTSystem{T};
    opt = default_options(RichardsonIterator, sqrt(eps(T))),
    logger = MadNLPLogger(),
        cnt = MadNLPCounters(),
        icnt = BatchVector([cnt]),
) where {T}
    B = nbatch(kkt)
    refining, retry = Mask(B), Mask(B)
    return RichardsonIterator{T, typeof(kkt), typeof(refining)}(
        kkt, opt, cnt, icnt, logger, BatchVector{T}(B), BatchVector{T}(B), BatchVector{T}(B), BatchVector{T}(B),
        BatchVector{Bool}(B), refining, retry,
    )
end

default_options(::Type{RichardsonIterator}, tol) = RichardsonOptions(richardson_tol=tol^(5/4), richardson_acceptable_tol=tol^(5/8))

# The refinement of each instance of the mask `M`, in rounds over the instances whose
# refinement goes on; `solved[b]` is whether the solve of instance `b` succeeded.
function solve_refine!(
    x::VT,
    iterator::R,
    b::VT,
        w::VT,
        M;
    max_iter_factor::Integer = 1,   # times richardson_max_iter (a retried factorization of the condensed system)
    ) where {T, VT, R <: RichardsonIterator{T}}
    @debug(iterator.logger, "Iterative solver initiated")

    residual_ratio, norm_b, norm_w, norm_x = iterator.residual_ratio, iterator.norm_b, iterator.norm_w, iterator.norm_x
    colmap!(norm_b, norm, M, full(b), Inf)
    foreach_column(fill!, M, full(x), zero(T))
    # a zero right-hand side takes no backsolve
    refining = empty!(iterator.refining)
    for i in M
        residual_ratio[i] = zero(T)
        iterator.icnt[i].ir = 0
        iszero(norm_b[i]) || push!(refining, i)
    end
    foreach_column(copyto!, refining, full(w), full(b))

    while any(refining)
        solve_kkt!(iterator.kkt, w, refining)
        foreach_column(_add_and_reset!, refining, full(x), full(w), full(b))

        @timed_region iterator.cnt :kkt_mul_time mul!(w, iterator.kkt, x, -one(T), one(T), refining)

        colmaps!(refining, (norm_w, norm, full(w), Inf), (norm_x, norm, full(x), Inf))
        for i in refining
            cnt = iterator.icnt[i]
            cnt.kkt_mul_cnt += 1
            residual_ratio[i] = norm_w[i] / (min(norm_x[i], 1.0e6 * norm_b[i]) + norm_b[i])
            if mod(cnt.ir, 10) == 0
                @debug(iterator.logger,"iterator.cnt.ir ||res||")
            end
            @debug(iterator.logger, @sprintf("%4i %6.2e", cnt.ir, residual_ratio[i]))
            cnt.ir += 1
            if (cnt.ir >= max_iter_factor * iterator.opt.richardson_max_iter) || residual_ratio[i] < iterator.opt.richardson_tol
                drop!(refining, i)
            end
        end
    end

    for i in M
        @debug(
            iterator.logger,
            @sprintf(
                "Iterative solver terminated with %4i refinement steps and residual = %6.2e",
                iterator.icnt[i].ir, residual_ratio[i]
            ),
        )
        iterator.solved[i] = residual_ratio[i] < iterator.opt.richardson_acceptable_tol
    end
    return iterator.solved
end

# x ← x + w and w ← b, for the residual of the next refinement step
function _add_and_reset!(x::AbstractVector{T}, w, b) where {T}
    axpy!(one(T), w, x)
    copyto!(w, b)
    return
end

# The solve of a solver of one instance: whether it succeeded
solve_refine!(x::VT, iterator::AbstractIterator, b::VT, w::VT; max_iter_factor::Integer = 1) where {VT} =
    only(solve_refine!(x, iterator, b, w, allcolumns(x); max_iter_factor))
