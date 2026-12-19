# The tolerances have the type `T` of the solver, which can be any `Real`
# (e.g. a `ForwardDiff.Dual`), not only a type that converts to `Float64`.
@kwdef mutable struct RichardsonOptions{T <: Real} <: AbstractOptions
    richardson_max_iter::Int = 10
    richardson_tol::T
    richardson_acceptable_tol::T
end

Base.convert(::Type{RichardsonOptions{T}}, opt::RichardsonOptions) where {T} =
    RichardsonOptions{T}(opt.richardson_max_iter, opt.richardson_tol, opt.richardson_acceptable_tol)

struct RichardsonIterator{T, KKT <: AbstractKKTSystem{T}} <: AbstractIterator{T}
    kkt::KKT
    opt::RichardsonOptions{T}
    cnt::MadNLPCounters
    logger::MadNLPLogger
    # of each instance: the residual ratio, and the norms of the right-hand side, the residual
    # and the solution
    residual_ratio::BatchVector{T}
    norm_b::BatchVector{T}
    norm_w::BatchVector{T}
    norm_x::BatchVector{T}
end

function RichardsonIterator(
    kkt::AbstractKKTSystem{T};
    opt = default_options(RichardsonIterator, sqrt(eps(T))),
    logger = MadNLPLogger(),
    cnt = MadNLPCounters()
) where {T}
    B = nbatch(kkt)
    return RichardsonIterator{T, typeof(kkt)}(
        kkt, opt, cnt, logger, BatchVector{T}(B), BatchVector{T}(B), BatchVector{T}(B), BatchVector{T}(B),
    )
end

default_options(::Type{RichardsonIterator}, tol) = RichardsonOptions(richardson_tol=tol^(5/4), richardson_acceptable_tol=tol^(5/8))

function solve_refine!(
    x::VT,
    iterator::R,
    b::VT,
    w::VT;
    max_iter_factor::Integer = 1,   # times richardson_max_iter (a retried factorization of the condensed system)
    ) where {T, VT, R <: RichardsonIterator{T}}
    @debug(iterator.logger, "Iterative solver initiated")

    M = allcolumns(x)
    residual_ratio, norm_b, norm_w, norm_x = iterator.residual_ratio, iterator.norm_b, iterator.norm_w, iterator.norm_x
    colmap!(norm_b, norm, M, full(b), Inf)
    fill!(residual_ratio, zero(T))

    fill!(full(x), zero(T))
    # a zero right-hand side takes no backsolve
    iterator.cnt.ir = 0

    if any(!iszero, norm_b)
        copyto!(full(w), full(b))

        while true
            solve_kkt!(iterator.kkt, w, M)
            foreach_column(axpy!, M, one(T), full(w), full(x))
            copyto!(full(w), full(b))

            @timed_region iterator.cnt :kkt_mul_time mul!(w, iterator.kkt, x, -one(T), one(T), M)
            iterator.cnt.kkt_mul_cnt += 1

            colmap!(norm_w, norm, M, full(w), Inf)
            colmap!(norm_x, norm, M, full(x), Inf)
            for i in M
                residual_ratio[i] = norm_w[i] / (min(norm_x[i], 1.0e6 * norm_b[i]) + norm_b[i])
            end

            if mod(iterator.cnt.ir, 10)==0
                @debug(iterator.logger,"iterator.cnt.ir ||res||")
            end
            @debug(iterator.logger, @sprintf("%4i %6.2e", iterator.cnt.ir, maximum(residual_ratio)))
            iterator.cnt.ir += 1

            if (iterator.cnt.ir >= max_iter_factor * iterator.opt.richardson_max_iter) || all(<(iterator.opt.richardson_tol), residual_ratio)
                break
            end
        end
    end

    @debug(
        iterator.logger,
        @sprintf(
            "Iterative solver terminated with %4i refinement steps and residual = %6.2e",
            iterator.cnt.ir, maximum(residual_ratio)
        ),
    )

    return all(<(iterator.opt.richardson_acceptable_tol), residual_ratio)
end

