# Batches of several instances on a GPU: each instance against its single solve on the GPU (status
# and iterations, solutions to 1e-8) and on the CPU, the batch against batches of other
# compositions (to 1e-8, and bit for bit with the deterministic mode of cuDSS), with the uniform
# batch of cuDSS and with a solver per instance, under ShiftedPreset and CondensedPreset; a model
# of the batch API against the vector of its models.

import MadNLPTests: NLPModelsJuMP, @variable, @constraint, @objective
using LinearAlgebra: norm

# A family of models of one structure with the data `p`
function batch_family_model(p)
    m = MadNLPTests.Model()
    @variable(m, -2 <= x[i = 1:4] <= 3, start = 0.5)
    @constraint(m, x[1]^2 + x[2]^2 + x[3]^2 <= 4 + p)
    @constraint(m, x[1] + 2 * x[2] - x[4] == p)
    @constraint(m, x[2] * x[3] >= -1 - p)
    @objective(m, Min, (x[1] - p)^2 + (x[2] - 1)^2 + (1 + p) * (x[3] - x[4])^2 + exp(0.1 * x[4]))
    return NLPModelsJuMP.MathOptNLPModel(m)
end
gpu_model(model) = MadCore.SparseWrapperModel(CuArray, model)

# A model of the batch API whose instances are the models `models`, each evaluated in turn
struct StackedModels{T, MT, M} <: MadCore.NLPModels.AbstractBatchNLPModel{T, MT}
    models::Vector{M}
    meta::MadCore.NLPModels.BatchNLPModelMeta{T, MT}
end
StackedModels(models) = StackedModels(models, MadCore.BatchedModels(models).meta)
const NLPM = MadCore.NLPModels
function NLPM.obj!(s::StackedModels, X::AbstractMatrix, F::AbstractVector)
    return copyto!(F, [NLPM.obj(m, X[:, b]) for (b, m) in enumerate(s.models)])
end
for (f, n) in ((:grad!, :nvar), (:cons!, :ncon), (:jac_coord!, :nnzj))
    @eval function NLPM.$f(s::StackedModels, X::AbstractMatrix, out::AbstractMatrix)
        for (b, m) in enumerate(s.models)
            v = similar(out, s.meta.$n)
            NLPM.$f(m, X[:, b], v)
            copyto!(view(out, :, b), v)
        end
        return out
    end
end
function NLPM.hess_coord!(s::StackedModels, X::AbstractMatrix, Y::AbstractMatrix, w::AbstractVector, H::AbstractMatrix)
    weights = Array(w)
    for (b, m) in enumerate(s.models)
        v = similar(H, s.meta.nnzh)
        NLPM.hess_coord!(m, X[:, b], Y[:, b], v; obj_weight = weights[b])
        copyto!(view(H, :, b), v)
    end
    return H
end
function NLPM.jtprod!(s::StackedModels, X::AbstractMatrix, Y::AbstractMatrix, JTV::AbstractMatrix)
    for (b, m) in enumerate(s.models)
        v = similar(JTV, s.meta.nvar)
        NLPM.jtprod!(m, X[:, b], Y[:, b], v)
        copyto!(view(JTV, :, b), v)
    end
    return JTV
end
NLPM.jac_structure!(s::StackedModels, rows::AbstractVector, cols::AbstractVector) = NLPM.jac_structure!(first(s.models), rows, cols)
NLPM.hess_structure!(s::StackedModels, rows::AbstractVector, cols::AbstractVector) = NLPM.hess_structure!(first(s.models), rows, cols)

@testset "Batches of several instances on a GPU" begin
    ps = (0.0, 0.3, 0.7, 1.2, 2.0)
    cpu_models = [batch_family_model(p) for p in ps]
    models = map(gpu_model, cpu_models)
    solution(r) = Array(r.solution)
    # (ShiftedPreset also with the flexible form of the GMRES refinement)
    variants = ((MadNLP.ShiftedPreset, (;)), (MadNLP.ShiftedPreset, (; krylov_flexible = true)), (MadNLP.CondensedPreset, (;)))
    for (preset, extra) in variants, uniform in (true, false)
        @testset "$(nameof(preset)) $extra, uniform batch of cuDSS: $uniform" begin
            options = (; preset, cudss_uniform_batch = uniform, print_level = MadNLP.ERROR, extra...)
            singles = [madnlp(m; options...) for m in models]
            hosts = [madnlp(m; preset, print_level = MadNLP.ERROR) for m in cpu_models]
            results = madnlp(models; options...)
            @test length(results) == length(models)
            for (r, s, h) in zip(results, singles, hosts)
                @test r.status == s.status == MadNLP.SOLVE_SUCCEEDED
                @test r.iter == s.iter
                @test norm(solution(r) - solution(s), Inf) <= 1.0e-8 * max(1, norm(solution(s), Inf))
                @test h.status == MadNLP.SOLVE_SUCCEEDED
                @test norm(solution(r) - solution(h), Inf) <= 1.0e-6 * max(1, norm(solution(h), Inf))
            end
            # an instance solves as in any other batch
            others = madnlp(models[[4, 1, 3]]; options...)
            for (b, r) in zip((4, 1, 3), others)
                @test r.status == results[b].status
                @test r.iter == results[b].iter
                @test norm(solution(r) - solution(results[b]), Inf) <= 1.0e-8 * max(1, norm(solution(results[b]), Inf))
            end
            # and bit for bit with the deterministic mode of cuDSS, which gives each instance a
            # solver of its own (cuDSS is not reproducible bit for bit otherwise)
            if !uniform
                deterministic = (; options..., cudss_deterministic = true)
                all_ = madnlp(models; deterministic...)
                others = madnlp(models[[4, 1, 3]]; deterministic...)
                for (b, r) in zip((4, 1, 3), others)
                    @test r.status == all_[b].status == MadNLP.SOLVE_SUCCEEDED
                    @test r.iter == all_[b].iter
                    @test isequal(solution(r), solution(all_[b]))
                    @test isequal(r.objective, all_[b].objective)
                end
            end
            # a model of the batch API, evaluated in one call: the solves of its instances
            stacked = madnlp(StackedModels(models); options...)
            for (r, s) in zip(stacked, results)
                @test r.status == s.status
                @test r.iter == s.iter
                @test norm(solution(r) - solution(s), Inf) <= 1.0e-8 * max(1, norm(solution(s), Inf))
            end
        end
    end
end

# Families that go through the restoration phases and the second-order correction (as in
# MadNLP/test/batch_test.jl): the example of Wächter and Biegler (2000), which enters the
# restoration phase from x0 = (-2, 1, 1) with a = -1 and b = 1/2; the disk with the half-plane
# x1 + x2 >= c, infeasible for c > sqrt(2) (the robust phase, then the feasibility rescue); the
# Maratos example, whose full steps the second-order correction takes.
function wachbieg_model(a, b, x0)
    m = MadNLPTests.Model()
    @variable(m, x1, start = x0[1])
    @variable(m, x2 >= 0, start = x0[2])
    @variable(m, x3 >= 0, start = x0[3])
    @constraint(m, x1^2 - x2 + a == 0)
    @constraint(m, x1 - x3 - b == 0)
    @objective(m, Min, x1)
    return NLPModelsJuMP.MathOptNLPModel(m)
end
function disk_model(c, x0)
    m = MadNLPTests.Model()
    @variable(m, x[i = 1:2], start = x0[i])
    @constraint(m, x[1]^2 + x[2]^2 <= 1.0)
    @constraint(m, x[1] + x[2] >= c)
    @objective(m, Min, x[1]^2 - x[2]^2 + 0.1 * x[1] * x[2] / (x[1]^2 + x[2]^2))
    return NLPModelsJuMP.MathOptNLPModel(m)
end
function maratos_model(t)
    m = MadNLPTests.Model()
    @variable(m, x[i = 1:2], start = (cos(t), sin(t))[i])
    @constraint(m, x[1]^2 + x[2]^2 == 1)
    @objective(m, Min, 2 * (x[1]^2 + x[2]^2 - 1) - x[1])
    return NLPModelsJuMP.MathOptNLPModel(m)
end

@testset "Restoration phases and second-order corrections of a batch on a GPU" begin
    families = (
        "restoration" => [
            wachbieg_model(a, b, x0) for (a, b, x0) in ((-1.0, 0.5, [-2.0, 1.0, 1.0]), (1.0, 0.5, [-2.0, 1.0, 1.0]), (-1.0, 0.5, [3.0, 1.0, 1.0]), (-2.0, 1.0, [-2.0, 2.0, 1.0]))
        ],
        "infeasible" => [disk_model(c, x0) for (c, x0) in ((1.0, [0.5, 0.5]), (3.0, [1.0, 1.0]), (1.2, [0.2, -0.3]), (3.0, [0.5, 2.0]))],
        "second-order correction" => [maratos_model(t) for t in range(0.2, 6.0; length = 5)],
    )
    solution(r) = Array(r.solution)
    for (name, cpu_models) in families, preset in (MadNLP.ShiftedPreset, MadNLP.CondensedPreset)
        @testset "$name, $(nameof(preset))" begin
            models = map(gpu_model, cpu_models)
            options = (; preset, print_level = MadNLP.ERROR)
            singles = [madnlp(m; options...) for m in models]
            results = madnlp(models; options...)
            for (r, s) in zip(results, singles)
                @test r.status == s.status
                # the path of an infeasible instance to its detection depends on the last bits of
                # its reductions, whose order differs between a batch and a single solve on a GPU
                s.status == MadNLP.INFEASIBLE_PROBLEM_DETECTED && continue
                @test r.iter == s.iter
                @test r.counters.restoration_cnt == s.counters.restoration_cnt
                @test norm(solution(r) - solution(s), Inf) <= 1.0e-8 * max(1, norm(solution(s), Inf))
            end
        end
    end
end

# A maximization with a fixed variable (as in MadNLP/test/batch_test.jl): a model of the batch API
# sets the multipliers of the fixed variables of all its instances at once
function fixed_max_model(x0)
    m = MadNLPTests.Model()
    @variable(m, -2 <= x[i = 1:4] <= 2, start = x0[i])
    MadNLPTests.fix(x[2], 0.7; force = true)
    @constraint(m, x[1]^2 + x[2] * x[3] + x[4] <= 2.0)
    @constraint(m, x[1] * x[4] + x[3] == 0.5)
    @objective(m, Max, x[1] * x[2] - (x[1] - 1)^2 - x[2] * x[3]^2 - (x[4] - 0.3)^4)
    return NLPModelsJuMP.MathOptNLPModel(m)
end

@testset "Fixed variables of a model of the batch API on a GPU" begin
    models = [gpu_model(fixed_max_model(x0)) for x0 in ([0.5, 0.5, 0.5, 0.5], [1.5, 0.0, -1.0, 0.2], [-1.0, 0.0, 1.0, 1.0])]
    for preset in (MadNLP.ShiftedPreset, MadNLP.CondensedPreset)
        @testset "$(nameof(preset))" begin
            options = (; preset, print_level = MadNLP.ERROR)
            singles = [madnlp(m; options...) for m in models]
            stacked = madnlp(StackedModels(models); options...)
            for (r, s) in zip(stacked, singles)
                @test r.status == s.status == MadNLP.SOLVE_SUCCEEDED
                @test r.iter == s.iter
                for f in (:solution, :multipliers, :multipliers_L, :multipliers_U, :constraints)
                    a, c = Array(getfield(r, f)), Array(getfield(s, f))
                    @test norm(a - c, Inf) <= 1.0e-8 * max(1, norm(c, Inf))
                end
            end
        end
    end
end
