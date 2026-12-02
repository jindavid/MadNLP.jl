testset = [
    [
        "SparseKKTSystem + Mumps",
        ()->MadNLP.Optimizer(
            linear_solver=MadNLP.MumpsSolver,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "SparseKKTSystem + Umfpack",
        ()->MadNLP.Optimizer(
            linear_solver=MadNLP.UmfpackSolver,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "SparseKKTSystem + InertiaFree",
        ()->MadNLP.Optimizer(
            inertia_correction_method=MadNLP.InertiaFree,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "SparseKKTSystem + RelaxBound",
        ()->MadNLP.Optimizer(
            fixed_variable_treatment=MadNLP.RelaxBound,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "ScaledSparseKKTSystem + LapackCPU",
        ()->MadNLP.Optimizer(
            linear_solver=MadNLP.LapackCPUSolver,
            kkt_system=MadNLP.ScaledSparseKKTSystem,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "DenseKKTSystem + LapackCPU-BUNCHKAUFMAN",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.DenseKKTSystem,
            linear_solver=MadNLP.LapackCPUSolver,
            lapack_algorithm=MadNLP.BUNCHKAUFMAN,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "DenseKKTSystem + LapackCPU-LU",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.DenseKKTSystem,
            linear_solver=MadNLP.LapackCPUSolver,
            lapack_algorithm=MadNLP.LU,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "DenseKKTSystem + LapackCPU-QR",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.DenseKKTSystem,
            linear_solver=MadNLP.LapackCPUSolver,
            lapack_algorithm=MadNLP.QR,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "DenseKKTSystem + LapackCPU-EVD",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.DenseKKTSystem,
            linear_solver=MadNLP.LapackCPUSolver,
            lapack_algorithm=MadNLP.EVD,
            print_level=MadNLP.ERROR),
        [
            "eigmina" # fails; regularization does not correct the inertia; inertia calculation based on EVD does not seem reliable
         ]
    ],
    [
        "DenseKKTSystem + LapackCPU-CHOLESKY",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.DenseKKTSystem,
            linear_solver=MadNLP.LapackCPUSolver,
            lapack_algorithm=MadNLP.CHOLESKY,
            print_level=MadNLP.ERROR),
        ["infeasible", "lootsma", "eigmina", "lp_examodels_issue75"]
    ],
    [
        "SparseUnreducedKKTSystem",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.SparseUnreducedKKTSystem,
            linear_solver=UmfpackSolver,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "SparseUnreducedKKTSystem + InertiaFree",
        ()->MadNLP.Optimizer(
            inertia_correction_method=MadNLP.InertiaFree,
            linear_solver=UmfpackSolver,
            kkt_system=MadNLP.SparseUnreducedKKTSystem,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "SparseCondensedKKTSystem + CHOLMOD-CHOLESKY",
        ()->MadNLP.Optimizer(
            kkt_system=MadNLP.SparseCondensedKKTSystem,
            equality_treatment = MadNLP.RelaxEquality,
            fixed_variable_treatment = MadNLP.RelaxBound,
            linear_solver=MadNLP.CHOLMODSolver,
            print_level=MadNLP.ERROR),
        []
    ],
    [
        "SparseCondensedKKTSystem + InertiaFree",
        ()->MadNLP.Optimizer(
            inertia_correction_method=MadNLP.InertiaFree,
            kkt_system=MadNLP.SparseCondensedKKTSystem,
            equality_treatment = MadNLP.RelaxEquality,
            fixed_variable_treatment = MadNLP.RelaxBound,
            print_level=MadNLP.ERROR),
        []
    ],
]

# N.B. Current CHOLMOD interface is supported only starting from Julia v1.10.
if VERSION >= v"1.10"
    push!(
        testset,
        [
            "SparseCondensedKKTSystem + CHOLMOD-LDL",
            ()->MadNLP.Optimizer(
                kkt_system=MadNLP.SparseCondensedKKTSystem,
                equality_treatment = MadNLP.RelaxEquality,
                fixed_variable_treatment = MadNLP.RelaxBound,
                linear_solver=MadNLP.CHOLMODSolver,
                cholmod_algorithm=MadNLP.LDL,
                print_level=MadNLP.ERROR),
            []
        ]
    )
end

for (name,optimizer_constructor,exclude) in testset
    test_madnlp(name,optimizer_constructor,exclude)
end

# min x1 + x2  s.t.  x1 + 2 x2 = 3,  0 <= x <= 10.
# The equality multiplier is nonzero, so a relaxed equality ends at its relaxed bound.
struct ActiveEqualityLP <: NLPModels.AbstractNLPModel{Float64, Vector{Float64}}
    meta::NLPModels.NLPModelMeta{Float64, Vector{Float64}}
    counters::NLPModels.Counters
end
ActiveEqualityLP() = ActiveEqualityLP(
    NLPModels.NLPModelMeta(
        2; ncon = 1, nnzj = 2, nnzh = 0,
        x0 = [1.0, 1.0], lvar = [0.0, 0.0], uvar = [10.0, 10.0],
        lcon = [3.0], ucon = [3.0],
    ),
    NLPModels.Counters(),
)
NLPModels.obj(::ActiveEqualityLP, x::AbstractVector) = x[1] + x[2]
NLPModels.grad!(::ActiveEqualityLP, x::AbstractVector, g::AbstractVector) = (g .= 1.0; g)
NLPModels.cons!(::ActiveEqualityLP, x::AbstractVector, c::AbstractVector) = (c[1] = x[1] + 2x[2]; c)
NLPModels.jac_structure!(::ActiveEqualityLP, I::AbstractVector, J::AbstractVector) = (I .= 1; J .= [1, 2]; (I, J))
NLPModels.jac_coord!(::ActiveEqualityLP, x::AbstractVector, J::AbstractVector) = (J .= [1.0, 2.0]; J)
NLPModels.hess_structure!(::ActiveEqualityLP, I::AbstractVector, J::AbstractVector) = (I, J)
NLPModels.hess_coord!(::ActiveEqualityLP, x::AbstractVector, y::AbstractVector, H::AbstractVector; obj_weight = 1.0) = H

@testset "RelaxEquality relaxes equalities once" begin
    brf = 1e-4
    width = brf * 3.0   # bound_relax_factor * max(1, |b|)
    for kkt in (MadNLP.SparseKKTSystem, MadNLP.SparseCondensedKKTSystem)
        res = madnlp(
            ActiveEqualityLP();
            kkt_system = kkt,
            equality_treatment = MadNLP.RelaxEquality,
            fixed_variable_treatment = MadNLP.RelaxBound,
            bound_relax_factor = brf,
            tol = 1e-10,
            print_level = MadNLP.ERROR,
        )
        @test res.status == MadNLP.SOLVE_SUCCEEDED
        viol = abs(res.constraints[1] - 3.0)
        @test viol > 0.5 * width
        @test viol <= width * (1 + 1e-4)
    end
end

@testset "HS15 problem" begin
    nlp = MadNLPTests.HS15Model()
    n, m = NLPModels.get_nvar(nlp), NLPModels.get_ncon(nlp)
    solver = MadNLP.MadNLPSolver(nlp; print_level=MadNLP.ERROR)
    MadNLP.solve!(solver)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
end

@testset "ModelBarrier" begin
    nlp = MadNLPTests.HS15Model()
    r1 = madnlp(nlp; print_level = MadNLP.ERROR)
    r2 = madnlp(nlp; print_level = MadNLP.ERROR, specialize_model = true)
    @test r1.status == r2.status == MadNLP.SOLVE_SUCCEEDED
    @test r1.iter == r2.iter
    @test r1.objective ≈ r2.objective
    @test r1.solution ≈ r2.solution
    @test r1.multipliers ≈ r2.multipliers
    # the solver type does not depend on the model type (two sparse models of different types)
    a = MadNLP.SparseWrapperModel(Array, nlp)
    b = MadNLP.SparseWrapperModel(Array, a)
    @test typeof(a) != typeof(b)
    @test typeof(MadNLPSolver(MadNLP.ModelBarrier(a))) ==
          typeof(MadNLPSolver(MadNLP.ModelBarrier(b)))
    @test MadNLP.ModelBarrier(MadNLP.ModelBarrier(nlp)) isa MadNLP.ModelBarrier{Float64, Vector{Float64}}
end

@testset "LinearSolverBarrier" begin
    nlp = MadNLP.SparseWrapperModel(Array, MadNLPTests.HS15Model())
    a = MadNLPSolver(nlp; print_level = MadNLP.ERROR, linear_solver = MumpsSolver)
    b = MadNLPSolver(nlp; print_level = MadNLP.ERROR, linear_solver = LDLSolver)
    # the KKT system type does not depend on the linear solver
    @test typeof(a.kkt) == typeof(b.kkt)
    @test a.kkt.linear_solver isa MadNLP.LinearSolverBarrier{Float64}
    @test startswith(MadNLP.introduce(a.kkt.linear_solver.wrapped), "MUMPS")
    # fields of the wrapped solver are forwarded, including one named `inner`
    @test a.kkt.linear_solver.csc === a.kkt.linear_solver.wrapped.csc
    @test b.kkt.linear_solver.inner === getfield(b.kkt.linear_solver.wrapped, :inner)
    @test hasproperty(a.kkt.linear_solver, :csc) && !hasproperty(a.kkt.linear_solver, :tril)
    @test MadNLP.LinearSolverBarrier(a.kkt.linear_solver) === a.kkt.linear_solver
    @test MadNLP.solve!(a).status == MadNLP.solve!(b).status == MadNLP.SOLVE_SUCCEEDED
    @test a.obj_val ≈ b.obj_val
end

@testset "bound_mult_init_val" begin
    nlp = MadNLPTests.HS15Model()
    solver = MadNLP.MadNLPSolver(nlp; print_level=MadNLP.ERROR, bound_mult_init_val=1e-4)
    MadNLP.initialize!(solver)
    @test all(==(1e-4), MadNLP.get_zl_r(solver))
    @test all(==(1e-4), MadNLP.get_zu_r(solver))
    solver = MadNLP.MadNLPSolver(nlp; print_level=MadNLP.ERROR, bound_mult_init_val=1e-4)
    MadNLP.solve!(solver)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
end

@testset "MadNLP scaling" begin
    MadNLPTests.test_scaling()
end

@testset "Max optimization problem" begin
    MadNLPTests.test_max_problem()
end

@testset "Fixed variables" begin
    nlp = MadNLPTests.HS15Model()
    solver = MadNLPSolver(nlp; print_level=MadNLP.ERROR)
    MadNLP.solve!(solver)
    @test isa(solver.cb.fixed_handler, MadNLP.NoFixedVariables)

    # Fix first variable:
    nlp.meta.lvar[1] = 0.5
    solver_sparse = MadNLP.MadNLPSolver(nlp; callback=MadNLP.SparseCallback, print_level=MadNLP.ERROR)
    sol_sparse = MadNLP.solve!(solver_sparse)
    @test length(solver_sparse.ind_fixed) == 1
    @test isa(solver_sparse.cb.fixed_handler, MadNLP.MakeParameter)
    @test solver_sparse.n == 3 # fixed variables are removed

    solver_dense = MadNLP.MadNLPSolver(nlp; callback=MadNLP.DenseCallback, print_level=MadNLP.ERROR)
    sol_dense = MadNLP.solve!(solver_dense)
    @test length(solver_dense.ind_fixed) == 1
    @test isa(solver_dense.cb.fixed_handler, MadNLP.MakeParameter)
    @test solver_dense.n == 4 # fixed variables are frozen

    @test sol_dense.iter == sol_sparse.iter
    @test sol_dense.objective == sol_sparse.objective
    @test sol_dense.solution == sol_sparse.solution
    @test sol_dense.multipliers == sol_sparse.multipliers
    @test sol_dense.multipliers_L == sol_sparse.multipliers_L
    @test sol_dense.multipliers_U == sol_sparse.multipliers_U
end

@testset "MadNLP warmstart" begin
    nlp = MadNLPTests.HS15Model()
    x0 = NLPModels.get_x0(nlp)
    y0 = NLPModels.get_y0(nlp)

    solver = MadNLP.MadNLPSolver(nlp; print_level=MadNLP.ERROR)
    @test solver.status == MadNLP.INITIAL
    MadNLP.solve!(solver; x=x0, y=y0)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
    # Update barrier term and solve again
    MadNLP.solve!(solver; x=x0, y=y0, mu_init=1e-5)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
end


@testset "NLS problem" begin
    nlp = MadNLPTests.NLSModel()
    solver = MadNLPSolver(nlp; print_level=MadNLP.ERROR)
    MadNLP.solve!(solver)
    @test solver.status == MadNLP.SOLVE_SUCCEEDED
end

@testset "MadNLP callback allocations" begin
    nlp = MadNLPTests.HS15Model()
    solver = MadNLPSolver(nlp)
    MadNLP.initialize!(solver)
    kkt = solver.kkt
    x, f, c = solver.x, solver.f, solver.c
    # Precompile
    MadNLP.eval_f_wrapper(solver, x)
    MadNLP.eval_grad_f_wrapper!(solver, f, x)
    MadNLP.eval_cons_wrapper!(solver, c, x)
    MadNLP.eval_jac_wrapper!(solver, kkt, x)
    MadNLP.eval_lag_hess_wrapper!(solver, kkt, x, solver.y)

    n_allocs = @allocated MadNLP.eval_f_wrapper(solver, x)
    @test n_allocs == 0
    n_allocs = @allocated MadNLP.eval_grad_f_wrapper!(solver, f, x)
    @test n_allocs == 0
    n_allocs = @allocated MadNLP.eval_cons_wrapper!(solver, c, x)
    @test n_allocs == 0
    n_allocs = @allocated MadNLP.eval_jac_wrapper!(solver, kkt, x)
    @test n_allocs == 0
    n_allocs = @allocated MadNLP.eval_lag_hess_wrapper!(solver, kkt, x, solver.y)
    @test n_allocs == 0
end

@testset "MadNLP timings" begin
    nlp = MadNLPTests.HS15Model()
    solver = MadNLPSolver(nlp)
    MadNLP.initialize!(solver)
    time_callbacks = MadNLP.timing_callbacks(solver)
    @test isa(time_callbacks, NamedTuple)
    time_linear_solver = MadNLP.timing_linear_solver(solver)
    @test isa(time_linear_solver, NamedTuple)
    time_madnlp = MadNLP.timing_madnlp(solver)
    @test isa(time_madnlp.time_linear_solver, NamedTuple)
    @test isa(time_madnlp.time_callbacks, NamedTuple)
end

@testset "MadNLP profiling counters" begin
    nlp = MadNLPTests.HS15Model()
    solver = MadNLPSolver(nlp; print_level = MadNLP.ERROR)
    stats = MadNLP.solve!(solver)
    cnt = solver.cnt
    @test stats.status == MadNLP.SOLVE_SUCCEEDED
    @test isempty(cnt.timer.starts)
    eval_times = (cnt.eval_obj_time, cnt.eval_grad_time, cnt.eval_cons_time, cnt.eval_jac_time, cnt.eval_hess_time)
    @test all(>(0), eval_times)
    @test cnt.build_kkt_time > 0 && cnt.factorization_time > 0 && cnt.solve_time > 0
    @test cnt.triangular_solve_time > 0 && cnt.kkt_mul_time > 0
    # the regions are nested, so the parts add up to at most the totals
    tol = 1.0e-9
    @test sum(eval_times) <= cnt.eval_function_time + tol
    @test cnt.build_kkt_time + cnt.symbolic_time + cnt.factorization_time + cnt.solve_time <= cnt.linear_solver_time + tol
    @test cnt.symbolic_cnt == 0 && cnt.symbolic_time >= 0   # the default linear solver analyzes on its own
    @test cnt.triangular_solve_time + cnt.kkt_mul_time <= cnt.solve_time + tol
    @test cnt.kkt_mul_cnt == cnt.backsolve_cnt
    @test cnt.triangular_solve_cnt >= cnt.backsolve_cnt >= cnt.k
    @test cnt.factorization_cnt >= cnt.k
    # each phase is timed without the evaluations and linear algebra inside it, so the parts
    # add up to at most the solve time
    phases = (
        cnt.initialize_time, cnt.convergence_time, cnt.barrier_time, cnt.step_setup_time,
        cnt.inertia_time, cnt.line_search_time, cnt.update_time, cnt.restoration_time,
    )
    @test all(>=(-tol), phases)
    @test cnt.convergence_time > 0 && cnt.line_search_time > 0 && cnt.update_time > 0
    @test cnt.init_time + cnt.eval_function_time + cnt.linear_solver_time + sum(phases) <= cnt.total_time + tol
    @test cnt.region_depth == 0 && isempty(cnt.phases)
end

@testset "Adaptive barrier" begin
    nlp = MadNLPTests.HS15Model(; x0=[1.0, 1.0])
    ref = madnlp(nlp; print_level = MadNLP.ERROR)
    for barrier in [
        MadNLP.LOQOUpdate(),
        MadNLP.QualityFunctionUpdate(),
        MadNLP.QualityFunctionUpdate(; globalization=false),
    ]
        results = madnlp(nlp; print_level = MadNLP.ERROR, barrier=barrier)
        @test results.status == MadNLP.SOLVE_SUCCEEDED
        @test results.objective ≈ ref.objective
        @test results.solution ≈ ref.solution
        @test results.multipliers ≈ ref.multipliers
    end
end

@testset "Adaptive barrier ($T)" for T in (Float32, Float128)
    nlp = MadNLPTests.HS15Model(; T=T, x0=T[1, 1])
    tol = T == Float32 ? T(1e-4) : T(1e-8)
    for barrier in [
        MadNLP.MonotoneUpdate(),
        MadNLP.LOQOUpdate{T}(),
        MadNLP.QualityFunctionUpdate{T}(),
    ]
        solver = MadNLPSolver(
            nlp;
            tol=tol,
            callback=MadNLP.SparseCallback,
            kkt_system=MadNLP.SparseKKTSystem,
            linear_solver=LDLSolver,
            print_level=MadNLP.ERROR,
            barrier=barrier,
        )
        @test solver.opt.barrier isa MadNLP.AbstractBarrierUpdate{T}
        @test solver.opt.barrier.mu_min == T(barrier.mu_min)

        results = MadNLP.solve!(solver)
        @test results.status == MadNLP.SOLVE_SUCCEEDED
        @test eltype(results.solution) == T
    end
end

@testset "SparseUnreducedKKTSystem ($T)" for T in (Float32, Float128)
    nlp = MadNLPTests.HS15Model(; T=T, x0=T[1, 1])
    solver = MadNLPSolver(
        nlp;
        tol=T == Float32 ? T(1e-4) : T(1e-8),
        callback=MadNLP.SparseCallback,
        kkt_system=MadNLP.SparseUnreducedKKTSystem,
        linear_solver=LDLSolver,
        print_level=MadNLP.ERROR,
    )
    @test eltype(solver.kkt.pr_diag) == T
    @test eltype(solver.kkt.hess) == T
    results = MadNLP.solve!(solver)
    @test results.status == MadNLP.SOLVE_SUCCEEDED
    @test eltype(results.solution) == T
end

# Maximize -f(x), where f is the objective of the wrapped minimization problem.
struct NegatedModel{T, VT, M <: NLPModels.AbstractNLPModel{T, VT}} <: NLPModels.AbstractNLPModel{T, VT}
    inner::M
    meta::NLPModels.NLPModelMeta{T, VT}
    counters::NLPModels.Counters
end
NegatedModel(inner; kwargs...) = NegatedModel(
    inner,
    NLPModels.NLPModelMeta(inner.meta; minimize = false, kwargs...),
    NLPModels.Counters(),
)
NLPModels.obj(nlp::NegatedModel, x::AbstractVector) = -NLPModels.obj(nlp.inner, x)
NLPModels.grad!(nlp::NegatedModel, x::AbstractVector, g::AbstractVector) = (NLPModels.grad!(nlp.inner, x, g); g .*= -1)
NLPModels.cons!(nlp::NegatedModel, x::AbstractVector, c::AbstractVector) = NLPModels.cons!(nlp.inner, x, c)
NLPModels.jac_structure!(nlp::NegatedModel, I::AbstractVector, J::AbstractVector) = NLPModels.jac_structure!(nlp.inner, I, J)
NLPModels.jac_coord!(nlp::NegatedModel, x::AbstractVector, J::AbstractVector) = NLPModels.jac_coord!(nlp.inner, x, J)
NLPModels.jtprod!(nlp::NegatedModel, x::AbstractVector, v::AbstractVector, Jtv::AbstractVector) = NLPModels.jtprod!(nlp.inner, x, v, Jtv)
NLPModels.hess_structure!(nlp::NegatedModel, I::AbstractVector, J::AbstractVector) = NLPModels.hess_structure!(nlp.inner, I, J)
function NLPModels.hess_coord!(nlp::NegatedModel, x::AbstractVector, y::AbstractVector, H::AbstractVector; obj_weight = 1.0)
    return NLPModels.hess_coord!(nlp.inner, x, y, H; obj_weight = -obj_weight)
end
NLPModels.jac_dense!(nlp::NegatedModel, x, J) = NLPModels.jac_dense!(nlp.inner, x, J)
NLPModels.hess_dense!(nlp::NegatedModel, x, y, H; obj_weight = 1.0) = NLPModels.hess_dense!(nlp.inner, x, y, H; obj_weight = -obj_weight)

@testset "Issue #660: sign of the multipliers for a maximization problem" begin
    # x1 <= 0.5 is active at the solution of HS15: fixing x1 = 0.5 does not change it.
    for (lvar, uvar) in (([-Inf, -Inf], [0.5, Inf]), ([0.5, -Inf], [0.5, Inf]))
        nlp_min = MadNLPTests.HS15Model()
        nlp_min.meta.lvar .= lvar
        nlp_min.meta.uvar .= uvar
        nlp_max = NegatedModel(nlp_min)
        sol_min = madnlp(nlp_min; print_level=MadNLP.ERROR)
        sol_max = madnlp(nlp_max; print_level=MadNLP.ERROR)
        @test sol_min.status == sol_max.status == MadNLP.SOLVE_SUCCEEDED
        @test sol_max.objective ≈ -sol_min.objective
        @test sol_max.solution ≈ sol_min.solution
        @test sol_max.multipliers ≈ -sol_min.multipliers
        @test sol_max.multipliers_L ≈ -sol_min.multipliers_L
        @test sol_max.multipliers_U ≈ -sol_min.multipliers_U
        # Stationarity of the problem as written: ∇f + Jᵀy - zl + zu = 0
        for (nlp, sol) in ((nlp_min, sol_min), (nlp_max, sol_max))
            x = sol.solution
            res = NLPModels.grad(nlp, x) + NLPModels.jac(nlp, x)' * sol.multipliers -
                sol.multipliers_L + sol.multipliers_U
            @test maximum(abs, res) <= 1e-6
        end
    end
end

@testset "Issue #430" begin
    # Test MadNLP is working with bound_relax_factor=0
    nlp = MadNLPTests.HS15Model()
    solver = MadNLPSolver(nlp; bound_relax_factor=0.0, print_level=MadNLP.ERROR)
    stats = MadNLP.solve!(solver)
    @test stats.status == MadNLP.SOLVE_SUCCEEDED
end

@kwdef struct UserCallback <: MadNLP.AbstractUserCallback
    counter::Base.RefValue{Int} = Ref(0)
end

function (cb::UserCallback)(solver::MadNLP.AbstractMadNLPSolver, mode)
    cb.counter[] += 1
    return solver.cnt.k <= 3
end

@testset "User-defined callback termination" begin
    nlp = MadNLPTests.HS15Model()
    cb = UserCallback()
    solver = MadNLPSolver(nlp; print_level = MadNLP.ERROR, intermediate_callback=cb)
    stats = MadNLP.solve!(solver)
    @test stats.status == MadNLP.USER_REQUESTED_STOP
    @test solver.cnt.k == 4
    @test cb.counter[] == 5
end

@testset "Warn on option ignore" begin
    pipe = Pipe()
    redirect_stdout(pipe) do
        MadNLPSolver(MadNLPTests.HS15Model(); fake_option = true)
    end
    @test readline(pipe) == "The following options are ignored: "
    @test readline(pipe) == " - fake_option"
end

@testset "Restoration converged at a feasible point" begin
    # robust! entered at the solution of a feasible problem converges at a feasible point.
    function solved()
        solver = MadNLPSolver(MadNLPTests.HS15Model(; x0 = [1.0, 1.0]); print_level = MadNLP.ERROR)
        @test MadNLP.solve!(solver).status == MadNLP.SOLVE_SUCCEEDED
        solver.opt.max_iter = 2000
        return solver
    end

    solver = solved()
    @test MadNLP.robust!(solver) == MadNLP.REGULAR
    @test solver.RR.n_feasible_returns == 1

    # the limit applies to one solve
    MadNLP.reinitialize!(solver)
    @test solver.RR.n_feasible_returns == 0

    # past the limit, such a phase ends the solve
    solver = solved()
    MadNLP.initialize_robust_restorer!(solver)
    solver.RR.n_feasible_returns = MadNLP.MAX_FEASIBLE_RETURNS
    @test MadNLP.robust!(solver) == MadNLP.INFEASIBLE_PROBLEM_DETECTED
end

@testset "Slack reset" begin
    nlp = MadNLPTests.HS15Model(; x0 = [1.0, 1.0])
    results = madnlp(nlp; print_level = MadNLP.ERROR, slack_reset = true)
    @test results.status == MadNLP.SOLVE_SUCCEEDED
    @test results.objective ≈ madnlp(nlp; print_level = MadNLP.ERROR).objective

    solver = MadNLPSolver(nlp; print_level = MadNLP.ERROR, slack_reset = true)
    MadNLP.solve!(solver)
    xs = MadNLP.slack(MadNLP.get_x_trial(solver))
    c = MadNLP.get_c_trial(solver)
    cs = view(c, MadNLP.get_ind_ineq(solver))
    s0 = copy(xs)

    # a slack below g(x) moves up to it, when the rows hold
    cs[1] = 1.0e-3
    MadNLP.reset_slacks!(solver)
    @test xs[1] ≈ s0[1] + 1.0e-3
    @test cs[1] == 0

    # nothing moves when a row is violated
    copyto!(xs, s0)
    cs .= 0
    cs[1] = -1.0 - s0[1] - 1.0e-3
    MadNLP.reset_slacks!(solver)
    @test xs == s0
end

@testset "Barrier decrease after a tiny step" begin
    function mu_after(tiny)
        solver = MadNLPSolver(MadNLPTests.HS15Model(; x0 = [1.0, 1.0]); print_level = MadNLP.ERROR)
        MadNLP.initialize!(solver)
        mu = MadNLP.get_mu(solver)
        # a barrier sub-problem far from solved
        MadNLP.set_inf_pr!(solver, 1.0e3)
        solver.cnt.tiny_step = tiny
        MadNLP._update_monotone!(solver.opt.barrier, solver, 1.0)
        return MadNLP.get_mu(solver) / mu, solver.cnt.tiny_step
    end
    @test mu_after(false) == (1.0, false)
    ratio, flag = mu_after(true)
    @test ratio < 1
    @test !flag

    # the flag does not outlive the iteration under an adaptive barrier, nor a resolve
    nlp = MadNLPTests.HS15Model(; x0 = [1.0, 1.0])
    solver = MadNLPSolver(nlp; print_level = MadNLP.ERROR, barrier = MadNLP.QualityFunctionUpdate(1.0e-8, 10.0))
    @test MadNLP.solve!(solver).status == MadNLP.SOLVE_SUCCEEDED
    @test !solver.cnt.tiny_step
    solver.cnt.tiny_step = true
    MadNLP.reinitialize!(solver)
    @test !solver.cnt.tiny_step
end      
      
# min (x1 - 3)^4 + x2^2 subject to x1 + x2 = 1 written twice: the Jacobian is rank deficient
struct RedundantEqualityModel <: NLPModels.AbstractNLPModel{Float64, Vector{Float64}}
    meta::NLPModels.NLPModelMeta{Float64, Vector{Float64}}
    counters::NLPModels.Counters
end
RedundantEqualityModel() = RedundantEqualityModel(
    NLPModels.NLPModelMeta(2; ncon = 2, nnzj = 4, nnzh = 2, x0 = [-5.0, 9.0], lcon = [1.0, 1.0], ucon = [1.0, 1.0]),
    NLPModels.Counters(),
)
NLPModels.obj(::RedundantEqualityModel, x::AbstractVector) = (x[1] - 3)^4 + x[2]^2
function NLPModels.grad!(::RedundantEqualityModel, x::AbstractVector, g::AbstractVector)
    g[1] = 4 * (x[1] - 3)^3
    g[2] = 2 * x[2]
    return g
end
NLPModels.cons!(::RedundantEqualityModel, x::AbstractVector, c::AbstractVector) = (c .= x[1] + x[2]; c)
function NLPModels.jac_structure!(::RedundantEqualityModel, I::AbstractVector, J::AbstractVector)
    I .= [1, 1, 2, 2]
    J .= [1, 2, 1, 2]
    return I, J
end
NLPModels.jac_coord!(::RedundantEqualityModel, x::AbstractVector, vals::AbstractVector) = (vals .= 1.0; vals)
function NLPModels.hess_structure!(::RedundantEqualityModel, I::AbstractVector, J::AbstractVector)
    I .= [1, 2]
    J .= [1, 2]
    return I, J
end
function NLPModels.hess_coord!(::RedundantEqualityModel, x, y, vals::AbstractVector; obj_weight = 1.0)
    vals[1] = 12 * (x[1] - 3)^2 * obj_weight
    vals[2] = 2 * obj_weight
    return vals
end

@testset "Dual regularization without Hessian perturbation" begin
    solver = MadNLPSolver(RedundantEqualityModel(); print_level = MadNLP.ERROR)
    results = MadNLP.solve!(solver)
    @test results.status == MadNLP.SOLVE_SUCCEEDED
    @test sum(results.solution) ≈ 1 atol = 1.0e-6
    # the dual block needed regularization at every iteration, so the Jacobian is taken as degenerate
    @test solver.inertia_corrector.jac_degenerate
    # and the Hessian was never perturbed
    @test solver.del_w_last == 0

    # a full-rank Jacobian is not taken as degenerate, on the augmented and the condensed system
    for kkt_system in (MadNLP.SparseKKTSystem, MadNLP.SparseCondensedKKTSystem)
        nlp = MadNLP.SparseWrapperModel(Array, MadNLPTests.HS15Model(; x0 = [1.0, 1.0]))
        solver = MadNLPSolver(nlp; print_level = MadNLP.ERROR, kkt_system)
        @test MadNLP.solve!(solver).status == MadNLP.SOLVE_SUCCEEDED
        @test !solver.inertia_corrector.jac_degenerate
    end

    # a failed Cholesky factorization of the condensed system is not a singular dual block
    if Base.USE_GPL_LIBS
        nlp = MadNLP.SparseWrapperModel(Array, MadNLPTests.HS15Model(; x0 = [1.0, 1.0]))
        reference = madnlp(nlp; print_level = MadNLP.ERROR)
        solver = MadNLPSolver(
            nlp; print_level = MadNLP.ERROR,
            kkt_system = MadNLP.SparseCondensedKKTSystem, linear_solver = MadNLP.CHOLMODSolver,
        )
        results = MadNLP.solve!(solver)
        @test results.status == MadNLP.SOLVE_SUCCEEDED
        @test !solver.inertia_corrector.jac_degenerate
        @test results.solution ≈ reference.solution atol = 1.0e-6
    end
end


# counts the tentative watchdog steps of a solve
struct WatchdogSteps <: MadNLP.AbstractUserCallback
    count::Base.RefValue{Int}
end
(cb::WatchdogSteps)(solver, mode) = (MadNLP.get_ftype(solver) == "w" && (cb.count[] += 1); true)

@testset "Watchdog line search" begin
    nlp = MadNLPTests.HS15Model(; x0 = [1.0, 1.0])
    on = madnlp(nlp; print_level = MadNLP.ERROR)
    off = madnlp(nlp; print_level = MadNLP.ERROR, watchdog = false)
    @test on.status == off.status == MadNLP.SOLVE_SUCCEEDED
    @test on.objective ≈ off.objective

    # a watchdog started at every iteration still reaches the same solution
    for trigger in (0, 1)
        r = madnlp(nlp; print_level = MadNLP.ERROR, watchdog_shortened_iter_trigger = trigger)
        @test r.status == MadNLP.SOLVE_SUCCEEDED
        @test r.objective ≈ off.objective atol = 1.0e-6
    end

    # tentative watchdog steps are taken and the solve still reaches the solution
    steps = WatchdogSteps(Ref(0))
    nlp_far = MadNLPTests.HS15Model(; x0 = [-2.0, 1.0])
    r = madnlp(nlp_far; print_level = MadNLP.ERROR, watchdog_shortened_iter_trigger = 0, intermediate_callback = steps)
    @test r.status == MadNLP.SOLVE_SUCCEEDED
    @test steps.count[] > 0
    @test r.objective ≈ madnlp(nlp_far; print_level = MadNLP.ERROR, watchdog = false).objective atol = 1.0e-6

    # the reference is restored exactly
    solver = MadNLPSolver(nlp; print_level = MadNLP.ERROR, watchdog = true, watchdog_shortened_iter_trigger = 0)
    @test MadNLP.solve!(solver).status == MadNLP.SOLVE_SUCCEEDED
    wd = MadNLP.WatchdogState(solver)
    MadNLP.save_watchdog_iterate!(solver, wd)
    # the reference values follow μ: at the saved μ they are unchanged
    varphi_ref, varphi_d_ref = wd.varphi_ref, wd.varphi_d_ref
    MadNLP.update_watchdog_reference!(wd, MadNLP.get_mu(solver))
    @test wd.varphi_ref ≈ varphi_ref
    @test wd.varphi_d_ref ≈ varphi_d_ref
    x = copy(MadNLP.full(MadNLP.get_x(solver)))
    y = copy(MadNLP.get_y(solver))
    MadNLP.full(MadNLP.get_x(solver)) .+= 1.0
    MadNLP.get_y(solver) .+= 1.0
    MadNLP.restore_watchdog_iterate!(solver, wd)
    @test MadNLP.full(MadNLP.get_x(solver)) == x
    @test MadNLP.get_y(solver) == y

    # a filter reset after the save (as by a change of μ) survives the rollback
    MadNLP.save_watchdog_iterate!(solver, wd)
    push!(MadNLP.get_filter(solver), (1.0, 1.0))
    empty!(MadNLP.get_filter(solver))
    push!(MadNLP.get_filter(solver), (MadNLP.get_theta_max(solver), -Inf))
    MadNLP.restore_watchdog_iterate!(solver, wd)
    @test MadNLP.get_filter(solver) == [(MadNLP.get_theta_max(solver), -Inf)]
end


@testset "Barrier parameter floor" begin
    # μ stops at tol / (barrier_tol_factor + 1) when mu_min is smaller
    @test MadNLP.get_mu(1.0e-9, 1.0e-11, 0.2, 1.5, 1.0e-8, 10.0) ≈ 1.0e-8 / 11
    @test MadNLP.get_mu(1.0e-9, 1.0e-6, 0.2, 1.5, 1.0e-8, 10.0) == 1.0e-6
    @test MadNLP.get_mu(1.0, 1.0e-11, 0.2, 1.5, 1.0e-8, 10.0) == 0.2
    # with a loose tol, the floor stays at the default mu_min
    @test MadNLP.get_mu(1.0e-6, 1.0e-11, 0.2, 1.5, 1.0e-3, 10.0) ≈ 1.0e-4 / 11
end
      
@testset "Divergence test on the primal variables" begin
    # From x0 = 0, the termination measure of HS15 reaches about 3e4 while |x| stays below 1.3:
    # the divergence test looks at the variables only, as Ipopt does.
    solver = MadNLPSolver(MadNLPTests.HS15Model(); print_level = MadNLP.ERROR, diverging_iterates_tol = 1e3)
    @test MadNLP.solve!(solver).status == MadNLP.SOLVE_SUCCEEDED
    solver = MadNLPSolver(MadNLPTests.HS15Model(); print_level = MadNLP.ERROR, diverging_iterates_tol = 1.0)
    @test MadNLP.solve!(solver).status == MadNLP.DIVERGING_ITERATES
end

@testset "Original constraint violation" begin
    solver = MadNLPSolver(MadNLPTests.HS15Model(; x0 = [1.0, 1.0]); print_level = MadNLP.ERROR)
    @test MadNLP.solve!(solver).status == MadNLP.SOLVE_SUCCEEDED
    c = MadNLP.get_c(solver)
    cs = view(c, MadNLP.get_ind_ineq(solver))
    s = MadNLP.slack(MadNLP.get_x(solver))

    # a slack moved away from g(x) inside the bounds on a row with no multiplier: a slack
    # residual, no violation
    y = view(MadNLP.get_y(solver), MadNLP.get_ind_ineq(solver))
    y .= 0
    s .+= 1.0e-3
    cs .-= 1.0e-3
    @test MadNLP.get_inf_pr(c) >= 1.0e-3
    @test MadNLP.get_inf_pr_orig(solver) < 1.0e-6

    # with a multiplier the residual counts, weighted by it
    y .= 2.0
    @test MadNLP.get_inf_pr_orig(solver) ≈ 2.0e-3
    y .= 0

    # g(x) below its lower bound: a violation
    cs .-= 2.0
    @test MadNLP.get_inf_pr_orig(solver) > 1.0
end
      
@testset "Filter margins" begin
    filter = Tuple{Float64, Float64}[]
    MadNLP.augment_filter!(filter, 2.0, 3.0, 0.1, 0.25)
    @test filter[1] == (1.8, 2.5)
end

@testset "Instances of a solver" begin
    solver = MadNLPSolver(MadNLPTests.HS15Model(); print_level = MadNLP.ERROR)
    # a solver of one problem is its own instance
    @test MadNLP.instances(solver) === (solver,)
    @test MadNLP.batch_size(solver) == 1
    # the solve loop sweeps over the instances until none is running; a sweep of a solver in
    # the regular phase is one iteration
    MadNLP.set_status!(solver, MadNLP.initialize!(solver))
    @test MadNLP.is_running(solver)
    MadNLP.sweep!(solver)
    @test solver.cnt.k == 1
    while MadNLP.is_running(solver)
        MadNLP.sweep!(solver)
    end
    stats = MadNLP.MadNLPExecutionStats(solver)
    MadNLP.update!(stats, solver)
    reference = madnlp(MadNLPTests.HS15Model(); print_level = MadNLP.ERROR)
    @test stats.status == reference.status
    @test stats.iter == reference.iter
    @test stats.solution == reference.solution
    @test stats.objective == reference.objective
    # checking the instances of a single solver does not allocate
    running(s) = any(MadNLP.is_running, MadNLP.instances(s))
    running(solver)
    @test (@allocated running(solver)) == 0
end

# x / y at (0, 0): the objective is NaN at the starting point
function nan_objective_model()
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x, start = 0.0)
    MadNLPTests.@variable(m, y, start = 0.0)
    MadNLPTests.@objective(m, Min, x / y)
    return MadNLP.SparseWrapperModel(Array, MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m))
end

@testset "Batch of instances" begin
    models = [MadNLPTests.HS15Model(; x0 = x0) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])]
    same(a, b) = a.status == b.status && a.iter == b.iter && a.objective == b.objective &&
        a.solution == b.solution && a.multipliers == b.multipliers
    # options are built anew for every solve: a barrier rule passed as an option keeps the
    # state of the solve that used it
    for options in (
            () -> (;), () -> (; preset = MadNLP.ShiftedPreset), () -> (; preset = MadNLP.CondensedPreset),
            () -> (; barrier = MadNLP.LOQOUpdate()), () -> (; barrier = MadNLP.QualityFunctionUpdate()),
        )
        batch = MadNLPBatchSolver(models; print_level = MadNLP.ERROR, options()...)
        @test MadNLP.batch_size(batch) == 3
        @test MadNLP.instances(batch) === batch.instances
        # each instance has its own state, that of a barrier rule passed as an option included
        @test batch.instances[1].opt.barrier !== batch.instances[2].opt.barrier
        # each instance follows its own solve, bit for bit
        results = solve!(batch)
        @test all(same(result, madnlp(model; print_level = MadNLP.ERROR, options()...)) for (model, result) in zip(models, results))
    end
    @test all(splat(same), zip(madnlp(models; print_level = MadNLP.ERROR), [madnlp(m; print_level = MadNLP.ERROR) for m in models]))
    # an exception stops the instance that raised it only, with the status of its own solve
    mixed = [models[1], nan_objective_model(), models[2]]
    results = madnlp(mixed; print_level = MadNLP.ERROR)
    @test results[2].status == madnlp(mixed[2]; print_level = MadNLP.ERROR).status
    @test results[2].status in (MadNLP.INVALID_NUMBER_OBJECTIVE, MadNLP.INVALID_NUMBER_GRADIENT)
    @test same(results[1], madnlp(models[1]; print_level = MadNLP.ERROR))
    @test same(results[3], madnlp(models[2]; print_level = MadNLP.ERROR))
    @test_throws ArgumentError MadNLPBatchSolver(similar(models, 0))
end

@testset "Batch model" begin
    models = [MadNLPTests.HS15Model(; x0 = x0) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])]
    bm = MadNLP.BatchedModels(models)
    B = length(models)
    @test NLPModels.get_nbatch(bm) == B && bm.meta.nvar == 2 && bm.meta.ncon == 2
    @test bm.meta.x0 == reduce(hcat, NLPModels.get_x0.(models))
    @test all(MadNLP.instance_model(bm, b) === models[b] for b in 1:B)
    # the batch evaluations evaluate each model, column by column
    X = [1.0 -0.5 2.0; 0.5 1.5 -1.0]
    Y = [0.3 -1.0 2.0; 1.5 0.2 -0.7]
    w = [1.0, 0.5, 2.0]
    @test NLPModels.obj!(bm, X, zeros(B)) == [NLPModels.obj(m, X[:, b]) for (b, m) in enumerate(models)]
    @test NLPModels.grad!(bm, X, zeros(2, B)) == reduce(hcat, [NLPModels.grad(m, X[:, b]) for (b, m) in enumerate(models)])
    @test NLPModels.cons!(bm, X, zeros(2, B)) == reduce(hcat, [NLPModels.cons(m, X[:, b]) for (b, m) in enumerate(models)])
    nnzj, nnzh = bm.meta.nnzj, bm.meta.nnzh
    @test NLPModels.jac_coord!(bm, X, zeros(nnzj, B)) == reduce(hcat, [NLPModels.jac_coord(m, X[:, b]) for (b, m) in enumerate(models)])
    @test NLPModels.hess_coord!(bm, X, Y, w, zeros(nnzh, B)) ==
        reduce(hcat, [NLPModels.hess_coord(m, X[:, b], Y[:, b]; obj_weight = w[b]) for (b, m) in enumerate(models)])
    @test NLPModels.jac_structure!(bm, zeros(Int, nnzj), zeros(Int, nnzj)) == NLPModels.jac_structure(models[1])
    # a batch model solves as the vector of its instances
    same(a, b) = a.status == b.status && a.iter == b.iter && a.objective == b.objective && a.solution == b.solution
    @test all(splat(same), zip(madnlp(bm; print_level = MadNLP.ERROR), madnlp(models; print_level = MadNLP.ERROR)))
    # the models of a batch have one structure
    @test_throws ArgumentError MadNLP.BatchedModels([models[1], nan_objective_model()])
end

function infeasible_jump_model()
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x[1:2], start = 1.0)
    MadNLPTests.@constraint(m, x[1]^2 + x[2]^2 <= 1.0)
    MadNLPTests.@constraint(m, x[1] + x[2] >= 3.0)
    MadNLPTests.@objective(m, Min, x[1]^2 - x[2]^2)
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

function nonconvex_jump_model()
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x[1:2], start = 0.1)
    MadNLPTests.@constraint(m, x[1]^2 + x[2]^2 <= 2.0)
    MadNLPTests.@objective(m, Min, -x[1]^2 - 2 * x[2]^2 + x[1])
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

@testset "Batch linear solver" begin
    # the scheduler runs the requests of its tasks together, once every task waits or has finished
    scheduler = MadNLP.BatchScheduler()
    record!(log, items) = push!(log, collect(items))
    rounds = Vector{Int}[]
    MadNLP.run_tasks!(scheduler, 1:3) do i
        foreach(_ -> MadNLP.request!(record!, scheduler, rounds, i), 1:i)
    end
    @test sort.(rounds) == [[1, 2, 3], [2, 3], [3]]
    # one call per kind of request in each round
    calls = Any[]
    first!(log, items) = push!(log, (:first, collect(items)))
    second!(log, items) = push!(log, (:second, collect(items)))
    MadNLP.run_tasks!(scheduler, 1:2) do i
        MadNLP.request!(i == 1 ? first! : second!, scheduler, calls, i)
        MadNLP.request!(i == 1 ? second! : first!, scheduler, calls, i)
    end
    @test length(calls) == 4 && Set(calls) == Set([(:first, [1]), (:second, [2]), (:second, [1]), (:first, [2])])
    # an exception stops the task that raised it; the others finish, then it is rethrown
    failing!(log, items) = error("failed")
    finished = Int[]
    @test_throws ErrorException MadNLP.run_tasks!(scheduler, 1:2) do i
        i == 1 && MadNLP.request!(failing!, scheduler, nothing, i)
        push!(finished, i)
    end
    @test finished == [2]
    # outside of run_tasks!, a request runs at once
    once = Vector{Int}[]
    MadNLP.request!(record!, scheduler, once, 7)
    @test once == [[7]]

    # with a batch linear solver, each instance follows its own solve, bit for bit: here with
    # inertia corrections (nonconvex) and the restoration phase (infeasible)
    models = [
        MadNLPTests.HS15Model(; x0 = [1.0, 1.0]), MadNLPTests.HS15Model(; x0 = [-2.0, 1.0]),
        nonconvex_jump_model(), infeasible_jump_model(),
    ]
    # isequal: NaN equals NaN, for the instance whose objective is not finite
    same(a, b) = a.status == b.status && a.iter == b.iter && isequal(a.objective, b.objective) &&
        isequal(a.solution, b.solution) && isequal(a.multipliers, b.multipliers)
    for options in (
            () -> (;), () -> (; preset = MadNLP.ShiftedPreset), () -> (; preset = MadNLP.CondensedPreset),
            () -> (; barrier = MadNLP.QualityFunctionUpdate()),
        )
        batch = MadNLPBatchSolver(models; batch_linear_solver = MadNLP.LoopBatchSolver, print_level = MadNLP.ERROR, options()...)
        @test batch.linear_solver isa MadNLP.LoopBatchSolver{Float64}
        @test length(batch.linear_solver.solvers) >= length(models)
        results = solve!(batch)
        @test all(same(result, madnlp(model; print_level = MadNLP.ERROR, options()...)) for (model, result) in zip(models, results))
    end
    @test madnlp(models[4]; print_level = MadNLP.ERROR).status == MadNLP.INFEASIBLE_PROBLEM_DETECTED
    # a member solves a vector or a matrix of right-hand sides as its own solver does
    A = [4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]
    loop = MadNLP.LoopBatchSolver{Float64}(MadNLP.BatchScheduler())
    member = MadNLP.add_member!(loop, MadNLP.LapackCPUSolver, A; opt = MadNLP.default_options(MadNLP.LapackCPUSolver))
    MadNLP.factorize!(member)
    b = [1.0, 2.0, 3.0]
    B = [1.0 0.0; 2.0 1.0; 3.0 -1.0]
    @test MadNLP.solve_linear_system!(member, copy(b)) ≈ A \ b
    @test MadNLP.solve_linear_system!(member, copy(B)) ≈ A \ B
    # an exception stops the instance that raised it only
    mixed = [models[1], nan_objective_model(), models[3]]
    results = madnlp(mixed; batch_linear_solver = MadNLP.LoopBatchSolver, print_level = MadNLP.ERROR)
    @test all(same(result, madnlp(model; print_level = MadNLP.ERROR)) for (model, result) in zip(mixed, results))
end

# A batch model that is not a BatchedModels: it forwards the batch API to one, so its instances
# are evaluated through the batch API.
struct ForwardingBatchModel{T, MT, M <: NLPModels.AbstractBatchNLPModel{T, MT}} <: NLPModels.AbstractBatchNLPModel{T, MT}
    inner::M
    meta::NLPModels.BatchNLPModelMeta{T, MT}
end
ForwardingBatchModel(inner::NLPModels.AbstractBatchNLPModel) = ForwardingBatchModel(inner, inner.meta)
NLPModels.obj!(m::ForwardingBatchModel, bx::AbstractMatrix, bf::AbstractVector) = NLPModels.obj!(m.inner, bx, bf)
NLPModels.grad!(m::ForwardingBatchModel, bx::AbstractMatrix, bg::AbstractMatrix) = NLPModels.grad!(m.inner, bx, bg)
NLPModels.cons!(m::ForwardingBatchModel, bx::AbstractMatrix, bc::AbstractMatrix) = NLPModels.cons!(m.inner, bx, bc)
NLPModels.jac_coord!(m::ForwardingBatchModel, bx::AbstractMatrix, bj::AbstractMatrix) = NLPModels.jac_coord!(m.inner, bx, bj)
NLPModels.hess_coord!(m::ForwardingBatchModel, bx::AbstractMatrix, by::AbstractMatrix, w::AbstractVector, bh::AbstractMatrix) =
    NLPModels.hess_coord!(m.inner, bx, by, w, bh)
NLPModels.jac_structure!(m::ForwardingBatchModel, rows::AbstractVector, cols::AbstractVector) =
    NLPModels.jac_structure!(m.inner, rows, cols)
NLPModels.hess_structure!(m::ForwardingBatchModel, rows::AbstractVector, cols::AbstractVector) =
    NLPModels.hess_structure!(m.inner, rows, cols)

# a maximization problem with a fixed variable (`fixed`) and bounds
function fixed_max_jump_model(fixed, start)
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, -3 <= x[1:2] <= 4, start = start)
    MadNLPTests.@variable(m, z == fixed)
    MadNLPTests.@constraint(m, x[1] + x[2] + z <= 3.0)
    MadNLPTests.@constraint(m, x[1] * x[2] == z)
    MadNLPTests.@objective(m, Max, -(x[1] - 1)^2 - (x[2] - z)^2 + z * x[1])
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

@testset "Batch storage" begin
    # isequal: NaN equals NaN, for an instance whose objective is not finite
    same(a, b) = a.status == b.status && a.iter == b.iter && isequal(a.objective, b.objective) &&
        isequal(a.solution, b.solution) && isequal(a.multipliers, b.multipliers)
    started(model, x0) = (model.meta.x0 .= x0; model)
    starts = ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])
    B = length(starts)
    # MadNLPTests.HS15Model declares a dense Jacobian and Hessian
    dense = [MadNLPTests.HS15Model(; x0 = x0) for x0 in starts]
    hs15 = [MadNLP.MadNLPCore.HS15Model(; x0 = x0) for x0 in starts]
    # instances with inertia corrections (nonconvex) and with the restoration phase (infeasible)
    nonconvex = [started(nonconvex_jump_model(), x0) for x0 in ([0.1, 0.1], [0.5, -0.3], [-0.2, 0.4])]
    infeasible = [started(infeasible_jump_model(), x0) for x0 in ([1.0, 1.0], [0.5, 2.0], [2.0, 0.5])]

    # each instance of a batch model follows its own solve, bit for bit
    for models in (hs15, dense, nonconvex, infeasible), batch_linear_solver in (nothing, MadNLP.LoopBatchSolver),
            options in ((;), (; preset = MadNLP.ShiftedPreset), (; preset = MadNLP.CondensedPreset))
        batch = MadNLPBatchSolver(MadNLP.BatchedModels(models); batch_linear_solver, print_level = MadNLP.ERROR, options...)
        @test batch.model isa MadNLP.BatchedModels && batch.storage isa MadNLP.BatchStorage
        @test all(instance.nlp isa MadNLP.BatchInstanceModel{Float64, Vector{Float64}} for instance in batch.instances)
        @test isconcretetype(eltype(batch.instances))
        @test (batch.linear_solver === nothing) == (batch_linear_solver === nothing)
        @test (batch.instances[1].kkt isa MadNLP.DenseCondensedKKTSystem) == (models === dense)
        results = solve!(batch)
        @test all(same(result, madnlp(model; print_level = MadNLP.ERROR, options...)) for (model, result) in zip(models, results))
    end
    @test any(r -> r.status == MadNLP.INFEASIBLE_PROBLEM_DETECTED, madnlp(MadNLP.BatchedModels(infeasible); print_level = MadNLP.ERROR))
    # with the vectors of the inertia-free regularization
    options = (; inertia_correction_method = MadNLP.InertiaFree, print_level = MadNLP.ERROR)
    @test all(splat(same), zip(madnlp(MadNLP.BatchedModels(nonconvex); options...), [madnlp(model; options...) for model in nonconvex]))
    # a batch of models has no batch model and no storage
    batch = MadNLPBatchSolver(hs15; print_level = MadNLP.ERROR)
    @test batch.model === nothing && batch.storage === nothing

    # the vectors of the instances are the columns of the arrays of the storage
    vectors = (
        s -> MadNLP.full(s.x), s -> MadNLP.primal(s.x), s -> MadNLP.variable(s.x), s -> MadNLP.slack(s.x),
        s -> s.y, s -> s.c, s -> s.kkt.pr_diag, s -> s.kkt.du_diag, s -> s.kkt.l_diag, s -> MadNLP.full(s.d),
        s -> MadNLP.dual(s.d), s -> MadNLP.dual_lb(s.d), s -> s.cb.con_scale,
    )
    # with the values of the compressed matrices of the sparse KKT systems
    sparse = (vectors..., s -> s.kkt.hess, s -> s.kkt.jac, s -> s.kkt.hess_com.nzval, s -> s.kkt.aug_com.nzval)
    coo = (sparse..., s -> s.kkt.aug_raw.V, s -> s.kkt.jac_com.nzval)
    condensed = (sparse..., s -> s.kkt.jt_csc.nzval)
    for (models, vectors, options) in (
            (dense, vectors, (;)), (hs15, coo, (;)), (hs15, condensed, (; preset = MadNLP.CondensedPreset)),
            (hs15, coo, (; preset = MadNLP.ShiftedPreset)),
            (hs15, coo, (; inertia_correction_method = MadNLP.InertiaFree)),
            (hs15, coo, (; kkt_system = MadNLP.SparseUnreducedKKTSystem, linear_solver = MadNLP.LDLSolver)),
        )
        batch = MadNLPBatchSolver(MadNLP.BatchedModels(models); print_level = MadNLP.ERROR, options...)
        storage = batch.storage
        for vector in vectors
            a1 = vector(batch.instances[1])
            A = MadNLP.batch_array(storage, a1)
            @test A isa AbstractMatrix{Float64} && size(A) == (length(a1), B)
            for (b, instance) in enumerate(batch.instances)
                a = vector(instance)
                @test a isa Vector{Float64}
                @test pointer(a) == pointer(view(A, :, b))
                A[end, b] = 100.0 + b
                @test a[end] == 100.0 + b
                a[1] = -100.0 - b
                @test A[1, b] == -100.0 - b
            end
        end
        # a whole vector is a slot of the storage reshaped, a part of one is a view of its rows
        @test MadNLP.batch_array(storage, batch.instances[1].y) isa Matrix{Float64}
        @test MadNLP.batch_array(storage, MadNLP.dual(batch.instances[1].d)) isa SubArray
        in_coo = hasproperty(batch.instances[1].kkt, :aug_raw) # the diagonals are parts of the values of the KKT matrix
        @test MadNLP.batch_array(storage, batch.instances[1].kkt.du_diag) isa (in_coo ? SubArray : Matrix{Float64})
        models === dense || @test MadNLP.batch_array(storage, batch.instances[1].kkt.aug_com.nzval) isa Matrix{Float64}
        # a view of a vector by indices is the view of the rows of its matrix at these indices,
        # of a whole vector (x_lr in the primal vector) or of a part of one (dx_lr in the step)
        for rows in (s -> s.x_lr, s -> s.zu_r, s -> s.dx_lr)
            A = MadNLP.batch_array(storage, rows(batch.instances[1]))
            @test A isa SubArray && size(A) == (length(rows(batch.instances[1])), B)
            for (b, instance) in enumerate(batch.instances)
                A[:, b] .= 200.0 .+ b .+ (1:size(A, 1))
                @test rows(instance) == 200.0 .+ b .+ (1:size(A, 1))
            end
        end
        # only the vectors of the first instance that are in the storage have a matrix
        @test_throws ArgumentError MadNLP.batch_array(storage, batch.instances[2].y)
        @test_throws ArgumentError MadNLP.batch_array(storage, zeros(2))
        @test size(MadNLP.batch_array(storage, Float64[])) == (0, B)
        # once the instances are built, their models allocate ordinary arrays
        @test_throws ArgumentError MadNLP.batch_array(storage, MadNLP.create_array(batch.instances[1].nlp, 2))
        @test_throws ArgumentError MadNLP.build_instance!(() -> nothing, storage, 1)
    end
    # after the solve too: the columns of the matrix of the primal variables are the solutions
    for models in (hs15, dense)
        batch = MadNLPBatchSolver(MadNLP.BatchedModels(models); print_level = MadNLP.ERROR)
        X = MadNLP.batch_array(batch.storage, MadNLP.variable(batch.instances[1].x))
        Y = MadNLP.batch_array(batch.storage, batch.instances[1].y)
        results = solve!(batch)
        @test all(X[:, b] == results[b].solution for b in 1:B)
        @test all(pointer(view(X, :, b)) == pointer(MadNLP.variable(batch.instances[b].x)) for b in 1:B)
        @test all(Y[:, b] == batch.instances[b].y for b in 1:B)
        @test all(same(result, madnlp(model; print_level = MadNLP.ERROR)) for (model, result) in zip(models, results))
    end

    # the instances of a batch have one structure: the same bounds are infinite, the same
    # variables fixed, the same constraints equalities
    bounded(f!) = (m = MadNLP.MadNLPCore.HS15Model(); f!(m.meta); m)
    @test_throws ArgumentError MadNLPBatchSolver(MadNLP.BatchedModels([hs15[1], bounded(meta -> meta.uvar[2] = 1.0)]))
    @test_throws ArgumentError MadNLPBatchSolver(MadNLP.BatchedModels([hs15[1], bounded(meta -> meta.lcon[1] = -Inf)]))
    @test_throws ArgumentError madnlp(MadNLP.BatchedModels([bounded(meta -> meta.lvar[1] = 0.5), hs15[1]]))
    ranged = [bounded(meta -> meta.ucon[1] = ucon) for ucon in (2.0, 1.0)] # the second one is an equality
    @test_throws ArgumentError MadNLPBatchSolver(MadNLP.BatchedModels(ranged))
    @test MadNLPBatchSolver(MadNLP.BatchedModels([ranged[1], bounded(meta -> meta.ucon[1] = 3.0)]); print_level = MadNLP.ERROR) isa MadNLPBatchSolver
    # the instances allocate vectors of the same lengths in the same order
    bm = MadNLP.BatchedModels(hs15)
    for lengths in ((3, 5), (3,), (3, 4, 1))
        storage = MadNLP.BatchStorage(bm)
        i1, i2 = MadNLP.batch_instances(bm, storage)
        @test_throws ArgumentError MadNLP.build_instance!(() -> nothing, storage, 2)
        v = MadNLP.build_instance!(() -> map(n -> MadNLP.create_array(i1, n), (3, 4)), storage, 1)
        @test length.(v) == (3, 4) && size(MadNLP.batch_array(storage, v[2])) == (4, B)
        @test_throws ArgumentError MadNLP.build_instance!(() -> map(n -> MadNLP.create_array(i2, n), lengths), storage, 2)
    end

    # a batch model that is not a BatchedModels is evaluated through the batch API, in
    # coordinates (so with a sparse KKT system, whatever its models declare)
    for models in (hs15, nonconvex, infeasible)
        fm = ForwardingBatchModel(MadNLP.BatchedModels(models))
        batch = MadNLPBatchSolver(fm; print_level = MadNLP.ERROR)
        @test batch.model === fm && all(instance.nlp.inner isa MadNLP.BatchColumnModel for instance in batch.instances)
        @test all(same(result, madnlp(model; print_level = MadNLP.ERROR)) for (model, result) in zip(models, solve!(batch)))
        # between two evaluations, the points of the batch are the starting points
        @test batch.instances[1].nlp.inner.scratch.x == fm.meta.x0
        @test all(splat(same), zip(madnlp(fm; print_level = MadNLP.ERROR), madnlp(models; print_level = MadNLP.ERROR)))
    end
    batch = MadNLPBatchSolver(ForwardingBatchModel(MadNLP.BatchedModels(dense)); print_level = MadNLP.ERROR)
    @test batch.instances[1].kkt isa MadNLP.SparseKKTSystem
    @test all(r -> r.status == MadNLP.SOLVE_SUCCEEDED, solve!(batch))
    # fixed variables and a maximization: each instance equals its single solve, through the
    # models of the batch and through the batch API, whose model has no product with the
    # transposed Jacobian (the multipliers of the fixed variables need one)
    same_nan(a, b) = a.status == b.status && a.iter == b.iter && isequal(a.objective, b.objective) &&
        isequal(a.solution, b.solution) && isequal(a.multipliers, b.multipliers) &&
        isequal(a.multipliers_L, b.multipliers_L) && isequal(a.multipliers_U, b.multipliers_U)
    fixed_models() = [fixed_max_jump_model(fixed, start) for (fixed, start) in ((0.5, 0.2), (1.0, -0.4), (0.25, 1.5))]
    singles = [madnlp(m; print_level = MadNLP.ERROR) for m in fixed_models()]
    @test all(r.status == MadNLP.SOLVE_SUCCEEDED for r in singles)
    @test all(splat(same_nan), zip(madnlp(MadNLP.BatchedModels(fixed_models()); print_level = MadNLP.ERROR), singles))
    no_products = let inner = MadNLP.BatchedModels(fixed_models())
        meta = NLPModels.BatchNLPModelMeta{Float64, Matrix{Float64}}(
            inner.meta.nbatch, inner.meta.nvar; x0 = inner.meta.x0, lvar = inner.meta.lvar, uvar = inner.meta.uvar,
            ncon = inner.meta.ncon, y0 = inner.meta.y0, lcon = inner.meta.lcon, ucon = inner.meta.ucon,
            nnzj = inner.meta.nnzj, nnzh = inner.meta.nnzh, minimize = inner.meta.minimize,
            jprod_available = false, jtprod_available = false, hprod_available = false,
        )
        ForwardingBatchModel(inner, meta)
    end
    @test all(splat(same_nan), zip(madnlp(no_products; print_level = MadNLP.ERROR), singles))
    # the batch API with the instances running as tasks (a batch linear solver)
    @test all(splat(same_nan), zip(madnlp(no_products; batch_linear_solver = MadNLP.LoopBatchSolver, print_level = MadNLP.ERROR), singles))
    # batch_array needs a vector of the storage or a contiguous part that is an array itself
    stored = MadNLPBatchSolver(MadNLP.BatchedModels(fixed_models()); print_level = MadNLP.ERROR)
    y1 = MadNLP.get_y(stored.instances[1])
    @test size(MadNLP.batch_array(stored.storage, y1)) == (length(y1), 3)
    @test_throws ArgumentError MadNLP.batch_array(stored.storage, view(y1, 1:1:2))
    # a view by indices gives the rows of the matrix at these indices
    @test MadNLP.batch_array(stored.storage, view(y1, [2, 1])) == MadNLP.batch_array(stored.storage, y1)[[2, 1], :]
end

# x1 x2 / (x1^2 + x2^2) is NaN at the origin: an instance that starts there fails. With `c = 3`
# the constraints have no common point: the instance goes to the restoration phase.
function masked_jump_model(c, x0)
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, x[i = 1:2], start = x0[i])
    MadNLPTests.@constraint(m, x[1]^2 + x[2]^2 <= 1.0)
    MadNLPTests.@constraint(m, x[1] + x[2] >= c)
    MadNLPTests.@objective(m, Min, x[1]^2 - x[2]^2 + 0.1 * x[1] * x[2] / (x[1]^2 + x[2]^2))
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

# A maximization problem with a fixed variable.
function fixed_max_jump_model(x0)
    m = MadNLPTests.Model()
    MadNLPTests.@variable(m, -2 <= x[i = 1:4] <= 2, start = x0[i])
    MadNLPTests.fix(x[2], 0.7; force = true)
    MadNLPTests.@constraint(m, x[1]^2 + x[2] * x[3] + x[4] <= 2.0)
    MadNLPTests.@constraint(m, x[1] * x[4] + x[3] == 0.5)
    MadNLPTests.@objective(m, Max, x[1] * x[2] - (x[1] - 1)^2 - x[2] * x[3]^2 - (x[4] - 0.3)^4)
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

# A problem without inequality: with bounds, with an equality constraint, or with neither.
function small_jump_model(x0; bounds::Bool = false, equality::Bool = false)
    m = MadNLPTests.Model()
    if bounds
        MadNLPTests.@variable(m, 0.5 <= x[i = 1:3] <= 4, start = x0[i])
    else
        MadNLPTests.@variable(m, x[i = 1:3], start = x0[i])
    end
    equality && MadNLPTests.@constraint(m, x[1] + x[2]^2 + x[3] == 2.0)
    MadNLPTests.@objective(m, Min, (x[1] - 1)^2 + (x[2] - 2)^4 + x[1] * x[2] + (x[3] + x[1])^2)
    return MadNLPTests.NLPModelsJuMP.MathOptNLPModel(m)
end

# A model whose Hessian evaluation throws once `fail[]` is set.
struct FailingHessianModel{T, M <: NLPModels.AbstractNLPModel{T, Vector{T}}} <: NLPModels.AbstractNLPModel{T, Vector{T}}
    inner::M
    meta::NLPModels.NLPModelMeta{T, Vector{T}}
    counters::NLPModels.Counters
    fail::Base.RefValue{Bool}
end
FailingHessianModel(inner) = FailingHessianModel(inner, inner.meta, NLPModels.Counters(), Ref(false))
NLPModels.obj(m::FailingHessianModel, x::AbstractVector) = NLPModels.obj(m.inner, x)
NLPModels.grad!(m::FailingHessianModel, x::AbstractVector, g::AbstractVector) = NLPModels.grad!(m.inner, x, g)
NLPModels.cons!(m::FailingHessianModel, x::AbstractVector, c::AbstractVector) = NLPModels.cons!(m.inner, x, c)
NLPModels.jac_structure!(m::FailingHessianModel, I::AbstractVector{T}, J::AbstractVector{T}) where {T} =
    NLPModels.jac_structure!(m.inner, I, J)
NLPModels.jac_coord!(m::FailingHessianModel, x::AbstractVector, J::AbstractVector) = NLPModels.jac_coord!(m.inner, x, J)
NLPModels.hess_structure!(m::FailingHessianModel, I::AbstractVector{T}, J::AbstractVector{T}) where {T} =
    NLPModels.hess_structure!(m.inner, I, J)
function NLPModels.hess_coord!(m::FailingHessianModel{T}, x, y, H::AbstractVector; obj_weight = one(T)) where {T}
    m.fail[] && error("the Hessian of this model is not available")
    return NLPModels.hess_coord!(m.inner, x, y, H; obj_weight)
end

using LinearAlgebra: axpy!, norm
using Random: MersenneTwister

# The callback of the instances of a batch: records the instance and the iteration of each
# call, and returns `continues(instance, iteration)`. One type for all functions `continues`, so
# that the solvers of the instances are compiled once.
struct InstanceCallback <: MadNLP.AbstractUserCallback
    calls::Vector{Tuple{Int, Int}}
    continues::Function
end
function (cb::InstanceCallback)(solver::MadNLP.AbstractMadNLPSolver, mode)
    push!(cb.calls, (solver.nlp.index, solver.cnt.k))
    return cb.continues(solver.nlp.index, solver.cnt.k)::Bool
end

@testset "Batched stages" begin
    # The batched stages run the operations of the stages of one instance on the matrices of the
    # storage. On `Array`s their elementwise operations and their maxima over the rows give the
    # results of the loop over the instances bit for bit, so the tests compare with `isequal`
    # (NaN equals NaN, 0.0 differs from -0.0). Two operations of one instance are BLAS calls:
    # - the step of the constraint multipliers, an `axpy!` that no broadcast reproduces on every
    #   processor (BLAS rounds its vectorized part, or all of it, with fused multiply-adds): on
    #   `Array`s the batched stage calls `axpy!` on the columns, and the broadcast for other
    #   arrays is tested apart below;
    # - the 1-norms of the multipliers in `get_sd` and `get_sc`, sums that the reduction over
    #   the rows of a matrix adds in another order than `norm(v, 1)`. They scale `inf_du` and
    #   `inf_compl` when the multipliers are larger than `s_max` on average: these two scalars
    #   are compared within the rounding of the sums (`scaled` below), and the sums are tested
    #   apart below.
    same(a, b) = a.status == b.status && a.iter == b.iter && isequal(a.objective, b.objective) &&
        isequal(a.solution, b.solution) && isequal(a.multipliers, b.multipliers)
    counts(cnt) = (cnt.k, cnt.con_jac_cnt, cnt.lag_hess_cnt, cnt.obj_grad_cnt, cnt.obj_cnt, cnt.con_cnt, cnt.acceptable_cnt)
    started(model, x0) = (model.meta.x0 .= x0; model)
    presets = ((;), (; preset = MadNLP.ShiftedPreset), (; preset = MadNLP.CondensedPreset))
    quiet = (; print_level = MadNLP.ERROR)
    hs15 = [MadNLPTests.HS15Model(; x0 = x0, dense = false) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])]
    # instances with inertia corrections (nonconvex) and with the restoration phase (infeasible)
    nonconvex = [started(nonconvex_jump_model(), x0) for x0 in ([0.1, 0.1], [0.5, -0.3], [-0.2, 0.4])]
    infeasible = [started(infeasible_jump_model(), x0) for x0 in ([1.0, 1.0], [0.5, 2.0], [2.0, 0.5])]
    # a maximization problem with a fixed variable, and a larger problem with one
    fixed_max = [fixed_max_jump_model(x0) for x0 in ([0.5, 0.5, 0.5, 0.5], [1.5, 0.0, -1.0, 0.2], [-1.0, 0.0, 1.0, 1.0])]
    chain = [
        started(MadNLP.PrecompileChainModel(100, Float64[]; fixed = true), 0.5 .+ a .* sin.(1:100))
            for a in (0.0, 0.3, 0.45, -0.2)
    ]
    # instances that finish at different iterations, one in the restoration phase, one that
    # fails at its starting point
    mixed = [
        masked_jump_model(c, x0) for (c, x0) in
            ((0.5, [1.0, 1.0]), (0.5, [0.6, 0.2]), (3.0, [1.0, 1.0]), (0.5, [0.0, 0.0]), (0.5, [30.0, -20.0]))
    ]
    families = (hs15, nonconvex, infeasible, fixed_max, chain, mixed)

    # End to end: the instances of a batch with batched stages follow the solves of the batch
    # that loops over its instances, and their own solves.
    for models in families, options in presets
        bm = MadNLP.BatchedModels(models)
        batched = MadNLPBatchSolver(bm; batch_stages = true, quiet..., options...)
        @test batched.stages isa MadNLP.BatchStages
        @test MadNLPBatchSolver(bm; batch_stages = false, quiet..., options...).stages === nothing
        handler = batched.instances[1].cb.fixed_handler
        @test (handler isa MadNLP.MakeParameter) == (models === fixed_max || models === chain)
        results = madnlp(bm; batch_stages = true, quiet..., options...)
        looped = madnlp(bm; batch_stages = false, quiet..., options...)
        singles = [madnlp(model; quiet..., options...) for model in models]
        @test all(splat(same), zip(results, looped))
        @test all(splat(same), zip(results, singles))
        @test all(counts(r.counters) == counts(l.counters) == counts(s.counters) for (r, l, s) in zip(results, looped, singles))
    end
    # without constraints, bounds or inequalities: some vectors of the instances are empty
    for kind in ((;), (; bounds = true), (; equality = true)), options in presets[[1, 3]]
        models = [small_jump_model(x0; kind...) for x0 in ([0.0, 0.0, 0.0], [3.0, -1.0, 2.0], [1.0, 1.0, 1.0])]
        results = madnlp(MadNLP.BatchedModels(models); batch_stages = true, quiet..., options...)
        @test all(same(result, madnlp(model; quiet..., options...)) for (model, result) in zip(models, results))
        @test all(r -> r.status == MadNLP.SOLVE_SUCCEEDED, results)
    end
    @test any(r -> r.status == MadNLP.INFEASIBLE_PROBLEM_DETECTED, madnlp(MadNLP.BatchedModels(mixed); batch_stages = true, quiet...))
    @test any(r -> r.status in (MadNLP.INVALID_NUMBER_OBJECTIVE, MadNLP.INVALID_NUMBER_GRADIENT), madnlp(MadNLP.BatchedModels(mixed); batch_stages = true, quiet...))
    # with a batch linear solver, and with the other treatments of the fixed variables and of
    # the equality constraints (those of the condensed KKT system without its preset)
    for options in (
            (; batch_linear_solver = MadNLP.LoopBatchSolver), (; fixed_variable_treatment = MadNLP.RelaxBound),
            (; kkt_system = MadNLP.SparseCondensedKKTSystem),
            (; barrier = MadNLP.MonotoneUpdate(), preset = MadNLP.CondensedPreset), (; nlp_scaling = false),
            (; jacobian_constant = true, hessian_constant = true, max_iter = 20),
        )
        results = madnlp(MadNLP.BatchedModels(fixed_max); batch_stages = true, quiet..., options...)
        @test all(splat(same), zip(results, madnlp(MadNLP.BatchedModels(fixed_max); batch_stages = false, quiet..., options...)))
    end

    # Stage by stage: after every sweep, the vectors and the scalars of the instances of the
    # batch with batched stages are those of the batch that loops over its instances.
    state(s) = (s.status, s.cnt.k, s.mu, s.tau, s.alpha, s.alpha_z, s.inf_pr, s.obj_val, counts(s.cnt)...)
    # inf_du and inf_compl: equal up to the rounding of the sums of sd and sc, of at most
    # length(y) + nlb + nub terms
    scaled(a, b) = all(
        isapprox(x, y; rtol = (a.m + a.nlb + a.nub) * eps(), nans = true) for (x, y) in ((a.inf_du, b.inf_du), (a.inf_compl, b.inf_compl))
    )
    start_all!(batch) = foreach(instance -> (MadNLP._reset_regions!(instance.cnt); MadNLP.guarded!(MadNLP.start!, instance)), batch.instances)
    for models in families, options in presets
        bm = MadNLP.BatchedModels(models)
        batched = MadNLPBatchSolver(bm; batch_stages = true, quiet..., options...)
        looped = MadNLPBatchSolver(bm; batch_stages = false, quiet..., options...)
        slots, reference = batched.storage.slots, looped.storage.slots
        # the two batches are built alike: the entries that their construction leaves undefined are made equal
        foreach(copyto!, reference, slots)
        start_all!(batched)
        start_all!(looped)
        @test all(splat(isequal), zip(slots, reference))
        sweeps, vectors_differ, scalars_differ, shared = 0, 0, 0, true
        while any(MadNLP.is_running, looped.instances)
            # the instances whose Jacobian this sweep evaluates, and the time of their evaluations
            regular = [b for (b, s) in enumerate(batched.instances) if s.status == MadNLP.REGULAR && s.cnt.k > 0]
            times = [batched.instances[b].cnt.eval_jac_time for b in regular]
            MadNLP.sweep!(batched)
            MadNLP.sweep!(looped)
            sweeps += 1
            # the time of a batched operation is shared between its instances (those that then
            # enter the restoration phase evaluate their Jacobian again)
            shares = [batched.instances[b].cnt.eval_jac_time - t for (b, t) in zip(regular, times)]
            shared &= all(>(0), shares)
            still = [share for (b, share) in zip(regular, shares) if batched.instances[b].cnt.restoration_cnt == 0]
            shared &= all(share -> isapprox(share, first(still); rtol = 1.0e-6), still)
            # the first sweep at which they differ, if any
            vectors_differ == 0 && !all(splat(isequal), zip(slots, reference)) && (vectors_differ = sweeps)
            scalars_differ == 0 && !all(isequal(state(a), state(b)) && scaled(a, b) for (a, b) in zip(batched.instances, looped.instances)) &&
                (scalars_differ = sweeps)
        end
        @test sweeps > 1 && !any(MadNLP.is_running, batched.instances)
        @test vectors_differ == 0
        @test scalars_differ == 0
        @test shared
    end

    # Masking: a batched stage leaves the vectors of the instances that it does not run as they
    # are (instances that have finished, that failed, or that are in the restoration phase).
    for options in presets
        batch = MadNLPBatchSolver(MadNLP.BatchedModels(mixed); batch_stages = true, quiet..., options...)
        B = length(mixed)
        columns(instances) = [reshape(slot, :, B)[:, b] for slot in batch.storage.slots, b in instances]
        start_all!(batch)
        untouched, checked, in_restoration = true, 0, false
        while any(MadNLP.is_running, batch.instances)
            # the stages of sweep!
            foreach(instance -> instance.cnt.ended = false, batch.instances)
            for stage! in (MadNLP.evaluate_stage!, MadNLP.direction_stage!, MadNLP.step_stage!, MadNLP.update_stage!)
                if stage! in (MadNLP.evaluate_stage!, MadNLP.update_stage!)
                    idle = [b for (b, s) in enumerate(batch.instances) if !(s.status == MadNLP.REGULAR && !s.cnt.ended)]
                    in_restoration |= any(b -> batch.instances[b].status in (MadNLP.RESTORE, MadNLP.ROBUST), idle)
                    before = columns(idle)
                    MadNLP.regular_stage!(stage!, batch)
                    untouched &= isequal(columns(idle), before)
                    checked += length(idle)
                else
                    MadNLP.regular_stage!(stage!, batch)
                end
            end
            MadNLP.foreach_instance(instance -> MadNLP.guarded!(MadNLP.restoration_step!, instance), batch)
        end
        @test untouched && checked > 0 && in_restoration
        statuses = [instance.status for instance in batch.instances]
        @test statuses == [madnlp(model; quiet..., options...).status for model in mixed]
        @test statuses[3] == MadNLP.INFEASIBLE_PROBLEM_DETECTED
        @test statuses[4] in (MadNLP.INVALID_NUMBER_OBJECTIVE, MadNLP.INVALID_NUMBER_GRADIENT)
        @test length(unique(instance.cnt.k for instance in batch.instances)) > 2
    end

    # The intermediate callback of each instance is called at the iterations of its own solve,
    # and stops that instance only.
    for options in presets[[1, 3]]
        logs = map((true, false)) do batch_stages
            callback = InstanceCallback(Tuple{Int, Int}[], (b, k) -> !(b == 2 && k == 3))
            results = madnlp(MadNLP.BatchedModels(hs15); batch_stages, intermediate_callback = callback, quiet..., options...)
            callback.calls, results
        end
        @test sort(logs[1][1]) == sort(logs[2][1])
        @test all(splat(same), zip(logs[1][2], logs[2][2]))
        @test logs[1][2][2].status == MadNLP.USER_REQUESTED_STOP && logs[1][2][2].iter == 3
        @test logs[1][2][1].status == MadNLP.SOLVE_SUCCEEDED
    end

    # An exception raised by an evaluation of the batch model stops the instance that raises it
    # only: the instances are then evaluated one by one, as in the loop over the instances.
    for options in presets[[1, 3]]
        outcomes = map((true, false)) do batch_stages
            models = [FailingHessianModel(MadNLPTests.HS15Model(; x0 = x0, dense = false)) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])]
            callback = InstanceCallback(Tuple{Int, Int}[], (b, k) -> (b == 2 && k == 2 && (models[2].fail[] = true); true))
            batch = MadNLPBatchSolver(
                MadNLP.BatchedModels(models); batch_stages, intermediate_callback = callback, rethrow_error = false, quiet..., options...,
            )
            results = solve!(batch)
            results, [counts(instance.cnt) for instance in batch.instances]
        end
        @test all(splat(same), zip(outcomes[1][1], outcomes[2][1]))
        @test outcomes[1][2] == outcomes[2][2]
        @test [r.status for r in outcomes[1][1]] == [MadNLP.SOLVE_SUCCEEDED, MadNLP.INTERNAL_ERROR, MadNLP.SOLVE_SUCCEEDED]
        @test outcomes[1][1][2].iter == 2
    end

    # A batch model that is evaluated through the batch API only: its instances evaluate the
    # batch with the points of the other instances at their starting points, and the batched
    # stages evaluate it at the iterates of all instances.
    for (models, options) in ((hs15, presets[1]), (hs15, presets[2]), (hs15, presets[3]), (nonconvex, presets[3]), (infeasible, presets[1]))
        fm = ForwardingBatchModel(MadNLP.BatchedModels(models))
        batch = MadNLPBatchSolver(fm; batch_stages = true, quiet..., options...)
        @test batch.stages !== nothing && all(instance.nlp.inner isa MadNLP.BatchColumnModel for instance in batch.instances)
        results = solve!(batch)
        @test all(same(result, madnlp(model; quiet..., options...)) for (model, result) in zip(models, results))
        @test all(splat(same), zip(results, madnlp(fm; batch_stages = false, quiet..., options...)))
        @test batch.instances[1].nlp.inner.scratch.x == fm.meta.x0
    end

    # The stages run batched by default on arrays that are not `Array`s only, and for the options
    # that the batched stages cover: otherwise the batch loops over its instances, and
    # `batch_stages = true` is an error.
    dense = [MadNLPTests.HS15Model(; x0 = x0) for x0 in ([1.0, 1.0], [-2.0, 1.0], [0.5, 3.0])]
    @test MadNLPBatchSolver(MadNLP.BatchedModels(hs15); quiet...).stages === nothing
    @test MadNLPBatchSolver(MadNLP.BatchedModels(dense); quiet...).stages === nothing
    @test all(r -> r.status == MadNLP.SOLVE_SUCCEEDED, madnlp(MadNLP.BatchedModels(dense); batch_stages = nothing, quiet...))
    @test_throws ArgumentError MadNLPBatchSolver(MadNLP.BatchedModels(dense); batch_stages = true, quiet...)
    @test_throws ArgumentError MadNLPBatchSolver(hs15; batch_stages = true, quiet...)
    @test MadNLPBatchSolver(hs15; batch_stages = false, quiet...).stages === nothing
    for unsupported in (
            (; kkt_system = MadNLP.SparseUnreducedKKTSystem, linear_solver = MadNLP.LDLSolver),
            (; kkt_system = MadNLP.ScaledSparseKKTSystem, linear_solver = MadNLP.LapackCPUSolver),
            (; hessian_approximation = MadNLP.CompactLBFGS),
            (; callback = MadNLP.DenseCallback, kkt_system = MadNLP.DenseKKTSystem, linear_solver = MadNLP.LapackCPUSolver),
        )
        @test_throws ArgumentError MadNLPBatchSolver(MadNLP.BatchedModels(hs15); batch_stages = true, quiet..., unsupported...)
        @test MadNLPBatchSolver(MadNLP.BatchedModels(hs15); quiet..., unsupported...).stages === nothing
    end

    # The operations on the matrices against those on the vectors of each instance.
    rng = MersenneTwister(1)
    n, B = 1000, 4
    mask = reshape([true, false, true, true], 1, B)
    # reductions: maxima bit for bit; the sums of the 1-norms within the bound on the rounding
    # errors of two sums of n nonnegative terms, n eps relative
    A1, A2 = randn(rng, n, B) .* exp.(3 .* randn(rng, n, B)), randn(rng, n, B)
    R = zeros(B, 3)
    MadNLP.reduce_columns!(R, 1, max, 0.0, abs, A1)
    MadNLP.reduce_columns!(R, 2, +, 0.0, abs, A1)
    MadNLP.reduce_columns!(R, 3, max, 0.0, MadNLP.dual_residual, A1, A2, A2 .^ 2, A1 .* A2)
    @test all(R[b, 1] == norm(A1[:, b], Inf) for b in 1:B)
    @test all(isapprox(R[b, 2], norm(A1[:, b], 1); rtol = n * eps()) for b in 1:B)
    @test all(R[b, 3] == MadNLP.get_inf_du(A1[:, b], A2[:, b], A2[:, b] .^ 2, A1[:, b] .* A2[:, b], 1.0) for b in 1:B)
    MadNLP.reduce_columns!(R, 1, max, 0.0, abs, zeros(0, B))
    @test all(iszero, R[:, 1])
    # the step of the constraint multipliers: on `Array`s the `axpy!` of each instance; the
    # broadcast for other arrays, called here on `Array`s, rounds each entry once (a fused
    # multiply-add where the processor has one) where `axpy!` rounds it once or twice
    batch = MadNLPBatchSolver(MadNLP.BatchedModels(chain); batch_stages = true, quiet...)
    stages, m = batch.stages, batch.instances[1].m
    push!(empty!(stages.active), 1, 2, 4)
    stages.mask_host .= [true, true, false, true]
    copyto!(stages.mask, stages.mask_host)
    D, Y0 = randn(rng, m, B), randn(rng, m, B)
    stages.scalars_host[1, :] .= (0.37, 1.0, 0.5, 1.0e-3)
    copyto!(stages.scalars, stages.scalars_host)
    Y, Yb = copy(Y0), copy(Y0)
    MadNLP.step_constraint_multipliers!(Y, D, stages)
    invoke(MadNLP.step_constraint_multipliers!, Tuple{AbstractMatrix, AbstractMatrix, MadNLP.BatchStages}, Yb, D, stages)
    for b in 1:B
        alpha = stages.scalars_host[1, b]
        expected = b == 3 ? Y0[:, b] : axpy!(alpha, D[:, b], Y0[:, b])
        @test isequal(Y[:, b], expected)
        b == 3 ? (@test isequal(Yb[:, b], expected)) :
            (@test all(abs.(Yb[:, b] .- expected) .<= eps() .* (abs.(Y0[:, b]) .+ abs.(alpha .* D[:, b]))))
    end
    # the transfer of COO values to CSC nonzeros, and the products with a sparse matrix and
    # with its adjoint, in the order of the operations on one instance
    I, J = rand(rng, 1:40, 300), rand(rng, 1:30, 300)
    coo = MadNLP.SparseMatrixCOO(40, 30, Int32.(I), Int32.(J), zeros(300))
    csc, csc_map = MadNLP.coo_to_csc(coo)
    V, X, Xt = randn(rng, 300, B), randn(rng, 30, B), randn(rng, 40, B)
    NZ = fill(NaN, length(csc.nzval), B)
    MadNLP.batch_coo_to_csc_values!(NZ, V, csc_map, mask)
    Y, Yt = fill(NaN, 45, B), fill(NaN, 30, B)
    MadNLP.batch_mul!(Y, MadNLP.sparse_rows(csc), NZ, X, mask)
    MadNLP.batch_mul!(Yt, MadNLP.sparse_rows(csc'), NZ, Xt, mask)
    for b in 1:B
        if mask[b]
            MadNLP.coo_to_csc_values!(csc.nzval, V[:, b], csc_map)
            @test isequal(NZ[:, b], csc.nzval)
            @test isequal(Y[1:40, b], csc * X[:, b]) && all(isnan, Y[41:45, b])
            @test isequal(Yt[:, b], csc' * Xt[:, b])
        else
            @test all(isnan, NZ[:, b]) && all(isnan, Y[:, b]) && all(isnan, Yt[:, b])
        end
    end
end
