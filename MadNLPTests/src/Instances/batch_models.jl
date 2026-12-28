# Vectors of models of one structure, the batches of the tests

# The example of Wächter and Biegler (2000). From x0 = (-2, 1, 1), with a = -1 and b = 1/2, the
# regular phase is stuck at an infeasible point and enters the restoration phase; the regular phase
# of other instances converges.
function restoration_models(scales = ones(4))
    data = ((-1.0, 0.5, [-2.0, 1.0, 1.0]), (1.0, 0.5, [-2.0, 1.0, 1.0]), (-1.0, 0.5, [3.0, 1.0, 1.0]), (-2.0, 1.0, [-2.0, 2.0, 1.0]))
    return map(collect(data), scales) do (a, b, x0), scale
        m = Model()
        @variable(m, x1, start = x0[1])
        @variable(m, x2 >= 0, start = x0[2])
        @variable(m, x3 >= 0, start = x0[3])
        @constraint(m, scale * (x1^2 - x2 + a) == 0)
        @constraint(m, x1 - x3 - b == 0)
        @objective(m, Min, x1)
        NLPModelsJuMP.MathOptNLPModel(m)
    end
end

# The disk and a half-plane, infeasible for c > sqrt(2): then the robust restoration phase and the
# feasibility rescue
function disk_model(c, x0, scale = 1.0)
    m = Model()
    @variable(m, x[i = 1:2], start = x0[i])
    @constraint(m, scale * (x[1]^2 + x[2]^2) <= scale)
    @constraint(m, x[1] + x[2] >= c)
    @objective(m, Min, x[1]^2 - x[2]^2 + 0.1 * x[1] * x[2] / (x[1]^2 + x[2]^2))
    return NLPModelsJuMP.MathOptNLPModel(m)
end
disk_models(scales = ones(4)) =
    [disk_model(c, x0, scale) for ((c, x0), scale) in zip(((1.0, [0.5, 0.5]), (3.0, [1.0, 1.0]), (1.2, [0.2, -0.3]), (3.0, [0.5, 2.0])), scales)]

# The Maratos example: from a point of the circle, the line search rejects the full step, and the
# second-order correction takes it
maratos_models() = map(range(0.2, 6.0; length = 5)) do t
    m = Model()
    @variable(m, x[i = 1:2], start = (cos(t), sin(t))[i])
    @constraint(m, x[1]^2 + x[2]^2 == 1)
    @objective(m, Min, 2 * (x[1]^2 + x[2]^2 - 1) - x[1])
    NLPModelsJuMP.MathOptNLPModel(m)
end

# A maximization with a fixed variable, whose value differs
fixed_max_models() = map([([0.5, 0.5, 0.5, 0.5], 0.7), ([1.5, 0.0, -1.0, 0.2], 0.4), ([-1.0, 0.0, 1.0, 1.0], 0.9)]) do (x0, x2)
    m = Model()
    @variable(m, -2 <= x[i = 1:4] <= 2, start = x0[i])
    fix(x[2], x2; force = true)
    @constraint(m, x[1]^2 + x[2] * x[3] + x[4] <= 2.0)
    @constraint(m, x[1] * x[4] + x[3] == 0.5)
    @objective(m, Max, x[1] * x[2] - (x[1] - 1)^2 - x[2] * x[3]^2 - (x[4] - 0.3)^4)
    NLPModelsJuMP.MathOptNLPModel(m)
end
