# Batched interior-point solving: solve many NLPs sharing one sparsity pattern at once,
# packing per-instance data into the columns of `(dim, batch_size)` matrices. See
# `NOTES.md` for the design and the MadIPM.jl → MadNLP porting map.
#
# These files are `include`d directly into the `MadNLP` module (after `IPM.jl`), so
# batch methods extend MadNLP generics (`full`, `primal`, `create_kkt_system`, …) and
# reach IPM internals without qualification. The uniform-batch model contract comes from
# `NLPModels.AbstractBatchNLPModel` (batched `obj!`/`grad!`/`cons!`/`jac_coord!`/…).

include("utils.jl")
include("kkt_vectors.jl")
include("views.jl")
include("callback.jl")
include("eval.jl")
include("linear_solver.jl")
include("kkt.jl")
include("kkt_condensed.jl")
include("solver.jl")
include("restoration.jl")
include("single_adapter.jl")
# cuDSS GPU backend lives in lib/MadNLPGPU/ext/MadNLPGPUCUDAExt/batch_cudss.jl.
