# Transfer Tensor in POOL codebase

This repo now includes:

- `src/analytic/TransferTensorSolver.java`: exact min-plus DP over interval factors (transfer tensor style).
- `src/analytic/TransferTensorExample.java`: runnable 6-residue toy case with one skip edge `(2,5)`.
- `src/analytic/TransferTensorPoolBridgeBenchmark.java`: POOL-bridged benchmark using:
  - candidate generation from `myForKin` RDC roots,
  - sparse skip-edge factors from `myStericChecker`.

## Reusable POOL components (benchmark bridge)

1. Candidate generation from RDC equations
- Use `myForKin.computePhi(...)` and `myForKin.computePsi(...)` to generate per-residue candidate roots.
- This maps to the "discretize DOF" step in transfer tensor.

2. Steric clash scoring / hard constraints
- Use `myStericChecker.checkStericClash(myProtein)` for clash penalties and early rejection.
- For skip-edge factors, use local sub-fragment builds and convert clash to factor entries (`0` or `INF`, or soft penalty).

3. Forward kinematics / structure build
- Use `myProtein.buildProteinBackboneFromDihedrals(...)` to convert a recovered assignment into 3D coordinates.
- This is also the place for post-DP closure filtering (distance to C-terminal anchor).

4. RDC fitting term in objective
- Use `myAlignmentTensorEstimator.computeRdcSumOfSquaredDeviation(...)` or `computeRdcRmsd(...)`.
- In transfer tensor, these can be:
  - approximated as unary/local factors for DP; and/or
  - recomputed exactly in post-filtering/reranking of top solutions.

## Why this is still a benchmark-side prototype

`TransferTensorSolver` is exact for the factorization you provide, but integrating the full POOL physical model requires:

- defining skip-edge factor scopes from geometry reachability,
- precomputing sparse clash tensors for those scopes,
- wiring A*-style lower bound from a chain relaxation that matches your production scoring terms.

The current code gives the DP/tensor-contraction engine and a tested minimal example inside POOL's Java environment.

## Latest solver/runtime updates (this round)

1. Packed-state map auto policy
- `TransferTensorSolver.solve(...)` now supports property modes:
  - `-Dtt.experimentalPackedMap=true`: force packed path (if compatible),
  - `-Dtt.experimentalPackedMap=false`: force generic map path,
  - default `auto`: enable packed path only when heuristic predicts enough frontier size.
- Heuristic currently checks max bag size and estimated frontier state count (conservative threshold to avoid small-case regressions).

2. Packed-path hot loop optimization
- Replaced callback-based map iteration in `solveNibblePacked(...)` with direct slot iteration over the custom hash map.
- This removes per-entry callback dispatch overhead in the tight DP loop.

3. Validation snapshots
- `TransferTensorFairBenchmark` with `false/auto/true` confirms objective identity and shows `auto` avoids the worst regressions of always-on packed mode.
- `TransferTensorPoolBridgeBenchmark` (`EXPERIMENTS/1d3z_17_23`) still matches DFS objective exactly; runtime is improved from previous packed prototype but DFS remains faster on this short compact loop.
