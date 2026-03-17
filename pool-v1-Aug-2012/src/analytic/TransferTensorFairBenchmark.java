package analytic;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Strictly fair benchmark:
 * - same domains
 * - same factors/objective
 * - same hard constraints (INF entries)
 * - only solver differs: POOL-style DFS vs Transfer Tensor DP
 */
public class TransferTensorFairBenchmark {

    private static final class Problem {
        final int[] domainSizes;
        final List<TransferTensorSolver.IntervalFactor> factors;
        final List<TransferTensorSolver.IntervalFactor>[] endingAt;

        @SuppressWarnings("unchecked")
        Problem(int[] domainSizes, List<TransferTensorSolver.IntervalFactor> factors) {
            this.domainSizes = domainSizes;
            this.factors = factors;
            this.endingAt = new List[domainSizes.length];
            for (int i = 0; i < domainSizes.length; i++) {
                this.endingAt[i] = new ArrayList<TransferTensorSolver.IntervalFactor>();
            }
            for (TransferTensorSolver.IntervalFactor f : factors) {
                this.endingAt[f.right()].add(f);
            }
        }
    }

    private static final class DfsStats {
        long nodes = 0;
        long leaves = 0;
    }

    private static final class DfsResult {
        final double bestScore;
        final int[] bestAssignment;
        final DfsStats stats;

        DfsResult(double bestScore, int[] bestAssignment, DfsStats stats) {
            this.bestScore = bestScore;
            this.bestAssignment = bestAssignment;
            this.stats = stats;
        }
    }

    public static void main(String[] args) {
        runCase("F1", 10, 4, new int[][] { { 1, 7 } }, 42, 5);
        runCase("F2", 12, 4, new int[][] { { 1, 9 }, { 3, 10 } }, 77, 5);
        runCase("F3", 12, 6, new int[][] { { 1, 9 } }, 99, 3);
    }

    private static void runCase(String name, int n, int k, int[][] skipEdges, int seed, int repeats) {
        Problem p = buildProblem(n, k, skipEdges, seed);
        double[][] h = buildChainLowerBoundFromFactors(p, n, k);

        // Warm-up
        TransferTensorSolver.solve(p.domainSizes, p.factors, h);
        dfsSolve(p);

        double[] dpTimes = new double[repeats];
        double[] dfsTimes = new double[repeats];
        double dpBest = Double.NaN;
        double dfsBest = Double.NaN;
        TransferTensorSolver.SolveStats dpStats = null;
        DfsStats dfsStats = null;

        for (int r = 0; r < repeats; r++) {
            long t0 = System.nanoTime();
            TransferTensorSolver.Result dp = TransferTensorSolver.solve(p.domainSizes, p.factors, h);
            long t1 = System.nanoTime();
            dpTimes[r] = (t1 - t0) / 1e6;
            dpBest = dp.bestScore;
            dpStats = dp.stats;

            long d0 = System.nanoTime();
            DfsResult dfs = dfsSolve(p);
            long d1 = System.nanoTime();
            dfsTimes[r] = (d1 - d0) / 1e6;
            dfsBest = dfs.bestScore;
            dfsStats = dfs.stats;
        }

        Arrays.sort(dpTimes);
        Arrays.sort(dfsTimes);
        double dpMed = dpTimes[dpTimes.length / 2];
        double dfsMed = dfsTimes[dfsTimes.length / 2];

        System.out.println("==== " + name + " n=" + n + " k=" + k + " ====");
        System.out.println("TransferTensor best=" + dpBest + " median_ms=" + dpMed
                + " states=" + dpStats.statesVisited + " transitions=" + dpStats.transitionsTried
                + " maxBag=" + dpStats.maxBagSize);
        System.out.println("POOL-style DFS best=" + dfsBest + " median_ms=" + dfsMed
                + " nodes=" + dfsStats.nodes + " leaves=" + dfsStats.leaves);
        System.out.println("Speedup (DFS/TT): " + (dfsMed / dpMed) + "x");
    }

    private static Problem buildProblem(int n, int k, int[][] skipEdges, int seed) {
        Random rng = new Random(seed);
        int[] domainSizes = new int[n];
        Arrays.fill(domainSizes, k);
        List<TransferTensorSolver.IntervalFactor> factors = new ArrayList<TransferTensorSolver.IntervalFactor>();

        for (int i = 0; i < n; i++) {
            double[] unary = new double[k];
            for (int a = 0; a < k; a++) {
                unary[a] = rng.nextDouble();
            }
            factors.add(TransferTensorSolver.unaryFactor(i, unary));
        }

        for (int i = 0; i < n - 1; i++) {
            double[][] pair = new double[k][k];
            for (int a = 0; a < k; a++) {
                for (int b = 0; b < k; b++) {
                    pair[a][b] = 0.2 + 1.3 * rng.nextDouble();
                }
            }
            factors.add(TransferTensorSolver.pairFactor(i, pair));
        }

        // Sparse hard clashes on interval factors.
        for (int e = 0; e < skipEdges.length; e++) {
            final int left = skipEdges[e][0];
            final int right = skipEdges[e][1];
            final int localSeed = seed * 131 + e * 17 + 3;
            factors.add(TransferTensorSolver.fromFunction(left, right, domainSizes, new TransferTensorSolver.LocalScorer() {
                public double score(int[] local) {
                    int h = localSeed;
                    for (int v : local) {
                        h = 31 * h + v + 7;
                    }
                    // ~12.5% infeasible tuples
                    if ((h & 7) == 0) {
                        return TransferTensorSolver.INF;
                    }
                    return 0.0;
                }
            }));
        }

        return new Problem(domainSizes, factors);
    }

    /**
     * Admissible A* lower bound from chain-only factors.
     */
    private static double[][] buildChainLowerBoundFromFactors(Problem p, int n, int k) {
        double[][] unary = new double[n][k];
        double[][][] pair = new double[n - 1][k][k];
        for (int i = 0; i < n; i++) {
            Arrays.fill(unary[i], 0.0);
        }
        for (int i = 0; i < n - 1; i++) {
            for (int a = 0; a < k; a++) {
                Arrays.fill(pair[i][a], 0.0);
            }
        }

        for (TransferTensorSolver.IntervalFactor f : p.factors) {
            if (f.left() == f.right()) {
                int i = f.left();
                for (int a = 0; a < k; a++) {
                    unary[i][a] += f.score(new int[] { a });
                }
            } else if (f.right() == f.left() + 1) {
                int i = f.left();
                for (int a = 0; a < k; a++) {
                    for (int b = 0; b < k; b++) {
                        pair[i][a][b] += f.score(new int[] { a, b });
                    }
                }
            }
        }
        return TransferTensorSolver.buildChainLowerBound(unary, pair);
    }

    private static DfsResult dfsSolve(Problem p) {
        int n = p.domainSizes.length;
        int[] assignment = new int[n];
        Arrays.fill(assignment, -1);
        DfsStats stats = new DfsStats();
        double[] best = new double[] { TransferTensorSolver.INF };
        int[] bestAsg = new int[n];
        dfsRec(0, assignment, p, 0.0, best, bestAsg, stats);
        return new DfsResult(best[0], bestAsg, stats);
    }

    private static void dfsRec(int i, int[] assignment, Problem p, double partial, double[] best, int[] bestAsg, DfsStats stats) {
        stats.nodes++;
        int n = p.domainSizes.length;
        if (i == n) {
            stats.leaves++;
            if (partial < best[0]) {
                best[0] = partial;
                System.arraycopy(assignment, 0, bestAsg, 0, n);
            }
            return;
        }

        for (int xi = 0; xi < p.domainSizes[i]; xi++) {
            assignment[i] = xi;
            double add = 0.0;
            boolean infeasible = false;
            for (TransferTensorSolver.IntervalFactor f : p.endingAt[i]) {
                int len = f.right() - f.left() + 1;
                int[] local = new int[len];
                for (int t = 0; t < len; t++) {
                    local[t] = assignment[f.left() + t];
                }
                double c = f.score(local);
                if (Double.isInfinite(c)) {
                    infeasible = true;
                    break;
                }
                add += c;
            }
            if (!infeasible) {
                double next = partial + add;
                if (next < best[0]) {
                    dfsRec(i + 1, assignment, p, next, best, bestAsg, stats);
                }
            }
            assignment[i] = -1;
        }
    }
}
