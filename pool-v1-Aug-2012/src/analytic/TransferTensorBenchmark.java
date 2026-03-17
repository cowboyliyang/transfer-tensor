package analytic;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * Synthetic speed benchmark for TransferTensorSolver vs brute force.
 */
public class TransferTensorBenchmark {

    private static final class Problem {
        final int[] domainSizes;
        final List<TransferTensorSolver.IntervalFactor> factors;
        final double[][] unary;
        final double[][][] pair;

        Problem(int[] domainSizes, List<TransferTensorSolver.IntervalFactor> factors, double[][] unary, double[][][] pair) {
            this.domainSizes = domainSizes;
            this.factors = factors;
            this.unary = unary;
            this.pair = pair;
        }
    }

    public static void main(String[] args) {
        runCase("A: n=10 k=4 skip=[2,8]", 10, 4, new int[][] { { 1, 7 } }, 123);
        runCase("B: n=12 k=4 skip=[2,10],[4,11]", 12, 4, new int[][] { { 1, 9 }, { 3, 10 } }, 456);
        runCase("C: n=12 k=6 skip=[2,10]", 12, 6, new int[][] { { 1, 9 } }, 789);
    }

    private static void runCase(String name, int n, int k, int[][] skipEdgesZeroBased, int seed) {
        Problem p = buildProblem(n, k, skipEdgesZeroBased, seed);
        double[][] h = TransferTensorSolver.buildChainLowerBound(p.unary, p.pair);

        long t0 = System.nanoTime();
        TransferTensorSolver.Result dp = TransferTensorSolver.solve(p.domainSizes, p.factors, h);
        long t1 = System.nanoTime();
        double dpMs = (t1 - t0) / 1e6;

        boolean bruteFeasible = Math.pow(k, n) <= 2_500_000.0;
        double bruteBest = Double.NaN;
        double bruteMs = Double.NaN;
        if (bruteFeasible) {
            long b0 = System.nanoTime();
            bruteBest = bruteForce(p.domainSizes, p.factors, 0, new int[n], TransferTensorSolver.INF);
            long b1 = System.nanoTime();
            bruteMs = (b1 - b0) / 1e6;
        }

        System.out.println("==== " + name + " ====");
        System.out.println("TransferTensor best: " + dp.bestScore + ", time(ms): " + dpMs
                + ", states: " + dp.stats.statesVisited + ", transitions: " + dp.stats.transitionsTried
                + ", maxBag: " + dp.stats.maxBagSize);
        if (bruteFeasible) {
            System.out.println("Bruteforce best: " + bruteBest + ", time(ms): " + bruteMs
                    + ", speedup: " + (bruteMs / dpMs) + "x");
        } else {
            System.out.println("Bruteforce skipped (k^n too large: " + Math.pow(k, n) + ")");
        }
    }

    private static Problem buildProblem(int n, int k, int[][] skipEdgesZeroBased, int seed) {
        Random rng = new Random(seed);
        int[] domainSizes = new int[n];
        for (int i = 0; i < n; i++) {
            domainSizes[i] = k;
        }

        double[][] unary = new double[n][k];
        double[][][] pair = new double[n - 1][k][k];
        for (int i = 0; i < n; i++) {
            for (int a = 0; a < k; a++) {
                unary[i][a] = rng.nextDouble() * 1.0;
            }
        }
        for (int i = 0; i < n - 1; i++) {
            for (int a = 0; a < k; a++) {
                for (int b = 0; b < k; b++) {
                    pair[i][a][b] = rng.nextDouble() * 1.5;
                }
            }
        }

        List<TransferTensorSolver.IntervalFactor> factors = new ArrayList<TransferTensorSolver.IntervalFactor>();
        for (int i = 0; i < n; i++) {
            factors.add(TransferTensorSolver.unaryFactor(i, unary[i]));
        }
        for (int i = 0; i < n - 1; i++) {
            factors.add(TransferTensorSolver.pairFactor(i, pair[i]));
        }

        for (int e = 0; e < skipEdgesZeroBased.length; e++) {
            final int l = skipEdgesZeroBased[e][0];
            final int r = skipEdgesZeroBased[e][1];
            final int edgeSeed = seed + 17 * (e + 1);
            factors.add(TransferTensorSolver.fromFunction(l, r, domainSizes, new TransferTensorSolver.LocalScorer() {
                private final Random localRng = new Random(edgeSeed);

                public double score(int[] local) {
                    // Sparse hard clash region: ~15% of tuples forbidden.
                    int hash = 0;
                    for (int v : local) {
                        hash = hash * 31 + v + 7;
                    }
                    localRng.setSeed(hash * 1315423911L + edgeSeed);
                    if (localRng.nextDouble() < 0.15) {
                        return TransferTensorSolver.INF;
                    }
                    return 0.0;
                }
            }));
        }

        return new Problem(domainSizes, factors, unary, pair);
    }

    private static double bruteForce(int[] domainSizes, List<TransferTensorSolver.IntervalFactor> factors, int idx, int[] assignment, double best) {
        if (idx == assignment.length) {
            double score = 0.0;
            for (TransferTensorSolver.IntervalFactor f : factors) {
                int len = f.right() - f.left() + 1;
                int[] local = new int[len];
                System.arraycopy(assignment, f.left(), local, 0, len);
                score += f.score(local);
                if (Double.isInfinite(score)) {
                    return best;
                }
            }
            return Math.min(best, score);
        }
        for (int v = 0; v < domainSizes[idx]; v++) {
            assignment[idx] = v;
            best = bruteForce(domainSizes, factors, idx + 1, assignment, best);
        }
        return best;
    }
}
