package analytic;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

/**
 * Benchmark for two accelerations:
 * 1) sparse factor contraction
 * 2) pathwidth-aware sweep direction
 */
public class TransferTensorAccelBenchmark {

    public static void main(String[] args) {
        runCase("S1", 14, 6, new int[][] { { 1, 9 }, { 4, 12 } }, 17);
        runCase("S2", 16, 6, new int[][] { { 2, 9 }, { 5, 12 }, { 7, 14 } }, 29);
    }

    private static void runCase(String name, int n, int k, int[][] skipEdges, int seed) {
        Random rng = new Random(seed);
        int[] domainSizes = new int[n];
        Arrays.fill(domainSizes, k);

        List<TransferTensorSolver.IntervalFactor> denseFactors = new ArrayList<TransferTensorSolver.IntervalFactor>();
        List<TransferTensorSolver.IntervalFactor> sparseFactors = new ArrayList<TransferTensorSolver.IntervalFactor>();

        for (int i = 0; i < n; i++) {
            double[] u = new double[k];
            for (int a = 0; a < k; a++) {
                u[a] = rng.nextDouble();
            }
            denseFactors.add(TransferTensorSolver.unaryFactor(i, u));
            sparseFactors.add(TransferTensorSolver.unaryFactor(i, u));
        }

        for (int i = 0; i < n - 1; i++) {
            double[][] p = new double[k][k];
            for (int a = 0; a < k; a++) {
                for (int b = 0; b < k; b++) {
                    p[a][b] = rng.nextDouble() * 0.9;
                }
            }
            denseFactors.add(TransferTensorSolver.pairFactor(i, p));
            sparseFactors.add(TransferTensorSolver.pairFactor(i, p));
        }

        for (int e = 0; e < skipEdges.length; e++) {
            final int left = skipEdges[e][0];
            final int right = skipEdges[e][1];
            final int localSeed = seed * 113 + e * 7 + 5;

            denseFactors.add(TransferTensorSolver.fromFunction(left, right, domainSizes, new TransferTensorSolver.LocalScorer() {
                public double score(int[] local) {
                    int h = localSeed;
                    for (int v : local) {
                        h = 31 * h + v + 11;
                    }
                    // ~90% impossible entries => sparse-friendly
                    if ((h & 1023) < 920) {
                        return TransferTensorSolver.INF;
                    }
                    return 0.0;
                }
            }));

            sparseFactors.add(TransferTensorSolver.fromFunctionSparse(left, right, domainSizes, new TransferTensorSolver.LocalScorer() {
                public double score(int[] local) {
                    int h = localSeed;
                    for (int v : local) {
                        h = 31 * h + v + 11;
                    }
                    if ((h & 1023) < 920) {
                        return TransferTensorSolver.INF;
                    }
                    return 0.0;
                }
            }));
        }

        long t0 = System.nanoTime();
        TransferTensorSolver.Result dense = TransferTensorSolver.solve(domainSizes, denseFactors, null);
        long t1 = System.nanoTime();
        double denseMs = (t1 - t0) / 1e6;

        long s0 = System.nanoTime();
        TransferTensorSolver.Result sparse = TransferTensorSolver.solvePathwidthAware(domainSizes, sparseFactors, null);
        long s1 = System.nanoTime();
        double sparseMs = (s1 - s0) / 1e6;

        System.out.println("==== " + name + " n=" + n + " k=" + k + " ====");
        System.out.println("Dense solve:   score=" + dense.bestScore + " ms=" + denseMs
                + " maxBag=" + dense.stats.maxBagSize + " dir=" + dense.stats.sweepDirection);
        System.out.println("Sparse+PW:     score=" + sparse.bestScore + " ms=" + sparseMs
                + " maxBag=" + sparse.stats.maxBagSize + " dir=" + sparse.stats.sweepDirection
                + " weightedFrontier=" + sparse.stats.weightedFrontier);
        System.out.println("Speedup: " + (denseMs / sparseMs) + "x");
    }
}
