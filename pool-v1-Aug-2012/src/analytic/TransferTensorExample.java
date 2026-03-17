package analytic;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Runnable toy example:
 * 6-residue loop, k=2 candidates (A/B), one skip edge (2,5).
 */
public class TransferTensorExample {

    public static void main(String[] args) {
        final int n = 6;
        final int[] domainSizes = new int[] { 2, 2, 2, 2, 2, 2 };

        final double[][] unary = new double[][] {
            { 0, 1 },
            { 1, 0 },
            { 0, 1 },
            { 1, 0 },
            { 0, 1 },
            { 1, 0 }
        };

        final double[][][] pair = new double[][][] {
            { { 0, 2 }, { 3, 0 } }, // p12
            { { 0, 1 }, { 2, 0 } }, // p23
            { { 1, 0 }, { 0, 1 } }, // p34
            { { 0, 1 }, { 1, 0 } }, // p45
            { { 0, 2 }, { 1, 0 } }  // p56
        };

        List<TransferTensorSolver.IntervalFactor> factors = new ArrayList<TransferTensorSolver.IntervalFactor>();
        for (int i = 0; i < n; i++) {
            factors.add(TransferTensorSolver.unaryFactor(i, unary[i]));
        }
        for (int i = 0; i < n - 1; i++) {
            factors.add(TransferTensorSolver.pairFactor(i, pair[i]));
        }

        // Skip edge (2,5) in 1-based indexing => [1,4] zero-based.
        // clash if c2=A and c5=A, else 0.
        factors.add(TransferTensorSolver.fromFunction(1, 4, domainSizes, new TransferTensorSolver.LocalScorer() {
            public double score(int[] local) {
                int c2 = local[0];
                int c5 = local[3];
                if (c2 == 0 && c5 == 0) {
                    return TransferTensorSolver.INF;
                }
                return 0.0;
            }
        }));

        double[][] h = TransferTensorSolver.buildChainLowerBound(unary, pair);
        TransferTensorSolver.Result result = TransferTensorSolver.solve(domainSizes, factors, h);
        double bruteForceBest = bruteForce(domainSizes, factors, 0, new int[n], TransferTensorSolver.INF);

        System.out.println("Best score (transfer tensor): " + result.bestScore);
        System.out.println("Best assignment (0=A, 1=B): " + Arrays.toString(result.assignment));
        System.out.println("Bruteforce best score: " + bruteForceBest);
        System.out.println("Visited states: " + result.stats.statesVisited);
        System.out.println("Tried transitions: " + result.stats.transitionsTried);
        System.out.println("A*-pruned transitions: " + result.stats.aStarPruned);
        System.out.println("Max bag size: " + result.stats.maxBagSize);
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
