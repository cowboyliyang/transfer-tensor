package analytic;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.stream.IntStream;

/**
 * Exact min-plus DP for chain variables with interval factors.
 *
 * Each variable x_i has domain size k_i. A factor spans a contiguous interval
 * [l, r] and contributes score f(x_l, ..., x_r). The solver scans left-to-right
 * and keeps only active assignments in the current bag (path decomposition).
 */
public final class TransferTensorSolver {

    public static final double INF = Double.POSITIVE_INFINITY;

    private TransferTensorSolver() {
    }

    public interface IntervalFactor {
        int left();

        int right();

        /**
         * @param assignment local assignment for [left, right]
         */
        double score(int[] assignment);
    }

    private interface OffsetScorable extends IntervalFactor {
        double scoreFrom(int[] full, int from);
    }

    public interface LocalScorer {
        double score(int[] assignment);
    }

    public static final class DenseIntervalFactor implements OffsetScorable {
        private final int left;
        private final int right;
        private final int[] radices;
        private final double[] table;

        public DenseIntervalFactor(int left, int right, int[] domainSizes, double[] table) {
            if (right < left) {
                throw new IllegalArgumentException("right < left");
            }
            int len = right - left + 1;
            if (domainSizes.length != len) {
                throw new IllegalArgumentException("domainSizes length mismatch");
            }
            this.left = left;
            this.right = right;
            this.radices = Arrays.copyOf(domainSizes, domainSizes.length);
            int expectedSize = safeTableSize(this.radices);
            if (table.length != expectedSize) {
                throw new IllegalArgumentException("table size mismatch");
            }
            this.table = Arrays.copyOf(table, table.length);
        }

        public int left() {
            return left;
        }

        public int right() {
            return right;
        }

        public double score(int[] assignment) {
            if (assignment.length != radices.length) {
                throw new IllegalArgumentException("assignment length mismatch");
            }
            int idx = 0;
            for (int i = 0; i < assignment.length; i++) {
                int v = assignment[i];
                if (v < 0 || v >= radices[i]) {
                    throw new IllegalArgumentException("out-of-domain value " + v + " at local index " + i);
                }
                idx = idx * radices[i] + v;
            }
            return table[idx];
        }

        public double scoreFrom(int[] full, int from) {
            int idx = 0;
            for (int i = 0; i < radices.length; i++) {
                int v = full[from + i];
                if (v < 0 || v >= radices[i]) {
                    throw new IllegalArgumentException("out-of-domain value " + v + " at local index " + i);
                }
                idx = idx * radices[i] + v;
            }
            return table[idx];
        }
    }

    /**
     * Sparse interval factor: only finite entries are stored, all missing entries are INF.
     */
    public static final class SparseIntervalFactor implements OffsetScorable {
        private final int left;
        private final int right;
        private final int[] radices;
        private final Map<Integer, Double> sparse;

        public SparseIntervalFactor(int left, int right, int[] domainSizes, Map<Integer, Double> finiteEntries) {
            if (right < left) {
                throw new IllegalArgumentException("right < left");
            }
            int len = right - left + 1;
            if (domainSizes.length != len) {
                throw new IllegalArgumentException("domainSizes length mismatch");
            }
            this.left = left;
            this.right = right;
            this.radices = Arrays.copyOf(domainSizes, domainSizes.length);
            this.sparse = new HashMap<Integer, Double>(finiteEntries);
        }

        public int left() {
            return left;
        }

        public int right() {
            return right;
        }

        public double score(int[] assignment) {
            if (assignment.length != radices.length) {
                throw new IllegalArgumentException("assignment length mismatch");
            }
            int idx = 0;
            for (int i = 0; i < assignment.length; i++) {
                int v = assignment[i];
                if (v < 0 || v >= radices[i]) {
                    throw new IllegalArgumentException("out-of-domain value " + v + " at local index " + i);
                }
                idx = idx * radices[i] + v;
            }
            Double val = sparse.get(Integer.valueOf(idx));
            if (val == null) {
                return INF;
            }
            return val.doubleValue();
        }

        public double scoreFrom(int[] full, int from) {
            int idx = 0;
            for (int i = 0; i < radices.length; i++) {
                int v = full[from + i];
                if (v < 0 || v >= radices[i]) {
                    throw new IllegalArgumentException("out-of-domain value " + v + " at local index " + i);
                }
                idx = idx * radices[i] + v;
            }
            Double val = sparse.get(Integer.valueOf(idx));
            if (val == null) {
                return INF;
            }
            return val.doubleValue();
        }

        public int nonZeroSize() {
            return sparse.size();
        }
    }

    public static DenseIntervalFactor unaryFactor(int i, double[] scores) {
        return new DenseIntervalFactor(i, i, new int[] { scores.length }, Arrays.copyOf(scores, scores.length));
    }

    public static DenseIntervalFactor pairFactor(int i, double[][] scores) {
        int a = scores.length;
        int b = scores[0].length;
        double[] flat = new double[a * b];
        int t = 0;
        for (int x = 0; x < a; x++) {
            if (scores[x].length != b) {
                throw new IllegalArgumentException("ragged pair score table");
            }
            for (int y = 0; y < b; y++) {
                flat[t++] = scores[x][y];
            }
        }
        return new DenseIntervalFactor(i, i + 1, new int[] { a, b }, flat);
    }

    public static DenseIntervalFactor fromFunction(int left, int right, int[] globalDomainSizes, LocalScorer scorer) {
        if (right < left) {
            throw new IllegalArgumentException("right < left");
        }
        int len = right - left + 1;
        int[] localRadices = new int[len];
        int totalSize = 1;
        for (int i = 0; i < len; i++) {
            int radix = globalDomainSizes[left + i];
            localRadices[i] = radix;
        }
        totalSize = safeTableSize(localRadices);
        double[] table = new double[totalSize];
        int[] assignment = new int[len];
        enumerateAssignments(0, assignment, localRadices, table, scorer);
        return new DenseIntervalFactor(left, right, localRadices, table);
    }

    public static SparseIntervalFactor fromFunctionSparse(int left, int right, int[] globalDomainSizes, LocalScorer scorer) {
        if (right < left) {
            throw new IllegalArgumentException("right < left");
        }
        int len = right - left + 1;
        int[] localRadices = new int[len];
        for (int i = 0; i < len; i++) {
            localRadices[i] = globalDomainSizes[left + i];
        }
        Map<Integer, Double> sparse = new HashMap<Integer, Double>();
        int[] assignment = new int[len];
        enumerateSparseAssignments(0, assignment, localRadices, scorer, sparse);
        return new SparseIntervalFactor(left, right, localRadices, sparse);
    }

    /**
     * Parallel sparse factor construction. Useful for expensive geometry scorers.
     */
    public static SparseIntervalFactor fromFunctionSparseParallel(int left, int right, int[] globalDomainSizes, LocalScorer scorer) {
        if (right < left) {
            throw new IllegalArgumentException("right < left");
        }
        int len = right - left + 1;
        int[] localRadices = new int[len];
        for (int i = 0; i < len; i++) {
            localRadices[i] = globalDomainSizes[left + i];
        }
        int totalSize = safeTableSize(localRadices);
        Map<Integer, Double> sparse = new ConcurrentHashMap<Integer, Double>();

        IntStream.range(0, totalSize).parallel().forEach(idx -> {
            int[] assignment = decodeIndex(idx, localRadices);
            double score = scorer.score(assignment);
            if (!Double.isInfinite(score)) {
                sparse.put(Integer.valueOf(idx), Double.valueOf(score));
            }
        });
        return new SparseIntervalFactor(left, right, localRadices, sparse);
    }

    private static void enumerateAssignments(int depth, int[] assignment, int[] localRadices, double[] table, LocalScorer scorer) {
        if (depth == assignment.length) {
            int idx = 0;
            for (int i = 0; i < assignment.length; i++) {
                idx = idx * localRadices[i] + assignment[i];
            }
            table[idx] = scorer.score(Arrays.copyOf(assignment, assignment.length));
            return;
        }
        for (int v = 0; v < localRadices[depth]; v++) {
            assignment[depth] = v;
            enumerateAssignments(depth + 1, assignment, localRadices, table, scorer);
        }
    }

    private static void enumerateSparseAssignments(int depth, int[] assignment, int[] localRadices, LocalScorer scorer, Map<Integer, Double> sparse) {
        if (depth == assignment.length) {
            double score = scorer.score(Arrays.copyOf(assignment, assignment.length));
            if (!Double.isInfinite(score)) {
                int idx = 0;
                for (int i = 0; i < assignment.length; i++) {
                    idx = idx * localRadices[i] + assignment[i];
                }
                sparse.put(Integer.valueOf(idx), Double.valueOf(score));
            }
            return;
        }
        for (int v = 0; v < localRadices[depth]; v++) {
            assignment[depth] = v;
            enumerateSparseAssignments(depth + 1, assignment, localRadices, scorer, sparse);
        }
    }

    public static final class SolveStats {
        public long statesVisited = 0;
        public long transitionsTried = 0;
        public long aStarPruned = 0;
        public int maxBagSize = 0;
        public String sweepDirection = "forward";
        public double weightedFrontier = 0.0;
    }

    public static final class Result {
        public final double bestScore;
        public final int[] assignment;
        public final SolveStats stats;

        private Result(double bestScore, int[] assignment, SolveStats stats) {
            this.bestScore = bestScore;
            this.assignment = assignment;
            this.stats = stats;
        }
    }

    private static final class Trace {
        private final IntArrayKey prevKey;
        private final int valueAtI;

        private Trace(IntArrayKey prevKey, int valueAtI) {
            this.prevKey = prevKey;
            this.valueAtI = valueAtI;
        }
    }

    private static final class IntArrayKey {
        private final int[] values;
        private final int hash;

        private IntArrayKey(int[] values) {
            this.values = values;
            this.hash = Arrays.hashCode(values);
        }

        public boolean equals(Object obj) {
            if (!(obj instanceof IntArrayKey)) {
                return false;
            }
            IntArrayKey other = (IntArrayKey) obj;
            return Arrays.equals(values, other.values);
        }

        public int hashCode() {
            return hash;
        }
    }

    public static Result solve(int[] domainSizes, List<IntervalFactor> factors) {
        return solve(domainSizes, factors, null);
    }

    /**
     * Pathwidth-aware variant for interval factors.
     * Chooses forward or reverse chain sweep by estimated weighted frontier.
     */
    public static Result solvePathwidthAware(int[] domainSizes, List<IntervalFactor> factors, double[][] lowerBoundChain) {
        int n = domainSizes.length;
        double fw = estimateWeightedFrontier(domainSizes, factors, false);
        double rv = estimateWeightedFrontier(domainSizes, factors, true);
        if (rv < fw) {
            int[] revDomains = reverseArray(domainSizes);
            List<IntervalFactor> revFactors = new ArrayList<IntervalFactor>(factors.size());
            for (IntervalFactor f : factors) {
                revFactors.add(new ReversedFactor(f, n));
            }
            Result rev = solve(revDomains, revFactors, null);
            if (rev.assignment == null) {
                rev.stats.sweepDirection = "reverse";
                rev.stats.weightedFrontier = rv;
                return rev;
            }
            int[] mapped = reverseArray(rev.assignment);
            Result out = new Result(rev.bestScore, mapped, rev.stats);
            out.stats.sweepDirection = "reverse";
            out.stats.weightedFrontier = rv;
            return out;
        }
        Result fwRes = solve(domainSizes, factors, lowerBoundChain);
        fwRes.stats.sweepDirection = "forward";
        fwRes.stats.weightedFrontier = fw;
        return fwRes;
    }

    /**
     * @param lowerBoundChain optional admissible bound h[i][x_i] (or null)
     */
    public static Result solve(int[] domainSizes, List<IntervalFactor> factors, double[][] lowerBoundChain) {
        if (shouldUsePackedMap(domainSizes, factors)) {
            return solveNibblePacked(domainSizes, factors, lowerBoundChain);
        }
        return solveGeneric(domainSizes, factors, lowerBoundChain);
    }

    private static boolean shouldUsePackedMap(int[] domainSizes, List<IntervalFactor> factors) {
        String mode = System.getProperty("tt.experimentalPackedMap", "auto");
        if ("false".equalsIgnoreCase(mode)) {
            return false;
        }
        if ("true".equalsIgnoreCase(mode)) {
            return canUseNibblePacked(domainSizes, factors);
        }
        return canUseNibblePacked(domainSizes, factors) && shouldUsePackedByHeuristic(domainSizes, factors);
    }

    private static boolean shouldUsePackedByHeuristic(int[] domainSizes, List<IntervalFactor> factors) {
        int n = domainSizes.length;
        double maxLogStates = 0.0;
        int maxBag = 0;
        for (int i = 0; i < n; i++) {
            int bagStart = bagStartAfter(i, factors, n);
            int bagSize = i - bagStart + 1;
            if (bagSize <= 0) {
                continue;
            }
            if (bagSize > maxBag) {
                maxBag = bagSize;
            }
            double logStates = 0.0;
            for (int j = bagStart; j <= i; j++) {
                logStates += Math.log(domainSizes[j] + 0.0);
            }
            if (logStates > maxLogStates) {
                maxLogStates = logStates;
            }
        }
        if (maxBag >= 8) {
            return true;
        }
        // Use packed map only when frontier is large enough to amortize custom container overhead.
        return maxLogStates >= Math.log(8192.0);
    }

    private static Result solveGeneric(int[] domainSizes, List<IntervalFactor> factors, double[][] lowerBoundChain) {
        final int n = domainSizes.length;
        @SuppressWarnings("unchecked")
        List<IntervalFactor>[] endingAt = new List[n];
        for (int i = 0; i < n; i++) {
            endingAt[i] = new ArrayList<IntervalFactor>();
        }
        for (IntervalFactor f : factors) {
            if (f.left() < 0 || f.right() >= n || f.right() < f.left()) {
                throw new IllegalArgumentException("invalid factor interval [" + f.left() + "," + f.right() + "]");
            }
            endingAt[f.right()].add(f);
        }

        SolveStats stats = new SolveStats();
        Map<IntArrayKey, Double> curr = new HashMap<IntArrayKey, Double>();
        curr.put(new IntArrayKey(new int[0]), 0.0);
        List<Map<IntArrayKey, Trace>> tracesByStep = new ArrayList<Map<IntArrayKey, Trace>>(n);

        int[] bagStart = new int[n];
        for (int i = 0; i < n; i++) {
            bagStart[i] = bagStartAfter(i, factors, n);
        }

        int prevBagStart = 0; // boundary before x_0
        double incumbent = INF;

        for (int i = 0; i < n; i++) {
            int expected = (i == 0) ? 0 : bagStart[i - 1];
            if (expected != prevBagStart) {
                throw new IllegalStateException("bag start mismatch at i=" + i + ": expected " + expected + " but got " + prevBagStart);
            }

            int nextBagStart = bagStart[i];
            int nextBagSize = i - nextBagStart + 1;
            if (nextBagSize < 0) {
                nextBagSize = 0;
            }
            if (nextBagSize > stats.maxBagSize) {
                stats.maxBagSize = nextBagSize;
            }

            Map<IntArrayKey, Double> next = new HashMap<IntArrayKey, Double>();
            Map<IntArrayKey, Trace> traceMap = new HashMap<IntArrayKey, Trace>();

            for (Map.Entry<IntArrayKey, Double> e : curr.entrySet()) {
                IntArrayKey prevKey = e.getKey();
                double prevCost = e.getValue().doubleValue();
                stats.statesVisited++;

                int prevLenExpected = i - prevBagStart;
                if (prevKey.values.length != prevLenExpected) {
                    throw new IllegalStateException("state width mismatch at i=" + i);
                }

                int[] full = new int[prevKey.values.length + 1];
                if (prevKey.values.length > 0) {
                    System.arraycopy(prevKey.values, 0, full, 0, prevKey.values.length);
                }

                for (int xi = 0; xi < domainSizes[i]; xi++) {
                    stats.transitionsTried++;
                    full[full.length - 1] = xi;

                    double cost = prevCost;
                    for (IntervalFactor f : endingAt[i]) {
                        int from = f.left() - prevBagStart;
                        if (f instanceof OffsetScorable) {
                            cost += ((OffsetScorable) f).scoreFrom(full, from);
                        } else {
                            int len = f.right() - f.left() + 1;
                            int[] local = new int[len];
                            System.arraycopy(full, from, local, 0, len);
                            cost += f.score(local);
                        }
                        if (Double.isInfinite(cost)) {
                            break;
                        }
                    }
                    if (Double.isInfinite(cost)) {
                        continue;
                    }

                    if (lowerBoundChain != null && i < n - 1 && incumbent < INF) {
                        double lowerBound = cost + lowerBoundChain[i][xi];
                        if (lowerBound >= incumbent) {
                            stats.aStarPruned++;
                            continue;
                        }
                    }

                    int drop = nextBagStart - prevBagStart;
                    int[] nextVals;
                    if (nextBagSize == 0) {
                        nextVals = new int[0];
                    } else {
                        nextVals = new int[nextBagSize];
                        System.arraycopy(full, drop, nextVals, 0, nextBagSize);
                    }
                    IntArrayKey nextKey = new IntArrayKey(nextVals);
                    Double old = next.get(nextKey);
                    if (old == null || cost < old.doubleValue()) {
                        next.put(nextKey, cost);
                        traceMap.put(nextKey, new Trace(prevKey, xi));
                        if (i == n - 1 && cost < incumbent) {
                            incumbent = cost;
                        }
                    }
                }
            }

            tracesByStep.add(traceMap);
            curr = next;
            prevBagStart = nextBagStart;
        }

        IntArrayKey endKey = new IntArrayKey(new int[0]);
        Double best = curr.get(endKey);
        if (best == null || Double.isInfinite(best.doubleValue())) {
            return new Result(INF, null, stats);
        }

        int[] assignment = new int[n];
        IntArrayKey key = endKey;
        for (int i = n - 1; i >= 0; i--) {
            Map<IntArrayKey, Trace> traceMap = tracesByStep.get(i);
            Trace tr = traceMap.get(key);
            if (tr == null) {
                throw new IllegalStateException("missing backtrace at step " + i);
            }
            assignment[i] = tr.valueAtI;
            key = tr.prevKey;
        }
        return new Result(best.doubleValue(), assignment, stats);
    }

    private static boolean canUseNibblePacked(int[] domainSizes, List<IntervalFactor> factors) {
        int maxDomain = 0;
        for (int d : domainSizes) {
            if (d > maxDomain) {
                maxDomain = d;
            }
        }
        if (maxDomain > 16) {
            return false;
        }
        int n = domainSizes.length;
        int maxBag = 0;
        for (int i = 0; i < n; i++) {
            int bagStart = bagStartAfter(i, factors, n);
            int bagSize = i - bagStart + 1;
            if (bagSize > maxBag) {
                maxBag = bagSize;
            }
        }
        return maxBag <= 15;
    }

    private static final class TracePacked {
        private final long prevKey;
        private final int valueAtI;

        private TracePacked(long prevKey, int valueAtI) {
            this.prevKey = prevKey;
            this.valueAtI = valueAtI;
        }
    }

    private static final class LongDoubleHashMap {
        private long[] keys;
        private double[] values;
        private byte[] used;
        private int size;
        private int mask;

        private LongDoubleHashMap(int expectedSize) {
            int cap = 1;
            while (cap < expectedSize * 2) {
                cap <<= 1;
            }
            if (cap < 16) {
                cap = 16;
            }
            keys = new long[cap];
            values = new double[cap];
            used = new byte[cap];
            size = 0;
            mask = cap - 1;
        }

        private int size() {
            return size;
        }

        private void ensureCapacity() {
            if ((size + 1) * 10 < keys.length * 7) {
                return;
            }
            rehash(keys.length << 1);
        }

        private void rehash(int newCap) {
            long[] oldK = keys;
            double[] oldV = values;
            byte[] oldU = used;
            keys = new long[newCap];
            values = new double[newCap];
            used = new byte[newCap];
            mask = newCap - 1;
            size = 0;
            for (int i = 0; i < oldK.length; i++) {
                if (oldU[i] == 1) {
                    putReplace(oldK[i], oldV[i]);
                }
            }
        }

        private static long mix64(long z) {
            z = (z ^ (z >>> 33)) * 0xff51afd7ed558ccdL;
            z = (z ^ (z >>> 33)) * 0xc4ceb9fe1a85ec53L;
            z = z ^ (z >>> 33);
            return z;
        }

        private int slot(long key) {
            int pos = (int) mix64(key) & mask;
            while (used[pos] == 1 && keys[pos] != key) {
                pos = (pos + 1) & mask;
            }
            return pos;
        }

        private void putReplace(long key, double value) {
            int pos = slot(key);
            if (used[pos] != 1) {
                used[pos] = 1;
                keys[pos] = key;
                values[pos] = value;
                size++;
            } else {
                values[pos] = value;
            }
        }

        private boolean putMin(long key, double value) {
            ensureCapacity();
            int pos = slot(key);
            if (used[pos] != 1) {
                used[pos] = 1;
                keys[pos] = key;
                values[pos] = value;
                size++;
                return true;
            }
            if (value < values[pos]) {
                values[pos] = value;
                return true;
            }
            return false;
        }

        private double getOrDefault(long key, double defaultValue) {
            int pos = slot(key);
            if (used[pos] == 1) {
                return values[pos];
            }
            return defaultValue;
        }

        private int firstUsedIndex() {
            for (int i = 0; i < used.length; i++) {
                if (used[i] == 1) {
                    return i;
                }
            }
            return -1;
        }

        private int nextUsedIndex(int from) {
            for (int i = from + 1; i < used.length; i++) {
                if (used[i] == 1) {
                    return i;
                }
            }
            return -1;
        }

        private long keyAt(int idx) {
            return keys[idx];
        }

        private double valueAt(int idx) {
            return values[idx];
        }
    }

    private static final class LongTraceHashMap {
        private long[] keys;
        private long[] prev;
        private int[] val;
        private byte[] used;
        private int size;
        private int mask;

        private LongTraceHashMap(int expectedSize) {
            int cap = 1;
            while (cap < expectedSize * 2) {
                cap <<= 1;
            }
            if (cap < 16) {
                cap = 16;
            }
            keys = new long[cap];
            prev = new long[cap];
            val = new int[cap];
            used = new byte[cap];
            size = 0;
            mask = cap - 1;
        }

        private static long mix64(long z) {
            z = (z ^ (z >>> 33)) * 0xff51afd7ed558ccdL;
            z = (z ^ (z >>> 33)) * 0xc4ceb9fe1a85ec53L;
            z = z ^ (z >>> 33);
            return z;
        }

        private int slot(long key) {
            int pos = (int) mix64(key) & mask;
            while (used[pos] == 1 && keys[pos] != key) {
                pos = (pos + 1) & mask;
            }
            return pos;
        }

        private void ensureCapacity() {
            if ((size + 1) * 10 < keys.length * 7) {
                return;
            }
            rehash(keys.length << 1);
        }

        private void rehash(int newCap) {
            long[] oldK = keys;
            long[] oldP = prev;
            int[] oldV = val;
            byte[] oldU = used;
            keys = new long[newCap];
            prev = new long[newCap];
            val = new int[newCap];
            used = new byte[newCap];
            size = 0;
            mask = newCap - 1;
            for (int i = 0; i < oldK.length; i++) {
                if (oldU[i] == 1) {
                    put(oldK[i], oldP[i], oldV[i]);
                }
            }
        }

        private void put(long key, long prevKey, int valueAtI) {
            ensureCapacity();
            int pos = slot(key);
            if (used[pos] != 1) {
                used[pos] = 1;
                keys[pos] = key;
                size++;
            }
            prev[pos] = prevKey;
            val[pos] = valueAtI;
        }

        private TracePacked get(long key) {
            int pos = slot(key);
            if (used[pos] != 1) {
                return null;
            }
            return new TracePacked(prev[pos], val[pos]);
        }
    }

    private static Result solveNibblePacked(int[] domainSizes, List<IntervalFactor> factors, double[][] lowerBoundChain) {
        final int n = domainSizes.length;
        @SuppressWarnings("unchecked")
        List<IntervalFactor>[] endingAt = new List[n];
        for (int i = 0; i < n; i++) {
            endingAt[i] = new ArrayList<IntervalFactor>();
        }
        for (IntervalFactor f : factors) {
            if (f.left() < 0 || f.right() >= n || f.right() < f.left()) {
                throw new IllegalArgumentException("invalid factor interval [" + f.left() + "," + f.right() + "]");
            }
            endingAt[f.right()].add(f);
        }

        int[] bagStart = new int[n];
        for (int i = 0; i < n; i++) {
            bagStart[i] = bagStartAfter(i, factors, n);
        }

        SolveStats stats = new SolveStats();
        LongDoubleHashMap curr = new LongDoubleHashMap(16);
        curr.putMin(0L, 0.0);
        List<LongTraceHashMap> tracesByStep = new ArrayList<LongTraceHashMap>(n);

        int prevBagStart = 0;
        double incumbent = INF;

        for (int i = 0; i < n; i++) {
            int expected = (i == 0) ? 0 : bagStart[i - 1];
            if (expected != prevBagStart) {
                throw new IllegalStateException("bag start mismatch at i=" + i);
            }

            int nextBagStart = bagStart[i];
            int nextBagSize = i - nextBagStart + 1;
            if (nextBagSize < 0) {
                nextBagSize = 0;
            }
            if (nextBagSize > stats.maxBagSize) {
                stats.maxBagSize = nextBagSize;
            }

            LongDoubleHashMap next = new LongDoubleHashMap(Math.max(16, curr.size() * 2));
            LongTraceHashMap traceMap = new LongTraceHashMap(Math.max(16, curr.size() * 2));
            double incumbentLocal = incumbent;

            for (int idx = curr.firstUsedIndex(); idx >= 0; idx = curr.nextUsedIndex(idx)) {
                long prevKey = curr.keyAt(idx);
                double prevCost = curr.valueAt(idx);
                stats.statesVisited++;

                int prevLen = i - prevBagStart;
                int[] full = new int[prevLen + 1];
                unpackNibble(prevKey, full, prevLen);

                for (int xi = 0; xi < domainSizes[i]; xi++) {
                    stats.transitionsTried++;
                    full[prevLen] = xi;

                    double cost = prevCost;
                    for (IntervalFactor f : endingAt[i]) {
                        int from = f.left() - prevBagStart;
                        if (f instanceof OffsetScorable) {
                            cost += ((OffsetScorable) f).scoreFrom(full, from);
                        } else {
                            int len = f.right() - f.left() + 1;
                            int[] local = new int[len];
                            System.arraycopy(full, from, local, 0, len);
                            cost += f.score(local);
                        }
                        if (Double.isInfinite(cost)) {
                            break;
                        }
                    }
                    if (Double.isInfinite(cost)) {
                        continue;
                    }

                    if (lowerBoundChain != null && i < n - 1 && incumbentLocal < INF) {
                        double lb = cost + lowerBoundChain[i][xi];
                        if (lb >= incumbentLocal) {
                            stats.aStarPruned++;
                            continue;
                        }
                    }

                    int drop = nextBagStart - prevBagStart;
                    long nextKey = (nextBagSize == 0) ? 0L : packNibble(full, drop, nextBagSize);
                    if (next.putMin(nextKey, cost)) {
                        traceMap.put(nextKey, prevKey, xi);
                        if (i == n - 1 && cost < incumbentLocal) {
                            incumbentLocal = cost;
                        }
                    }
                }
            }
            incumbent = incumbentLocal;

            tracesByStep.add(traceMap);
            curr = next;
            prevBagStart = nextBagStart;
        }

        double best = curr.getOrDefault(0L, INF);
        if (Double.isInfinite(best)) {
            return new Result(INF, null, stats);
        }

        int[] assignment = new int[n];
        long key = 0L;
        for (int i = n - 1; i >= 0; i--) {
            LongTraceHashMap traceMap = tracesByStep.get(i);
            TracePacked tr = traceMap.get(key);
            if (tr == null) {
                throw new IllegalStateException("missing backtrace at step " + i);
            }
            assignment[i] = tr.valueAtI;
            key = tr.prevKey;
        }
        return new Result(best, assignment, stats);
    }

    /**
     * Computes h[i][x_i] for chain-only terms:
     * sum_j unary(j, x_j) + sum_j pair(j, x_j, x_{j+1}) on j >= i.
     */
    public static double[][] buildChainLowerBound(double[][] unary, double[][][] pairwise) {
        int n = unary.length;
        double[][] h = new double[n][];
        h[n - 1] = new double[unary[n - 1].length];
        for (int a = 0; a < h[n - 1].length; a++) {
            h[n - 1][a] = 0.0;
        }
        for (int i = n - 2; i >= 0; i--) {
            h[i] = new double[unary[i].length];
            for (int a = 0; a < unary[i].length; a++) {
                double best = INF;
                for (int b = 0; b < unary[i + 1].length; b++) {
                    double val = pairwise[i][a][b] + unary[i + 1][b] + h[i + 1][b];
                    if (val < best) {
                        best = val;
                    }
                }
                h[i][a] = best;
            }
        }
        return h;
    }

    public static double estimateWeightedFrontier(int[] domainSizes, List<IntervalFactor> factors, boolean reverseSweep) {
        int n = domainSizes.length;
        double best = 0.0;
        for (int cut = 0; cut < n - 1; cut++) {
            int l = reverseSweep ? (n - 2 - cut) : cut;
            double width = 0.0;
            for (IntervalFactor f : factors) {
                int left = f.left();
                int right = f.right();
                if (reverseSweep) {
                    left = n - 1 - f.right();
                    right = n - 1 - f.left();
                }
                if (left <= l && right > l) {
                    for (int i = left; i <= right; i++) {
                        width += Math.log(domainSizes[i] + 0.0);
                    }
                }
            }
            if (width > best) {
                best = width;
            }
        }
        return best;
    }

    private static int bagStartAfter(int i, List<IntervalFactor> factors, int n) {
        if (i < 0) {
            return 0;
        }
        int start = i + 1;
        for (IntervalFactor f : factors) {
            if (f.left() <= i && f.right() > i) {
                if (f.left() < start) {
                    start = f.left();
                }
            }
        }
        if (start > n) {
            start = n;
        }
        return start;
    }

    private static int[] reverseArray(int[] arr) {
        int[] out = new int[arr.length];
        for (int i = 0; i < arr.length; i++) {
            out[i] = arr[arr.length - 1 - i];
        }
        return out;
    }

    private static long packNibble(int[] values, int start, int len) {
        long k = 0L;
        for (int i = 0; i < len; i++) {
            k |= ((long) (values[start + i] & 0xF)) << (4 * i);
        }
        return k;
    }

    private static void unpackNibble(long key, int[] out, int len) {
        for (int i = 0; i < len; i++) {
            out[i] = (int) ((key >>> (4 * i)) & 0xF);
        }
    }

    private static int safeTableSize(int[] radices) {
        long sz = 1L;
        for (int radix : radices) {
            sz *= (long) radix;
            if (sz > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("factor table too large: " + sz + " entries");
            }
        }
        return (int) sz;
    }

    private static final class ReversedFactor implements IntervalFactor {
        private final IntervalFactor base;
        private final int n;

        private ReversedFactor(IntervalFactor base, int n) {
            this.base = base;
            this.n = n;
        }

        public int left() {
            return n - 1 - base.right();
        }

        public int right() {
            return n - 1 - base.left();
        }

        public double score(int[] assignment) {
            int[] rev = new int[assignment.length];
            for (int i = 0; i < assignment.length; i++) {
                rev[i] = assignment[assignment.length - 1 - i];
            }
            return base.score(rev);
        }
    }

    private static int[] decodeIndex(int idx, int[] radices) {
        int[] out = new int[radices.length];
        int x = idx;
        for (int i = radices.length - 1; i >= 0; i--) {
            int r = radices[i];
            out[i] = x % r;
            x /= r;
        }
        return out;
    }
}
