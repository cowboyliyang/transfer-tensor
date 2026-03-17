package analytic;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Vector;

/**
 * Bridge benchmark:
 * - candidates from real RDC roots via myForKin
 * - sparse skip-edge factors from myStericChecker
 * - same factor set solved by TT and DFS
 */
public class TransferTensorPoolBridgeBenchmark {

    private static final class Candidate {
        final double phi;
        final double psi;

        Candidate(double phi, double psi) {
            this.phi = phi;
            this.psi = psi;
        }
    }

    private static final class DfsStats {
        long nodes = 0;
        long leaves = 0;
    }

    private static final class DfsResult {
        final double best;
        final int[] assignment;
        final DfsStats stats;

        DfsResult(double best, int[] assignment, DfsStats stats) {
            this.best = best;
            this.assignment = assignment;
            this.stats = stats;
        }
    }

    private static final double INF = TransferTensorSolver.INF;
    private static final int MAX_CANDIDATES_PER_RESIDUE = 3;
    private static final double CA_HARD_CLASH_DIST = 2.5;
    private static final double CA_FAR_NOCLASH_DIST = 7.5;
    private static final double CLOSURE_THRESHOLD = 1.0;

    private static final class PrefixGeom {
        final myPoint n;
        final myPoint ca;
        final myPoint c;

        PrefixGeom(myPoint n, myPoint ca, myPoint c) {
            this.n = n;
            this.ca = ca;
            this.c = c;
        }
    }

    private static final class Objective {
        final double closure;
        final double clash;
        final double rdc;

        Objective(double closure, double clash, double rdc) {
            this.closure = closure;
            this.clash = clash;
            this.rdc = rdc;
        }
    }

    public static void main(String[] args) {
        String masterDir = (args.length > 0) ? args[0] : "EXPERIMENTS/1d3z_17_23";
        String dirArch = (args.length > 1) ? args[1] : "dirArch.txt";
        run(masterDir, dirArch);
    }

    private static void run(String masterDir, String dirArch) {
        myInputDataAndParameterManager mdpm = myInputDataAndParameterManager.getInstance();
        mdpm.setMasterDirectory(masterDir);
        mdpm.setDirectoryArchitectureFile(dirArch);

        myLoopConfigurationManager lcm = new myLoopConfigurationManager();
        int begin = lcm.getBeginResidueNumber();
        int end = lcm.getEndResidueNumber();
        int n = end - begin + 1;

        Vector<myDipolarCoupling.Type> analyticTypes = mdpm.parseProgramParameterFileAndGetTypesOfRdcsToBeUsedForAnalyticSolutions();
        Vector<String> mediaNames = mdpm.parseProgramParameterFileAndGetTypesOfRdcMediaNames();
        String medium = (mediaNames == null || mediaNames.isEmpty()) ? "medium1" : mediaNames.firstElement();

        myDipolarCoupling.Type phiType = null;
        myDipolarCoupling.Type psiType = null;
        for (myDipolarCoupling.Type t : analyticTypes) {
            if (phiType == null && myDipolarCoupling.isPhiTypeRdc(t)) {
                phiType = t;
            }
            if (psiType == null && myDipolarCoupling.isPsiTypeRdc(t)) {
                psiType = t;
            }
        }
        if (phiType == null || psiType == null) {
            throw new IllegalStateException("Could not infer phi/psi RDC types from parameter file");
        }

        myDipolarCouplingTable rdcTable = mdpm.getDipolarCouplingTable();
        myProtein globalFold = lcm.__global_fold_in_pof;
        myResidue firstResidue = globalFold.residueAt(begin);
        myPeptidePlane pPlane = new myPeptidePlane(firstResidue.getAtom(myAtomLabel.__N).getCoordinates(),
                firstResidue.getAtom(myAtomLabel.__H).getCoordinates(),
                firstResidue.getAtom(myAtomLabel.__CA).getCoordinates());
        myResidue targetAnchorResidue = globalFold.residueAt(end + 1);
        myPoint targetAnchorCa = null;
        if (targetAnchorResidue != null && targetAnchorResidue.getAtom(myAtomLabel.__CA) != null) {
            targetAnchorCa = new myPoint(targetAnchorResidue.getAtom(myAtomLabel.__CA).getCoordinates());
        }
        Matrix rg0 = myForKin.getRotationWrtGlobalFrame(pPlane);
        double Syy = lcm.getSyy();
        double Szz = lcm.getSzz();
        Vector<myDihedralRestraint> talos = lcm.__talos_dihedral_restraints;

        Candidate[][] candidates = new Candidate[n][];
        for (int i = 0; i < n; i++) {
            int resNum = begin + i;
            myDihedralRestraint dr = myDihedralRestraint.getDihedralRestraint(talos, resNum);
            candidates[i] = buildCandidatesForResidue(resNum, end, rg0, Syy, Szz, rdcTable, medium, phiType, psiType, dr);
            if (candidates[i].length == 0) {
                throw new IllegalStateException("No candidates for residue " + resNum);
            }
        }

        int[] domainSizes = new int[n];
        for (int i = 0; i < n; i++) {
            domainSizes[i] = candidates[i].length;
        }

        List<TransferTensorSolver.IntervalFactor> factors = new ArrayList<TransferTensorSolver.IntervalFactor>();
        for (int i = 0; i < n; i++) {
            double[] u = new double[domainSizes[i]];
            Arrays.fill(u, 0.0);
            factors.add(TransferTensorSolver.unaryFactor(i, u));
        }
        for (int i = 0; i < n - 1; i++) {
            double[][] p = new double[domainSizes[i]][domainSizes[i + 1]];
            for (int a = 0; a < domainSizes[i]; a++) {
                for (int b = 0; b < domainSizes[i + 1]; b++) {
                    // Tiny smoothness term to avoid massive ties.
                    p[a][b] = 0.001 * (Math.abs(candidates[i][a].phi - candidates[i + 1][b].phi)
                            + Math.abs(candidates[i][a].psi - candidates[i + 1][b].psi));
                }
            }
            factors.add(TransferTensorSolver.pairFactor(i, p));
        }

        final int[] defaultAssignment = new int[n];
        Arrays.fill(defaultAssignment, 0);
        final myStericChecker steric = new myStericChecker(1.0, 0.8, 0.4);
        final Map<Long, PrefixGeom> prefixGeomCache = new HashMap<Long, PrefixGeom>();

        for (int i = 0; i < n; i++) {
            for (int j = i + 2; j <= Math.min(i + 3, n - 1); j++) {
                final int left = i;
                final int right = j;
                final int intervalLen = right - left + 1;
                factors.add(TransferTensorSolver.fromFunctionSparseParallel(left, right, domainSizes, new TransferTensorSolver.LocalScorer() {
                    public double score(int[] local) {
                        int[] asg = Arrays.copyOf(defaultAssignment, defaultAssignment.length);
                        for (int t = 0; t < intervalLen; t++) {
                            asg[left + t] = local[t];
                        }
                        myProtein frag = buildFragment(asg, candidates, begin, lcm.__this_protein_sequence, pPlane);
                        if (frag == null) {
                            return INF;
                        }
                        int ri = begin + left;
                        int rj = begin + right;
                        myResidue r1 = frag.residueAt(ri);
                        myResidue r2 = frag.residueAt(rj);
                        if (r1 == null || r2 == null) {
                            return INF;
                        }
                        myAtom ca1 = r1.getAtom(myAtomLabel.__CA);
                        myAtom ca2 = r2.getAtom(myAtomLabel.__CA);
                        if (ca1 != null && ca2 != null) {
                            double dca = ca1.distance(ca2);
                            if (dca < CA_HARD_CLASH_DIST) {
                                return INF;
                            }
                            if (dca > CA_FAR_NOCLASH_DIST) {
                                return 0.0;
                            }
                        }
                        for (myAtom a : r1) {
                            for (myAtom b : r2) {
                                if (steric.hasStericClash(a, b, 0.4)) {
                                    return INF;
                                }
                            }
                        }
                        return 0.0;
                    }
                }));
            }
        }

        // Reachability + closure mid-stage pruning (POOL-style).
        if (targetAnchorCa != null) {
            final myPoint targetCaFinal = targetAnchorCa;
            final myPoint targetNFinal = new myPoint(targetAnchorResidue.getAtom(myAtomLabel.__N).getCoordinates());
            final myPoint targetCFinal = new myPoint(targetAnchorResidue.getAtom(myAtomLabel.__C).getCoordinates());
            for (int i = 1; i <= n - 2; i++) {
                final int right = i;
                factors.add(TransferTensorSolver.fromFunctionSparseParallel(0, right, domainSizes, new TransferTensorSolver.LocalScorer() {
                    public double score(int[] local) {
                        PrefixGeom g = getPrefixGeomCached(prefixGeomCache, local, right, defaultAssignment, candidates, begin, lcm.__this_protein_sequence, pPlane);
                        if (g == null) {
                            return INF;
                        }
                        int remainingResidues = (n - 1) - right;
                        double maxReach = (remainingResidues + 1) * 4.2 + 1.0;
                        if (myPoint.distance(g.ca, targetCaFinal) > maxReach) {
                            return INF;
                        }
                        if (myPoint.distance(g.n, targetNFinal) > maxReach + 1.2) {
                            return INF;
                        }
                        if (myPoint.distance(g.c, targetCFinal) > maxReach + 1.2) {
                            return INF;
                        }
                        return 0.0;
                    }
                }));
            }
        }

        long t0 = System.nanoTime();
        TransferTensorSolver.Result tt = TransferTensorSolver.solvePathwidthAware(domainSizes, factors, null);
        long t1 = System.nanoTime();
        double ttMs = (t1 - t0) / 1e6;

        long d0 = System.nanoTime();
        DfsResult dfs = dfsSolve(domainSizes, factors);
        long d1 = System.nanoTime();
        double dfsMs = (d1 - d0) / 1e6;

        Objective ttObj = computeObjective(tt.assignment, candidates, begin, end, lcm.__this_protein_sequence, pPlane,
                targetAnchorResidue, steric, rdcTable, medium, phiType, psiType, Syy, Szz);
        Objective dfsObj = computeObjective(dfs.assignment, candidates, begin, end, lcm.__this_protein_sequence, pPlane,
                targetAnchorResidue, steric, rdcTable, medium, phiType, psiType, Syy, Szz);

        System.out.println("==== POOL Bridge Benchmark ====");
        System.out.println("masterDir=" + masterDir + " loop=[" + begin + "," + end + "] n=" + n);
        System.out.println("phiType=" + phiType + " psiType=" + psiType + " medium=" + medium);
        System.out.println("domainSizes=" + Arrays.toString(domainSizes));
        System.out.println("numFactors=" + factors.size() + " (includes skip-edge sparse + reachability sparse)");
        System.out.println("TransferTensor best=" + tt.bestScore + " ms=" + ttMs
                + " dir=" + tt.stats.sweepDirection + " maxBag=" + tt.stats.maxBagSize);
        System.out.println("DFS(best same factors) best=" + dfs.best + " ms=" + dfsMs
                + " nodes=" + dfs.stats.nodes + " leaves=" + dfs.stats.leaves);
        System.out.println("Speedup DFS/TT=" + (dfsMs / ttMs) + "x");
        System.out.println("TT objective: closure=" + ttObj.closure + " clash=" + ttObj.clash + " rdc=" + ttObj.rdc);
        System.out.println("DFS objective: closure=" + dfsObj.closure + " clash=" + dfsObj.clash + " rdc=" + dfsObj.rdc);
    }

    private static Candidate[] buildCandidatesForResidue(int residueNumber, int endResidueNumber, Matrix rg0,
            double Syy, double Szz, myDipolarCouplingTable rdcTable, String medium, myDipolarCoupling.Type phiType,
            myDipolarCoupling.Type psiType, myDihedralRestraint talos) {

        myDipolarCoupling phiDc = rdcTable.getRdc(medium, phiType, residueNumber);
        Vector<Double> phis = new Vector<Double>();
        if (phiDc != null) {
            phis = myForKin.computePhi(rg0, Syy, Szz, phiDc);
        }
        if (phis == null || phis.isEmpty()) {
            phis = new Vector<Double>();
            phis.add(Double.valueOf(Math.toRadians(-120)));
            phis.add(Double.valueOf(Math.toRadians(-60)));
            phis.add(Double.valueOf(Math.toRadians(60)));
        }

        List<Candidate> out = new ArrayList<Candidate>();
        for (int i = 0; i < phis.size(); i++) {
            double phi = phis.elementAt(i).doubleValue();
            if (residueNumber < endResidueNumber) {
                myDipolarCoupling psiDc = rdcTable.getRdc(medium, psiType, residueNumber + 1);
                Vector<Double> psis = null;
                if (psiDc != null) {
                    psis = myForKin.computePsi(rg0, Syy, Szz, psiDc, phi);
                }
                if (psis == null || psis.isEmpty()) {
                    psis = new Vector<Double>();
                    psis.add(Double.valueOf(Math.toRadians(-60)));
                    psis.add(Double.valueOf(Math.toRadians(60)));
                }
                for (int j = 0; j < psis.size(); j++) {
                    double psi = psis.elementAt(j).doubleValue();
                    if (passesTalos(talos, phi, psi)) {
                        addUnique(out, new Candidate(phi, psi));
                    }
                }
            } else {
                if (passesTalos(talos, phi, Const.psiAveBeta)) {
                    addUnique(out, new Candidate(phi, Const.psiAveBeta));
                }
            }
        }
        if (out.isEmpty() && talos != null) {
            // fallback around TALOS center
            addUnique(out, new Candidate(talos.getPhi(), talos.getPsi()));
        }

        while (out.size() > MAX_CANDIDATES_PER_RESIDUE) {
            out.remove(out.size() - 1);
        }
        return out.toArray(new Candidate[out.size()]);
    }

    private static boolean passesTalos(myDihedralRestraint talos, double phi, double psi) {
        if (talos == null) {
            return true;
        }
        return talos.getPhiLowerBound() <= phi && phi <= talos.getPhiUpperBound()
                && talos.getPsiLowerBound() <= psi && psi <= talos.getPsiUpperBound();
    }

    private static void addUnique(List<Candidate> list, Candidate c) {
        for (int i = 0; i < list.size(); i++) {
            Candidate x = list.get(i);
            if (Math.abs(x.phi - c.phi) < 1e-6 && Math.abs(x.psi - c.psi) < 1e-6) {
                return;
            }
        }
        list.add(c);
    }

    private static PrefixGeom getPrefixGeomCached(Map<Long, PrefixGeom> cache, int[] local, int right,
            int[] defaultAssignment, Candidate[][] candidates, int beginResidueNumber, myProteinSequence seq, myPeptidePlane pPlane) {
        long key = prefixKey(local, right);
        PrefixGeom g = cache.get(Long.valueOf(key));
        if (g != null) {
            return g;
        }
        int[] asg = Arrays.copyOf(defaultAssignment, defaultAssignment.length);
        for (int t = 0; t < local.length; t++) {
            asg[t] = local[t];
        }
        myProtein frag = buildFragment(asg, candidates, beginResidueNumber, seq, pPlane);
        if (frag == null) {
            return null;
        }
        myResidue cur = frag.residueAt(beginResidueNumber + right);
        if (cur == null || cur.getAtom(myAtomLabel.__N) == null || cur.getAtom(myAtomLabel.__CA) == null || cur.getAtom(myAtomLabel.__C) == null) {
            return null;
        }
        g = new PrefixGeom(new myPoint(cur.getAtom(myAtomLabel.__N).getCoordinates()),
                new myPoint(cur.getAtom(myAtomLabel.__CA).getCoordinates()),
                new myPoint(cur.getAtom(myAtomLabel.__C).getCoordinates()));
        cache.put(Long.valueOf(key), g);
        return g;
    }

    private static long prefixKey(int[] local, int right) {
        long h = right + 19;
        for (int i = 0; i < local.length; i++) {
            h = h * 1315423911L + (local[i] + 7);
        }
        return h;
    }

    private static myProtein buildFragment(int[] assignment, Candidate[][] candidates, int beginResidueNumber,
            myProteinSequence seq, myPeptidePlane pPlane) {
        Vector<myPhiPsi> pp = new Vector<myPhiPsi>();
        for (int i = 0; i < assignment.length; i++) {
            int idx = assignment[i];
            if (idx < 0 || idx >= candidates[i].length) {
                return null;
            }
            Candidate c = candidates[i][idx];
            int resNum = beginResidueNumber + i;
            String resName = seq.getResidueType(resNum);
            if (resName == null) {
                resName = "ALA";
            }
            pp.add(new myPhiPsi(resNum, resName, c.phi, c.psi));
        }
        return myProtein.buildProteinBackboneFromDihedrals(pp, pPlane);
    }

    private static Objective computeObjective(int[] assignment, Candidate[][] candidates, int begin, int end, myProteinSequence seq,
            myPeptidePlane pPlane, myResidue anchorResidue, myStericChecker steric, myDipolarCouplingTable rdcTable, String medium,
            myDipolarCoupling.Type phiType, myDipolarCoupling.Type psiType, double Syy, double Szz) {
        myProtein frag = buildFragment(assignment, candidates, begin, seq, pPlane);
        if (frag == null || anchorResidue == null) {
            return new Objective(INF, INF, INF);
        }
        myResidue last = frag.residueAt(end);
        if (last == null) {
            return new Objective(INF, INF, INF);
        }
        double closure = closureDistance(last, anchorResidue);
        double clash = steric.checkStericClash(frag);
        double rdc = computeRdcTerm(frag, rdcTable, medium, phiType, psiType, begin, end, Syy, Szz);
        return new Objective(closure, clash, rdc);
    }

    private static double closureDistance(myResidue r1, myResidue r2) {
        double rmsd = 0.0;
        rmsd += myPoint.squaredDist(r1.getAtom(myAtomLabel.__N).getCoordinates(), r2.getAtom(myAtomLabel.__N).getCoordinates());
        rmsd += myPoint.squaredDist(r1.getAtom(myAtomLabel.__CA).getCoordinates(), r2.getAtom(myAtomLabel.__CA).getCoordinates());
        rmsd += myPoint.squaredDist(r1.getAtom(myAtomLabel.__C).getCoordinates(), r2.getAtom(myAtomLabel.__C).getCoordinates());
        return Math.sqrt(rmsd / 3.0);
    }

    private static double computeRdcTerm(myProtein frag, myDipolarCouplingTable rdcTable, String medium,
            myDipolarCoupling.Type phiType, myDipolarCoupling.Type psiType, int begin, int end, double Syy, double Szz) {
        Vector<myDipolarCoupling> phiVec = new Vector<myDipolarCoupling>();
        Vector<myDipolarCoupling> psiVec = new Vector<myDipolarCoupling>();
        for (int r = begin; r <= end; r++) {
            myDipolarCoupling dc = rdcTable.getRdc(medium, phiType, r);
            if (dc != null) {
                phiVec.add(new myDipolarCoupling(dc));
            }
        }
        for (int r = begin + 1; r <= end; r++) {
            myDipolarCoupling dc = rdcTable.getRdc(medium, psiType, r);
            if (dc != null) {
                psiVec.add(new myDipolarCoupling(dc));
            }
        }
        if (phiVec.isEmpty() || psiVec.isEmpty()) {
            return INF;
        }
        Matrix rotToPOF = Matrix.identity(3, 3);
        myPair<Double, Integer> phiDev = myAlignmentTensorEstimator.computeRdcSumOfSquaredDeviation(
                frag, phiVec, rotToPOF, -(Syy + Szz), Syy, Szz, myConstantsForRdcs.DmaxScaled.get(phiType.toString()));
        myPair<Double, Integer> psiDev = myAlignmentTensorEstimator.computeRdcSumOfSquaredDeviation(
                frag, psiVec, rotToPOF, -(Syy + Szz), Syy, Szz, myConstantsForRdcs.DmaxScaled.get(psiType.toString()));
        double phiPre = myConstantsForRdcs.DmaxScaled.get(phiType.toString());
        double psiPre = myConstantsForRdcs.DmaxScaled.get(psiType.toString());
        double sum = phiDev.first() / (phiPre * phiPre) + psiDev.first() / (psiPre * psiPre);
        double cnt = phiDev.second() + psiDev.second();
        return Math.sqrt(sum / cnt);
    }

    private static DfsResult dfsSolve(int[] domainSizes, List<TransferTensorSolver.IntervalFactor> factors) {
        int n = domainSizes.length;
        @SuppressWarnings("unchecked")
        List<TransferTensorSolver.IntervalFactor>[] endingAt = new List[n];
        for (int i = 0; i < n; i++) {
            endingAt[i] = new ArrayList<TransferTensorSolver.IntervalFactor>();
        }
        for (TransferTensorSolver.IntervalFactor f : factors) {
            endingAt[f.right()].add(f);
        }

        int[] asg = new int[n];
        int[] bestAsg = new int[n];
        Arrays.fill(asg, -1);
        double[] best = new double[] { INF };
        DfsStats stats = new DfsStats();
        dfsRec(0, domainSizes, endingAt, asg, 0.0, best, bestAsg, stats);
        return new DfsResult(best[0], bestAsg, stats);
    }

    private static void dfsRec(int i, int[] domainSizes, List<TransferTensorSolver.IntervalFactor>[] endingAt,
            int[] asg, double partial, double[] best, int[] bestAsg, DfsStats stats) {
        stats.nodes++;
        if (i == domainSizes.length) {
            stats.leaves++;
            if (partial < best[0]) {
                best[0] = partial;
                System.arraycopy(asg, 0, bestAsg, 0, asg.length);
            }
            return;
        }
        for (int xi = 0; xi < domainSizes[i]; xi++) {
            asg[i] = xi;
            double add = 0.0;
            boolean infeasible = false;
            for (int k = 0; k < endingAt[i].size(); k++) {
                TransferTensorSolver.IntervalFactor f = endingAt[i].get(k);
                int len = f.right() - f.left() + 1;
                int[] local = new int[len];
                for (int t = 0; t < len; t++) {
                    local[t] = asg[f.left() + t];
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
                    dfsRec(i + 1, domainSizes, endingAt, asg, next, best, bestAsg, stats);
                }
            }
            asg[i] = -1;
        }
    }
}
