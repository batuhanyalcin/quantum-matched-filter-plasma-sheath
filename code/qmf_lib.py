"""Building blocks of the quantum matched-filter (QMF) study: sheath physics, templates, detectors, circuits, sequential
detection and calibration.

The physics and detector definitions are collected in one module, so that the simulations, the hardware campaign and the
analyses use identical code.
"""
import numpy as np
from scipy.stats import rankdata, beta
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation, UnitaryGate, Isometry

C0, Q_E, EPS0, M_E = 299_792_458.0, 1.602176634e-19, 8.8541878128e-12, 9.1093837015e-31

# ----------------------------------------------------------------------------- sheath physics
def density_from_fp(fp):
    """Electron density [m^-3] for which the plasma frequency equals fp [Hz]."""
    return EPS0 * M_E * (2 * np.pi * fp) ** 2 / Q_E ** 2

def drude_eps(f, ne, nu):
    """Cold collisional plasma permittivity, exp(-i w t) convention."""
    w = 2 * np.pi * f
    return 1 - ne * Q_E ** 2 / (EPS0 * M_E) / (w * (w + 1j * nu))

def slab_transmission(f, ne_layers, dz, nu):
    """Transmission and reflection coefficients (t, r) of a layered slab in vacuum at normal incidence (characteristic-matrix method)."""
    M = np.eye(2, dtype=complex)
    for ne in ne_layers:
        n = np.sqrt(drude_eps(f, ne, nu) + 0j)
        if n.imag < 0:
            n = -n
        d = 2 * np.pi * f / C0 * n * dz
        M = M @ np.array([[np.cos(d), -1j * np.sin(d) / n], [-1j * n * np.sin(d), np.cos(d)]])
    B, C = M[0, 0] + M[0, 1], M[1, 0] + M[1, 1]
    return 2 / (B + C), (B - C) / (B + C)

def sheath_profile(fp_peak, center=0.015, width=0.012, L=0.05, K=100):
    """Gaussian electron-density profile sampled at K layer mid-points; (ne, dz) is returned."""
    dz = L / K
    z = (np.arange(K) + 0.5) * dz
    return density_from_fp(fp_peak) * np.exp(-((z - center) / width) ** 2), dz

def two_way_channel(freqs, fp_peak=10e9, nu=5e9, center=0.015, width=0.012, L=0.05, K=100):
    ne, dz = sheath_profile(fp_peak, center, width, L, K)
    return np.array([slab_transmission(f, ne, dz, nu)[0] for f in freqs]) ** 2

def template(freqs, R=0.10, **sheath):
    """Noiseless return s_k = H(f_k) exp(i 4 pi f_k R / c)."""
    return two_way_channel(freqs, **sheath) * np.exp(1j * 4 * np.pi * freqs * R / C0)

# ----------------------------------------------------------------------------- data + detectors
def draw_returns(s_true, n_trials, snr_db, present, rng):
    """Received vectors (one per row) under H1 (present) or H0, with SNR = ||s||^2 / sigma^2."""
    N = len(s_true)
    sigma2 = np.vdot(s_true, s_true).real / 10 ** (snr_db / 10)
    w = np.sqrt(sigma2 / 2) * (rng.normal(size=(n_trials, N)) + 1j * rng.normal(size=(n_trials, N)))
    if not present:
        return w
    return np.exp(1j * rng.uniform(0, 2 * np.pi, size=(n_trials, 1))) * s_true + w

def nmf(R, s):
    R = np.atleast_2d(R)
    return np.abs(R @ s.conj()) ** 2 / (np.vdot(s, s).real * np.sum(np.abs(R) ** 2, axis=1))

def msd(R, U):
    """Matched subspace detector ||U^H r||^2 / ||r||^2 for orthonormal columns U (N x k)."""
    R = np.atleast_2d(R)
    return np.sum(np.abs(R @ U.conj()) ** 2, axis=1) / np.sum(np.abs(R) ** 2, axis=1)

def null_sigma(N, k=1):
    """Standard deviation of the Beta(k, N-k) null distribution of the NMF (k = 1) or of the MSD of rank k."""
    a, b = k, N - k
    return np.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))

def cfar_threshold(N, pfa, k=1):
    """Analytic CFAR threshold: upper-pfa quantile of Beta(k, N-k)."""
    return beta.ppf(1 - pfa, k, N - k)

def auc(t0, t1):
    t0, t1 = np.asarray(t0), np.asarray(t1)
    r = rankdata(np.concatenate([t0, t1]))
    return (r[len(t0):].sum() - len(t1) * (len(t1) + 1) / 2) / (len(t0) * len(t1))

def pd_at_pfa(t0, t1, pfa):
    return float(np.mean(np.asarray(t1) > np.quantile(t0, 1 - pfa)))

def auc_diff_ci(t0q, t1q, t0c, t1c, n_boot=500, seed=0):
    b = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i0 = b.integers(0, len(t0q), len(t0q)); i1 = b.integers(0, len(t1q), len(t1q))
        d.append(auc(t0q[i0], t1q[i1]) - auc(t0c[i0], t1c[i1]))
    return np.percentile(d, [2.5, 97.5])

def pd_curve(s, snr_grid, stat, eta, rng, n=20000):
    """Exact P_D at the fixed threshold eta for the statistic stat(R) over an SNR grid."""
    return np.array([np.mean(stat(draw_returns(s, n, x, True, rng)) > eta) for x in snr_grid])

def snr_equivalent(pd, curve, snr_grid):
    return np.interp(pd, curve, snr_grid)

# ----------------------------------------------------------------------------- circuits
def overlap_circuit(r, s):
    """Overlap circuit: r_hat is loaded, s_hat is unloaded and all qubits are measured, so that P(0^n) = |<s_hat|r_hat>|^2."""
    n = int(np.log2(len(r)))
    qc = QuantumCircuit(n, name="qmf")
    qc.append(StatePreparation(r / np.linalg.norm(r)), range(n))
    qc.barrier()
    qc.append(StatePreparation(s / np.linalg.norm(s)).inverse(), range(n))
    qc.measure_all()
    return qc

def complete_unitary(U_k, rng=None):
    """N x k orthonormal columns are completed to an N x N unitary (QR decomposition of [U_k, random])."""
    rng = rng or np.random.default_rng(0)
    N, k = U_k.shape
    X = np.hstack([U_k, rng.normal(size=(N, N - k)) + 1j * rng.normal(size=(N, N - k))])
    Q, R = np.linalg.qr(X)
    Q = Q * (np.diag(R) / np.abs(np.diag(R)))           # column phases are fixed so that Q[:, :k] == U_k
    return Q

def subspace_circuit(r, U_full):
    """Subspace circuit: r_hat is loaded, U^dagger is applied and all qubits are measured; P(j) = |<u_j|r_hat>|^2, so that sum_{j<k} P(j) equals the MSD of rank k."""
    n = int(np.log2(len(r)))
    qc = QuantumCircuit(n, name="msd")
    qc.append(StatePreparation(r / np.linalg.norm(r)), range(n))
    qc.barrier()
    qc.append(UnitaryGate(U_full.conj().T), range(n))
    qc.measure_all()
    return qc

def schmidt_truncate(psi, chi, n_a=None):
    """Rank-chi Schmidt truncation of an n-qubit state across the (A = low qubits | B = high) cut."""
    n = int(np.log2(len(psi)))
    n_a = n // 2 if n_a is None else n_a
    # Qiskit index k = a + 2^n_a * b  ->  matrix M[b, a]
    M = psi.reshape(2 ** (n - n_a), 2 ** n_a)
    Ub, lam, Vah = np.linalg.svd(M, full_matrices=False)
    lam = lam[:chi] / np.linalg.norm(lam[:chi])
    return Ub[:, :chi], lam, Vah[:chi, :].T, n_a        # b-vectors, Schmidt coeffs, a-vectors

def schmidt_state(Ub, lam, Va, n_a):
    return (Ub @ np.diag(lam) @ Va.T).reshape(-1)

def schmidt_prep_circuit(Ub, lam, Va, n_a, n):
    """Plesch-Brukner style preparation of a rank-chi Schmidt state (chi a power of two)."""
    chi = len(lam); m = int(np.log2(chi)); n_b = n - n_a
    qc = QuantumCircuit(n)
    A, B = list(range(n_a)), list(range(n_a, n))
    if m > 0:
        qc.append(StatePreparation(lam.astype(complex)), A[:m])
        for j in range(m):
            qc.cx(A[j], B[j])
    else:
        pass                                              # chi = 1: product state, no entangling gates
    if m == 0:                                            # only the first column is used
        qc.append(StatePreparation(Va[:, 0].astype(complex)), A)
        qc.append(StatePreparation(Ub[:, 0].astype(complex)), B)
    else:                                                 # isometry on m input qubits; the remaining qubits start in |0>
        qc.append(Isometry(Va.astype(complex), 0, 0), A)
        qc.append(Isometry(Ub.astype(complex), 0, 0), B)
    return qc

def truncated_vector(v, chi):
    """Normalized rank-chi Schmidt approximation of v (None = exact)."""
    v = v / np.linalg.norm(v)
    if chi is None:
        return v
    t = schmidt_truncate(v, chi)
    return schmidt_state(*t[:3], t[3])

def _load(v, chi, n):
    if chi is None:
        qc = QuantumCircuit(n); qc.append(StatePreparation(v / np.linalg.norm(v)), range(n)); return qc
    return schmidt_prep_circuit(*schmidt_truncate(v / np.linalg.norm(v), chi), n)

def approx_overlap_circuit(r, s, chi_r=None, chi_s=1):
    """Overlap circuit with the data loaded at Schmidt rank chi_r and the template at rank chi_s
    (None = exact StatePreparation). P(0^n) = |<s_chi|r_chi>|^2."""
    n = int(np.log2(len(r)))
    qc = QuantumCircuit(n)
    qc.compose(_load(r, chi_r, n), inplace=True)
    qc.barrier()
    qc.compose(_load(s, chi_s, n).inverse(), inplace=True)
    qc.measure_all()
    return qc

def two_qubit_count(qc):
    return sum(1 for ins in qc.data if ins.operation.num_qubits == 2)

def p_zero(result, n):
    out = []
    for pub in result:
        c = pub.data.meas.get_counts()
        out.append(c.get("0" * n, 0) / sum(c.values()))
    return np.array(out)

def zero_indicator(result, n):
    """Per-shot 0/1 indicator of the all-zeros outcome, in shot order, for every PUB."""
    return [np.array([b == "0" * n for b in pub.data.meas.get_bitstrings()], dtype=np.int8) for pub in result]

# ----------------------------------------------------------------------------- sequential (SPRT) detection
def sprt_decide(k_ones, S_max, p_thr, delta, alpha, beta_, rng):
    """Wald SPRT on the shot record of one circuit, read in a random (statistically exact) order.

    k_ones of S_max shots gave 0^n. The hypothesis p = p_thr - delta ("no target") is tested against p = p_thr + delta
    ("target") with error targets alpha and beta_. (decision, shots_used) is returned; at S_max, the fixed-shot rule
    p_hat > p_thr is applied.
    """
    pa, pb = max(p_thr - delta, 1e-6), min(p_thr + delta, 1 - 1e-6)
    up, dn = np.log(pb / pa), np.log((1 - pb) / (1 - pa))
    A, B = np.log((1 - beta_) / alpha), np.log(beta_ / (1 - alpha))
    seq = np.zeros(S_max, dtype=np.int8); seq[:k_ones] = 1; rng.shuffle(seq)
    llr = np.cumsum(np.where(seq == 1, up, dn))
    hit = np.flatnonzero((llr >= A) | (llr <= B))
    if hit.size:
        j = hit[0]
        return bool(llr[j] >= A), j + 1
    return bool(k_ones / S_max > p_thr), S_max

def sprt_batch(k_ones, S_max, p_thr, delta, alpha, beta_, seed=0):
    rng = np.random.default_rng(seed)
    out = [sprt_decide(int(k), S_max, p_thr, delta, alpha, beta_, rng) for k in k_ones]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])

# ----------------------------------------------------------------------------- calibration / analysis
def fidelity_from_cal(p_cal, N):
    """Global-depolarizing fidelity from calibration circuits (ideal P0 = 1)."""
    return (np.mean(p_cal) - 1 / N) / (1 - 1 / N)

def affine_correct(p0, f, N):
    """Affine correction: P0 = f T + (1 - f)/N is inverted for T (f may be a per-circuit array)."""
    return (np.asarray(p0) - (1 - np.asarray(f)) / N) / np.asarray(f)

def rho2_h0(t_hat_h0, t_exact_h0, N, k=1):
    """Noise-to-null-spread ratio: Var(T_hat - T | H0) / sigma_T^2."""
    return float(np.var(np.asarray(t_hat_h0) - np.asarray(t_exact_h0)) / null_sigma(N, k) ** 2)

def predicted_loss_db(rho2):
    """Low-SNR deflection law for signal-independent error: 5 log10(1 + rho^2) dB."""
    return 5 * np.log10(1 + np.asarray(rho2))

def f_star(N, shots):
    """Break-even depolarizing fidelity: shot noise equals the null spread of the NMF."""
    return np.sqrt((N + 1) / shots)

def three_qubit_chains(backend, max_score=0.5):
    """All linear 3-qubit chains (a-m-c) of a backend, scored by summed ECR/CZ + readout error."""
    t = backend.target
    two_q = "ecr" if "ecr" in t.operation_names else ("cz" if "cz" in t.operation_names else "cx")
    ro = {q: (t["measure"][(q,)].error or 0.0) for q in range(backend.num_qubits)}
    und = {}
    for k, v in t[two_q].items():
        und[frozenset(k)] = min(und.get(frozenset(k), 1.0), (v.error if v is not None and v.error is not None else 1.0))
    adj = {}
    for k in und:
        a, c = tuple(k); adj.setdefault(a, set()).add(c); adj.setdefault(c, set()).add(a)
    chains = []
    for m in adj:
        nb = sorted(adj[m])
        for i in range(len(nb)):
            for j in range(i + 1, len(nb)):
                a, c = nb[i], nb[j]
                sc = und[frozenset((a, m))] + und[frozenset((m, c))] + ro[a] + ro[m] + ro[c]
                if sc < max_score:
                    chains.append((sc, (a, m, c)))
    return sorted(chains)

def linear_chains(backend, n, max_score=0.5):
    """All simple linear paths of n physical qubits, scored by summed 2-qubit + readout error (lowest first)."""
    t = backend.target
    two_q = "ecr" if "ecr" in t.operation_names else ("cz" if "cz" in t.operation_names else "cx")
    ro = {q: ((t["measure"][(q,)].error if t["measure"][(q,)] is not None else None) or 0.0)
          for q in range(backend.num_qubits) if (q,) in t["measure"]}
    und = {}
    for k, v in t[two_q].items():
        e = v.error if (v is not None and v.error is not None) else 1.0
        und[frozenset(k)] = min(und.get(frozenset(k), 1.0), e)
    adj = {}
    for k in und:
        a, c = tuple(k); adj.setdefault(a, set()).add(c); adj.setdefault(c, set()).add(a)
    seen, out = set(), []
    def walk(path):
        if len(path) == n:
            key = tuple(path) if path[0] < path[-1] else tuple(reversed(path))
            if key not in seen:
                seen.add(key)
                sc = sum(und[frozenset((path[i], path[i + 1]))] for i in range(n - 1)) + sum(ro.get(q, 1.0) for q in path)
                if sc < max_score:
                    out.append((sc, key))
            return
        for nb in adj.get(path[-1], ()):
            if nb not in path:
                walk(path + [nb])
    for q in adj:
        walk([q])
    return sorted(out)
