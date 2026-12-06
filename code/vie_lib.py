"""Two-dimensional TM volume-integral (Lippmann-Schwinger) solver for plasma-sheathed targets, and the fault-tolerant
resource model.

Convention: exp(-i w t); Green's function G(rho) = (i/4) H0^(1)(k0 rho).
Total field: E(x) = E_inc(x) + k0^2 * Int G(x - x') chi(x') E(x') dA',   chi = eps_r - 1.
Discretization: Richmond (1965); square cells are replaced by equal-area disks of radius a = h / sqrt(pi):
  off-diagonal  K_mn = (i pi k0 a / 2) J1(k0 a) H0^(1)(k0 rho_mn)
  self term     K_nn = (i pi / 2) [k0 a H1^(1)(k0 a) + 2i/pi]
so that the linear system is (I - K diag(chi)) E = E_inc. On a uniform grid K is block-Toeplitz, and a matrix-vector
product is evaluated with two zero-padded two-dimensional FFTs.
"""
import numpy as np
from scipy.special import hankel1, jv, jvp, h1vp
from scipy.sparse.linalg import LinearOperator, gmres

C0 = 299_792_458.0
Q_E, EPS0, M_E = 1.602176634e-19, 8.8541878128e-12, 9.1093837015e-31

# ----------------------------------------------------------------------------- geometry / materials
def grid(m, side):
    """m x m cell centres covering a square of the given side [m]; (X, Y, h) is returned."""
    h = side / m
    c = (np.arange(m) - (m - 1) / 2) * h
    X, Y = np.meshgrid(c, c, indexing="ij")
    return X, Y, h

def plasma_eps(f, ne, nu):
    w = 2 * np.pi * f
    return 1 - ne * Q_E ** 2 / (EPS0 * M_E) / (w * (w + 1j * nu))

def density_from_fp(fp):
    return EPS0 * M_E * (2 * np.pi * fp) ** 2 / Q_E ** 2

def sheathed_body(X, Y, f, body_radius=0.05, sheath=0.05, fp_peak=10e9, nu=5e9, peak_frac=0.3,
                  width_frac=0.24, eps_body=4.0 + 0.4j):
    """chi(x) for a lossy dielectric cylinder (a proxy for the vehicle) inside a Gaussian plasma shell.

    The shell occupies body_radius < r < body_radius + sheath; its density peaks at
    body_radius + peak_frac*sheath with Gaussian width width_frac*sheath (the one-dimensional profile wrapped
    around the body: 1.5 cm peak, 1.2 cm width for a 5 cm sheath).
    """
    r = np.hypot(X, Y)
    chi = np.zeros_like(X, dtype=complex)
    chi[r <= body_radius] = eps_body - 1
    shell = (r > body_radius) & (r <= body_radius + sheath)
    ne = density_from_fp(fp_peak) * np.exp(-((r - body_radius - peak_frac * sheath) / (width_frac * sheath)) ** 2)
    chi[shell] = plasma_eps(f, ne[shell], nu) - 1
    return chi

# ----------------------------------------------------------------------------- operator
class VIE2D:
    """Richmond-discretized operator A = I - K diag(chi) on an m x m grid, with FFT matvecs."""

    def __init__(self, k0, h, m, chi):
        self.k0, self.h, self.m = k0, h, m
        self.chi = chi.reshape(-1)
        a = h / np.sqrt(np.pi)
        ka = k0 * a
        # kernel on the (2m-1) x (2m-1) displacement grid, embedded in a 2m x 2m circulant
        d = np.arange(-(m - 1), m) * h
        DX, DY = np.meshgrid(d, d, indexing="ij")
        rho = np.hypot(DX, DY)
        with np.errstate(divide="ignore", invalid="ignore"):
            ker = (1j * np.pi * ka / 2) * jv(1, ka) * hankel1(0, k0 * rho)
        ker[m - 1, m - 1] = (1j * np.pi / 2) * (ka * hankel1(1, ka) + 2j / np.pi)
        P = 2 * m
        pad = np.zeros((P, P), dtype=complex)
        pad[:2 * m - 1, :2 * m - 1] = ker
        pad = np.roll(pad, (-(m - 1), -(m - 1)), axis=(0, 1))   # displacement 0 at index 0
        self.Khat = np.fft.fft2(pad)                            # diagonal of K in the padded Fourier basis
        self.P = P
        self.n_matvec = 0

    def K(self, v):
        P, m = self.P, self.m
        buf = np.zeros((P, P), dtype=complex)
        buf[:m, :m] = v.reshape(m, m)
        return np.fft.ifft2(self.Khat * np.fft.fft2(buf))[:m, :m].reshape(-1)

    def matvec(self, x):
        self.n_matvec += 1
        return x - self.K(self.chi * x)

    def dense(self):
        """Explicit matrix (small m only), used for condition numbers."""
        M = self.m * self.m
        A = np.empty((M, M), dtype=complex)
        e = np.zeros(M, dtype=complex)
        for j in range(M):
            e[:] = 0; e[j] = 1
            A[:, j] = self.matvec(e)
        self.n_matvec -= M
        return A

    def solve(self, b, tol=1e-6, restart=1500, maxiter=4):
        """GMRES solve with a long restart (1500), so that iteration counts are not inflated by restart stagnation."""
        M = self.m * self.m
        op = LinearOperator((M, M), matvec=self.matvec, dtype=complex)
        it = [0]
        def cb(_):
            it[0] += 1
        x, info = gmres(op, b, rtol=tol, restart=restart, maxiter=maxiter, callback=cb, callback_type="pr_norm")
        return x, it[0], info

    def subnormalization(self):
        """alpha for a block encoding of A built as I - F^dag D F diag(chi): 1 + max|Khat| max|chi|."""
        return 1 + np.max(np.abs(self.Khat)) * np.max(np.abs(self.chi))

def plane_wave(X, Y, k0, phi=0.0):
    return np.exp(1j * k0 * (X * np.cos(phi) + Y * np.sin(phi))).reshape(-1)

def far_field(E, chi, X, Y, h, k0, phis):
    """2-D far-field pattern F(phi), defined by E_s ~ sqrt(2/(pi k0 r)) e^{i(k0 r - pi/4)} F(phi):
    F(phi) = (i/4) k0^2 h^2 sum chi E exp(-i k0 (x cos phi + y sin phi))   (cell-centre quadrature)."""
    J = (chi.reshape(-1) * E)
    x, y = X.reshape(-1), Y.reshape(-1)
    return np.array([(1j / 4) * k0 ** 2 * h ** 2 * np.sum(J * np.exp(-1j * k0 * (x * np.cos(p) + y * np.sin(p))))
                     for p in phis])

def mie_cylinder_far_field(k0, R, eps, phis, n_max=None):
    """Exact TM far field of a homogeneous cylinder (radius R, permittivity eps) for a plane wave along +x,
    in the same normalization as far_field(): F(phi) = sum_n (-i)^n i^n a_n e^{in phi} (Mie series)."""
    k1 = k0 * np.sqrt(eps + 0j)
    x0, x1 = k0 * R, k1 * R
    n_max = n_max or int(abs(x1) + 4 * abs(x1) ** (1 / 3) + 10)
    n = np.arange(-n_max, n_max + 1)
    num = k1 * jv(n, x0) * jvp(n, x1) - k0 * jvp(n, x0) * jv(n, x1)
    den = k1 * hankel1(n, x0) * jvp(n, x1) - k0 * h1vp(n, x0) * jv(n, x1)
    a = -num / den
    # E_s = sum i^n a_n H_n(k0 r) e^{in phi};  H_n(z) ~ sqrt(2/(pi z)) e^{i(z - n pi/2 - pi/4)}
    # => F(phi) = sum_n i^n a_n (-i)^n e^{in phi} = sum_n a_n e^{in phi}
    return np.array([np.sum(a * np.exp(1j * n * p)) for p in phis])

# ----------------------------------------------------------------------------- resource model
def qlsa_queries(kappa, eps=1e-2):
    """Expected block-encoding queries of the randomized adiabatic QLSA of Jennings et al. (2023), Thm. 1,
    for a block encoding of A/alpha with condition number kappa (natural logs; valid eps<=0.24, kappa>=sqrt 12)."""
    k = np.maximum(np.asarray(kappa, dtype=float), np.sqrt(12))
    L = np.log(2 * k + 3)
    q_star = (1741 * np.e / 500) * np.sqrt(k ** 2 + 1) * ((133 / 125 + 4 / (25 * k ** (1 / 3))) * np.pi * L + 1) \
             + (351 / 50) * L ** 2 * (np.log(451 * L ** 2 / eps) + 1) + k * np.log(32 / eps)
    return q_star / (0.39 - 0.204 * eps)

def toffoli_mult(b):
    """Toffolis for one b-bit fixed-point multiplication (schoolbook, ~b^2)."""
    return b ** 2

def rotation_T(eps_rot=1e-10):
    """T gates for one arbitrary single-qubit rotation (Ross-Selinger: ~3 log2(1/eps) + O(1))."""
    return 3 * np.log2(1 / eps_rot) + 10

def qft_T(n, eps_rot=1e-10):
    """T gates of an approximate QFT on n qubits in which log2(n)+3 rotations per qubit are kept."""
    per = min(n, int(np.ceil(np.log2(max(n, 2)))) + 3)
    return n * per * 2 * rotation_T(eps_rot)          # controlled rotation ~ 2 rotations

def block_encoding_T(n_space, b=16, mults_green=20, mults_field=15, mults_angle=6, eps_rot=1e-10, t_per_toff=4):
    """T-count of one query to a block encoding of A/alpha = (I - F^dag D F chi)/alpha.

    n_space: qubits of the padded spatial register (2-D: both coordinates).
    Arithmetic oracles (computed and uncomputed): Green's-function symbol D(k) (mults_green b-bit
    multiplications), the field chi(x) (mults_field), and the value-to-rotation-angle maps (mults_angle each).
    Two 2-D QFTs (F, F^dag), two diagonal rotations, and an LCU with I.
    """
    arith = 2 * (mults_green + mults_field + 2 * mults_angle) * toffoli_mult(b) * t_per_toff
    qfts = 2 * qft_T(n_space, eps_rot)
    rots = 2 * rotation_T(eps_rot) * b                 # controlled rotations driven by b-bit angle registers
    lcu = 4 * rotation_T(eps_rot)
    return arith + qfts + rots + lcu

def amplitude_estimation_calls(n_rx, rho=0.217):
    """Calls required to estimate the template overlap amplitude to the precision set by detection theory.

    A T-error standard deviation rho*sigma_T is tolerated by detection (rho = 0.217 <-> 0.1 dB by the
    5 log10(1+rho^2) law), with sigma_T ~ 1/n_rx; the amplitude a = sqrt(T) ~ 1/sqrt(n_rx) under H0, so that
    delta_a ~ rho/(2 sqrt(n_rx)). Amplitude estimation reaches delta_a with ~pi/(2 delta_a) calls; a factor 2 is
    included for the template norm.
    """
    delta_a = rho / (2 * np.sqrt(n_rx))
    return 2 * np.pi / (2 * delta_a)

def classical_fft_gmres_flops(m, iters):
    """Flops of FFT-accelerated GMRES on an m x m grid: per matvec two complex FFTs of (2m)^2 points
    (~5 L log2 L flops each) plus pointwise work, plus GMRES orthogonalization (~8 M flops x iters/2)."""
    L = (2 * m) ** 2
    per_mv = 2 * 5 * L * np.log2(L) + 8 * L
    ortho = 8 * m * m * iters / 2
    return iters * (per_mv + ortho)

# ----------------------------------------------------------------------------- conditioning (matrix-free)
def _adjoint(op, y):
    """A^H y for A = I - K diag(chi); K is complex symmetric, so K^H y = conj(K conj(y))."""
    return y - np.conj(op.chi) * np.conj(op.K(np.conj(y)))

def estimate_kappa(op, n_iter=30, tol=1e-9, seed=0):
    """Condition number of A from power iteration on A^H A (sigma_max) and inverse iteration (sigma_min);
    in each inverse step, A^H z = x and then A w = z are solved with GMRES."""
    M = op.m * op.m
    rng = np.random.default_rng(seed)
    x = rng.normal(size=M) + 1j * rng.normal(size=M); x /= np.linalg.norm(x)
    for _ in range(n_iter):
        y = _adjoint(op, op.matvec(x)); smax2 = np.linalg.norm(y); x = y / smax2
    opH = LinearOperator((M, M), matvec=lambda v: _adjoint(op, v), dtype=complex)
    opA = LinearOperator((M, M), matvec=op.matvec, dtype=complex)
    x = rng.normal(size=M) + 1j * rng.normal(size=M); x /= np.linalg.norm(x)
    lam = None
    for _ in range(n_iter):
        z, _ = gmres(opH, x, rtol=tol, restart=600, maxiter=20)
        w, _ = gmres(opA, z, rtol=tol, restart=600, maxiter=20)
        nw = np.linalg.norm(w); lam_new = 1 / nw; x = w / nw
        if lam is not None and abs(lam_new - lam) < 1e-4 * lam:
            lam = lam_new; break
        lam = lam_new
    return float(np.sqrt(smax2 / lam)), float(np.sqrt(smax2)), float(np.sqrt(lam))

# ----------------------------------------------------------------------------- absorption bound on kappa
def absorption_gamma(chi):
    """gamma = min over the scatterer of Im(chi)/|chi|^2 (zero if any scatterer cell is lossless)."""
    c = chi.reshape(-1); S = np.abs(c) > 0
    return float(np.min(c[S].imag / np.abs(c[S]) ** 2))

def inverse_norm_bound(op, K_norm=None):
    """Absorption bound: with j = chi*E on the scatterer S, (chi_S^{-1} - K_SS) j = E_inc,S and E = E_inc + K j.
    If Im K_SS is positive semidefinite, |<j,(chi^{-1}-K) j>| >= gamma ||j||^2, hence
        ||A^{-1}|| <= 1 + ||K|| / gamma,   gamma = min_S Im(chi)/|chi|^2.
    By default, ||K|| is taken as max|Khat| (an upper bound from the circulant embedding)."""
    g = absorption_gamma(op.chi)
    if g <= 0:
        return np.inf
    kn = np.max(np.abs(op.Khat)) if K_norm is None else K_norm
    return 1 + kn / g
