"""
Core routines for hydraulic flow unit (HFU) classification from routine core
analysis: RQI, normalized porosity, FZI, the slope (cumulative-frequency,
segmented regression) method, the discrete rock type (DRT) method, in-sample
permeability reproduction and a Monte Carlo test of measurement uncertainty.

Units: porosity as a fraction, permeability in mD, RQI and FZI in um.
The browser tool in docs/index.html implements the same equations.
"""
import numpy as np


# ------------------------------------------------------------------ basics
def phi_z(phi):
    """Normalized porosity, phi / (1 - phi)."""
    return phi / (1 - phi)


def rqi(phi, k):
    """Reservoir quality index (um), 0.0314 sqrt(k / phi)."""
    return 0.0314 * np.sqrt(k / phi)


def fzi(phi, k):
    """Flow zone indicator (um), RQI / phi_z."""
    return rqi(phi, k) / phi_z(phi)


# ------------------------------------------------------------------ slope method
def segment(x_unsorted, K=4, min_pts=3):
    """Globally optimal K-segment straight-line fit of log10(cumulative %)
    against sorted log10 FZI (dynamic programming, Bai and Perron 2003).

    Returns (limits, cuts, x_sorted, y): limits in log10 FZI, placed midway
    between the last plug of a segment and the first plug of the next;
    cuts as (start, end) index ranges of the sorted data (end exclusive).
    """
    x = np.sort(np.asarray(x_unsorted, float))
    n = len(x)
    y = np.log10(100 * np.arange(1, n + 1) / n)
    S = lambda v: np.r_[0, np.cumsum(v)]
    sx, sy, sxx, sxy, syy = S(x), S(y), S(x * x), S(x * y), S(y * y)
    i = np.arange(n + 1)[:, None]
    j = np.arange(n + 1)[None, :]
    m = (j - i).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        Sx = sx[j] - sx[i]
        Sy = sy[j] - sy[i]
        Cxx = sxx[j] - sxx[i] - Sx * Sx / m
        Cxy = sxy[j] - sxy[i] - Sx * Sy / m
        Cyy = syy[j] - syy[i] - Sy * Sy / m
        C = Cyy - np.where(Cxx > 1e-15, Cxy * Cxy / Cxx, 0.0)
    C[m < min_pts] = np.inf
    F = np.full((K + 1, n + 1), np.inf)
    A = np.zeros((K + 1, n + 1), int)
    F[0, 0] = 0.0
    for q in range(1, K + 1):
        cand = F[q - 1][:, None] + C
        A[q] = np.argmin(cand, axis=0)
        F[q] = cand[A[q], np.arange(n + 1)]
    if not np.isfinite(F[K, n]):
        raise ValueError(f"cannot fit {K} segments with at least {min_pts} plugs each (n = {n})")
    cuts, jj = [], n
    for q in range(K, 0, -1):
        ii = A[q, jj]
        cuts.append((ii, jj))
        jj = ii
    cuts = cuts[::-1]
    limits = np.array([(x[a - 1] + x[a]) / 2 for a, _ in cuts[1:]])
    return limits, cuts, x, y


def gmm_bic(x, K, max_iter=500, tol=1e-8):
    """BIC of a K-component 1-D Gaussian mixture of x fitted by EM, started
    from K equal-count blocks of the sorted data (same as the browser tool)."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    floor = 1e-4 * (x[-1] - x[0]) ** 2 + 1e-12
    blocks = [x[int(np.floor(c * n / K)):int(np.floor((c + 1) * n / K))] for c in range(K)]
    w = np.full(K, 1.0 / K)
    m = np.array([b.mean() for b in blocks])
    v = np.array([max(floor, ((b - b.mean()) ** 2).mean()) for b in blocks])
    ll = -np.inf
    for _ in range(max_iter):
        dens = w * np.exp(-0.5 * (x[:, None] - m) ** 2 / v) / np.sqrt(2 * np.pi * v)
        s = np.maximum(dens.sum(1), 1e-300)
        L = np.log(s).sum()
        r = dens / s[:, None]
        nc = np.maximum(r.sum(0), 1e-9)
        m = (r * x[:, None]).sum(0) / nc
        v = np.maximum(floor, (r * (x[:, None] - m) ** 2).sum(0) / nc)
        w = nc / n
        if L - ll < tol:
            ll = L
            break
        ll = L
    return -2 * ll + (3 * K - 1) * np.log(n)


def choose_k(log_fzi, k_max=8, min_pts=3):
    """Number of log-normal FZI populations: K (1..k_max) with the lowest BIC
    of a Gaussian mixture of log10 FZI. Returns (K, {K: BIC})."""
    ks = range(1, min(k_max, len(log_fzi) // min_pts) + 1)
    bic = {K: float(gmm_bic(log_fzi, K)) for K in ks}
    return min(bic, key=bic.get), bic


def label_by_limits(log_fzi, limits):
    """Unit index (1..K) of each plug for given limits in log10 FZI."""
    return np.searchsorted(limits, log_fzi) + 1


def slope_units(phi, k, K=4, min_pts=3):
    lf = np.log10(fzi(phi, k))
    limits, cuts, _, _ = segment(lf, K, min_pts)
    return label_by_limits(lf, limits), limits


# ------------------------------------------------------------------ DRT method
def drt(phi, k, c=10.6):
    """Discrete rock type, round(2 ln FZI + c) (Guo et al., 2005)."""
    return np.round(2 * np.log(fzi(phi, k)) + c).astype(int)


# ------------------------------------------------------------------ evaluation
def fit_stats(labels, phi, k):
    """In-sample permeability reproduction: each unit predicts
    k = 1014 FZI_u^2 phi^3 / (1 - phi)^2 with FZI_u the geometric mean FZI of
    the unit. Returns dict with R2, RMSE (log10 k), AIC, BIC and predictions."""
    lf = np.log10(fzi(phi, k))
    logk = np.log10(k)
    pred = np.empty(len(k))
    for u in np.unique(labels):
        m = labels == u
        f = 10 ** lf[m].mean()
        pred[m] = np.log10(1014 * f * f * phi[m] ** 3 / (1 - phi[m]) ** 2)
    e = pred - logk
    n, p = len(k), len(np.unique(labels))
    sse = float(e @ e)
    return dict(units=p, R2=1 - sse / ((logk - logk.mean()) ** 2).sum(),
                RMSE=np.sqrt(sse / n), AIC=n * np.log(sse / n) + 2 * p,
                BIC=n * np.log(sse / n) + p * np.log(n), log10_k_pred=pred)


def monte_carlo(phi, k, K=4, min_pts=3, drt_c=10.6, sd_phi=0.005, sd_lnk=0.20,
                R=3000, seed=1):
    """Perturb porosity (absolute, normal) and permeability (log-normal)
    independently, recompute FZI and count reclassified plugs.

    Returns dict of per-realization reclassification percentages for the
    slope method with fixed limits, the slope method with limits re-derived in
    every realization, and DRT, plus per-plug retention probabilities."""
    lf = np.log10(fzi(phi, k))
    lim0, *_ = segment(lf, K, min_pts)
    base_s = label_by_limits(lf, lim0)
    base_d = np.round(2 * np.log(10 ** lf) + drt_c).astype(int)
    rng = np.random.default_rng(seed)
    P = phi[None, :] + sd_phi * rng.standard_normal((R, len(phi)))
    KK = k[None, :] * np.exp(sd_lnk * rng.standard_normal((R, len(k))))
    LF = np.log10(fzi(P, KK))
    Ls = label_by_limits(LF, lim0)
    Ld = np.round(2 * np.log(10 ** LF) + drt_c).astype(int)
    Lf = np.array([label_by_limits(LF[r], segment(LF[r], K, min_pts)[0]) for r in range(R)])
    out = {}
    for name, L, b in (("slope_fixed", Ls, base_s), ("slope_rederived", Lf, base_s), ("drt", Ld, base_d)):
        changed = L != b[None, :]
        out[name] = dict(pct=100 * changed.mean(1), retention=1 - changed.mean(0))
    return out
