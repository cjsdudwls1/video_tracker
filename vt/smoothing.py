"""Camera-path smoothers for one coordinate. Inputs are in frame-height units (scale invariant).

raw       - interpolated detections, no smoothing (baseline)
ema       - causal exponential moving average (what a naive live implementation would do)
one_euro  - causal One-Euro filter (adaptive cutoff: smooth when slow, responsive when fast)
kalman    - constant-velocity Kalman + RTS smoother (offline, zero lag)
deadzone  - zero-phase prefilter + "camera operator": ignore motion inside a dead zone,
            limited pan speed/acceleration, run forward+backward to cancel lag
l1        - L1-optimal path (Grundmann et al. 2011 style LP): piecewise static / constant
            velocity / smooth-transition path, with hard constraint that the subject box stays
            inside the crop. Offline only.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import linprog

METHODS = ("raw", "ema", "one_euro", "kalman", "deadzone", "l1")


def ema(x, fps, tau=0.25):
    a = 1 - np.exp(-1 / (tau * fps))
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = y[i - 1] + a * (x[i] - y[i - 1])
    return y


def one_euro(x, fps, min_cutoff=0.4, beta=4.0, d_cutoff=1.0):
    def alpha(cut):
        te = 1.0 / fps
        r = 2 * np.pi * cut * te
        return r / (r + 1)

    y = np.empty_like(x)
    y[0] = x[0]
    dx_prev = 0.0
    for i in range(1, len(x)):
        dx = (x[i] - y[i - 1]) * fps
        ad = alpha(d_cutoff)
        dx_hat = ad * dx + (1 - ad) * dx_prev
        cut = min_cutoff + beta * abs(dx_hat)
        a = alpha(cut)
        y[i] = a * x[i] + (1 - a) * y[i - 1]
        dx_prev = dx_hat
    return y


def kalman(x, fps, q=0.6, r=0.02):
    """Constant-velocity model. q: accel noise std (H/s^2), r: measurement noise std (H)."""
    dt = 1.0 / fps
    F = np.array([[1, dt], [0, 1]])
    Q = q ** 2 * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    Hm = np.array([[1.0, 0.0]])
    R = r ** 2
    n = len(x)
    xs = np.zeros((n, 2)); Ps = np.zeros((n, 2, 2))
    xp = np.zeros((n, 2)); Pp = np.zeros((n, 2, 2))
    s = np.array([x[0], 0.0]); P = np.eye(2)
    for i in range(n):
        if i:
            s = F @ s; P = F @ P @ F.T + Q
        xp[i], Pp[i] = s, P
        K = P @ Hm.T / (Hm @ P @ Hm.T + R)
        s = s + (K * (x[i] - Hm @ s)).ravel()
        P = (np.eye(2) - K @ Hm) @ P
        xs[i], Ps[i] = s, P
    for i in range(n - 2, -1, -1):   # RTS backward pass
        C = Ps[i] @ F.T @ np.linalg.inv(Pp[i + 1])
        xs[i] = xs[i] + C @ (xs[i + 1] - xp[i + 1])
        Ps[i] = Ps[i] + C @ (Ps[i + 1] - Pp[i + 1]) @ C.T
    return xs[:, 0]


def _operator(x, fps, dz, vmax, amax):
    y = np.empty_like(x)
    y[0] = x[0]
    v = 0.0
    dt = 1.0 / fps
    for i in range(1, len(x)):
        err = x[i] - y[i - 1]
        excess = np.sign(err) * max(0.0, abs(err) - dz)
        v_des = np.clip(excess * 4.0, -vmax, vmax)     # close the excess in ~0.25 s
        v += np.clip(v_des - v, -amax * dt, amax * dt)
        y[i] = y[i - 1] + v * dt
    return y


def deadzone(x, fps, dz=0.03, vmax=0.8, amax=3.0):
    """dz in H, vmax in H/s, amax in H/s^2."""
    xf = gaussian_filter1d(x, sigma=0.08 * fps)
    fwd = _operator(xf, fps, dz, vmax, amax)
    bwd = _operator(xf[::-1], fps, dz, vmax, amax)[::-1]
    return 0.5 * (fwd + bwd)


def l1_path(x, fps, lo=None, hi=None, w_c=1.0, w1=0.25, w2=0.04, w3=0.004):
    """min  integral( w_c|p-x| + w1|p'| + w2|p''| + w3|p'''| ) dt   s.t. lo <= p <= hi
    Derivatives are in per-second units so weights don't depend on fps.
    `lo/hi` encode "subject box inside crop" and "crop inside frame"."""
    n = len(x)
    dt = 1.0 / fps
    if lo is None:
        lo = np.full(n, -np.inf)
    if hi is None:
        hi = np.full(n, np.inf)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)   # infeasible frames: caller already merged
    I = sparse.identity(n, format="csr")
    D = [sparse.diags([-1, 1], [0, 1], shape=(n - 1, n), dtype=float) / dt]
    D.append(sparse.diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n), dtype=float) / dt ** 2)
    D.append(sparse.diags([-1, 3, -3, 1], [0, 1, 2, 3], shape=(n - 3, n), dtype=float) / dt ** 3)
    blocks = [(I, w_c)] + list(zip(D, (w1, w2, w3)))
    # variables: p (n), then one slack vector per block
    sizes = [b.shape[0] for b, _ in blocks]
    nv = n + sum(sizes)
    c = np.zeros(nv)
    rows, rhs = [], []
    off = n
    for (B, w), m in zip(blocks, sizes):
        c[off:off + m] = w * dt
        S = sparse.csr_matrix((np.ones(m), (np.arange(m), off + np.arange(m))), shape=(m, nv))
        Bp = sparse.hstack([B, sparse.csr_matrix((m, nv - n))])
        tgt = x if B is I else np.zeros(m)
        rows += [Bp - S, -Bp - S]          #  B p - s <= tgt ;  -B p - s <= -tgt
        rhs += [tgt, -tgt]
        off += m
    A = sparse.vstack(rows, format="csr")
    b = np.concatenate(rhs)
    bounds = [(float(l) if np.isfinite(l) else None, float(h) if np.isfinite(h) else None)
              for l, h in zip(lo, hi)] + [(0, None)] * (nv - n)
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"L1 path LP failed: {res.message}")
    return res.x[:n]


def smooth(method, x, fps, lo=None, hi=None, **kw):
    if method == "raw":
        return x.copy()
    if method == "ema":
        return ema(x, fps, **kw)
    if method == "one_euro":
        return one_euro(x, fps, **kw)
    if method == "kalman":
        return kalman(x, fps, **kw)
    if method == "deadzone":
        return deadzone(x, fps, **kw)
    if method == "l1":
        return l1_path(x, fps, lo, hi, **kw)
    raise ValueError(method)
