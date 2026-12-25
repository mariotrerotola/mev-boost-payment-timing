"""Exact median regression (same optimum as sklearn QuantileRegressor(.5, alpha=0)), with the preprocessing of Portnoy and Koenker (1997):
points far from the fit enter with a fixed sign, the linear program keeps only those near it, and the signs are checked at the end."""
import numpy as np
from scipy.optimize import linprog
import scipy.sparse as sp


def lad(X, y, band=1500):
    A = np.column_stack([np.ones(len(y)), np.asarray(X, float)]); y = np.asarray(y, float); b = np.linalg.lstsq(A, y, rcond=None)[0]
    for _ in range(25):                                      # reweighted least squares: starting point only
        w = 1 / np.maximum(np.abs(y - A @ b), 1e-3); b = np.linalg.solve((A * w[:, None]).T @ A, (A * w[:, None]).T @ y)
    keep = np.zeros(len(y), bool); keep[np.argsort(np.abs(y - A @ b))[:band]] = True; sg = np.sign(y - A @ b)
    for _ in range(50):
        m, p = keep.sum(), A.shape[1]; c = np.r_[-(A[~keep] * sg[~keep, None]).sum(0), np.ones(2 * m)]
        r = linprog(c, A_eq=sp.hstack([sp.csr_matrix(A[keep]), sp.identity(m), -sp.identity(m)], format="csr"), b_eq=y[keep], bounds=[(None, None)] * p + [(0, None)] * (2 * m), method="highs")
        if r.status != 0: keep[np.argsort(np.abs(y - A @ b))[:min(4 * m, len(y))]] = True; continue
        b = r.x[:p]; e = y - A @ b; bad = ~keep & (e * sg < 0)
        if not bad.any(): return b
        keep |= bad
    raise RuntimeError("no convergence")
