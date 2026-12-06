# -*- coding: utf-8 -*-
"""
Created on Sun Nov 23 14:31:25 2025

@author: Alexey Silakov
"""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import minimize
from scipy.special import i0e, i1e

def RotMatrix(angles):
    ###  perform no checks for speed
    # Euler transformation matrix
    # Precalculate trigonometric functions of angles
    sa = np.sin(angles[0]);
    ca = np.cos(angles[0]);
    sb = np.sin(angles[1]);
    cb = np.cos(angles[1]);
    sg = np.sin(angles[2]);
    cg = np.cos(angles[2]);

   # Compute passive rotation matrix
    R = np.array([[cg*cb*ca-sg*sa,   cg*cb*sa+sg*ca,  -cg*sb],
                  [-sg*cb*ca-cg*sa,  -sg*cb*sa+cg*ca,   sg*sb],
                  [sb*ca,            sb*sa,            cb]])
    return R
def RotTransDiag(A, angles):
    ###  perform no checks for speed
    R=RotMatrix(angles)
    AA = np.diag(A)
    return R@AA@R.transpose()

def RotTrans3x3(A, angles):
    ###  perform no checks for speed
    R=RotMatrix(angles)
    return R@A@R.transpose()

def SpinOp(spins, corrs):
    """
    Build the tensor‑product operator

        totalout = kron( S( s1 , corr1 ), S( s2 , corr2 ), … )

    Parameters
    ----------
    spins : sequence of floats or ints
        The total spin of each subsystem, e.g. [1/2, 1, 3/2, ...].
    corrs : sequence of str or a single str
        For each spin one of the characters 'x', 'y', 'z' or 'e'.
        'e' denotes the identity operator.

    Returns
    -------
    totalout : ndarray, shape (∏(2*s_i+1), ∏(2*s_i+1))
        The Kronecker product of all local operators.
    """
    # ------------------------------------------------------------------
    # Start with the 1×1 identity – this is the neutral element for
    # Kronecker products.
    totalout = np.array([[1.0]], dtype=complex)

    # ------------------------------------------------------------------
    # Iterate over all subsystems
    for s, corr in zip(spins, corrs):
        # dimension of the local Hilbert space
        dim = int(2 * s + 1)

        if corr == 'x':
            # ----- Sx -------------------------------------------------
            sp = np.zeros((dim, dim), dtype=complex)
            sm = np.zeros((dim, dim), dtype=complex)

            for ii in range(dim - 1):
                jj = ii + 1
                ms = -s + ii
                val = np.sqrt(s * (s + 1) - ms * (ms + 1))
                sp[ii, jj] = val

            for ii in range(1, dim):
                jj = ii - 1
                ms = -s + ii
                val = np.sqrt(s * (s + 1) - ms * (ms - 1))
                sm[ii, jj] = val

            S_s = (sp + sm) / 2.0

        elif corr == 'y':
            # ----- Sy -------------------------------------------------
            sp = np.zeros((dim, dim), dtype=complex)
            sm = np.zeros((dim, dim), dtype=complex)

            for ii in range(dim - 1):
                jj = ii + 1
                ms = -s + ii
                val = np.sqrt(s * (s + 1) - ms * (ms + 1))
                sp[ii, jj] = val

            for ii in range(1, dim):
                jj = ii - 1
                ms = -s + ii
                val = np.sqrt(s * (s + 1) - ms * (ms - 1))
                sm[ii, jj] = val

            S_s = (sp - sm) / (2j)

        elif corr == 'z':
            # ----- Sz -------------------------------------------------
            # diagonal entries are m = -s, -s+1, … , +s
            ms_vals = np.arange(-s, s + 1)
            S_s = np.diag(ms_vals)

        elif corr == 'e':
            # ----- Identity --------------------------------------------
            S_s = np.eye(dim, dtype=complex)

        else:
            raise ValueError(f"Unknown correlation type '{corr}'. "
                             "Must be one of 'x', 'y', 'z', or 'e'.")

        # Kronecker product with the current operator
        totalout = np.kron(totalout, S_s)

    return totalout


def adaptSim(Data_x, Data_y, Sim, SimX, SimY):
    """Resample a simulated spectrum onto an experimental region's axes."""
    if Sim is None:
        return None
    interp = RegularGridInterpolator((SimX, SimY), Sim,
                                      bounds_error=False, fill_value=0.0)
    gx, gy = np.meshgrid(Data_x, Data_y, indexing='ij')
    return interp(np.stack([gx.ravel(), gy.ravel()], axis=-1)).reshape(gx.shape)

# Fit criteria: menu label, whether the measured bed is used, and how the pooled own score is shown; only calcFit scores by them
FIT_CRITERIA = {
    'magnitude':        {'label': "Magnitude, no correction", 'needs_noise': False,
                         'score_label': "RMSD", 'score_root': True},
    'constant bed':     {'label': "Magnitude, measured bed subtracted", 'needs_noise': True,
                         'score_label': "RMSD", 'score_root': True},
    'squared fitted':   {'label': "Squared magnitude, fitted bed", 'needs_noise': False,
                         'score_label': "RMSD of squares", 'score_root': True},
    'squared measured': {'label': "Squared magnitude, measured bed", 'needs_noise': True,
                         'score_label': "RMSD of squares", 'score_root': True},
    'rician measured':  {'label': "Rician likelihood, measured noise", 'needs_noise': True,
                         'score_label': "-2 lnL per point", 'score_root': False},
    'rician fitted':    {'label': "Rician likelihood, fitted noise", 'needs_noise': False,
                         'score_label': "-2 lnL per point", 'score_root': False},
}

FIT_DEFAULT = 'squared fitted'

def calcFit(Exp, Sim, Mask, criterion, bed=None):
    """Score a simulation against a magnitude spectrum by one of FIT_CRITERIA.
    Exp and Sim share the same XY; bed is the measured bed height (mean
    magnitude of empty spectrum, sigma*sqrt(pi/2)), needed where the criterion
    says so. The simulation's amplitude (and, where fitted, the bed or sigma)
    is fitted here.

    Returns (deviance, null_deviance, score, N, model):
      deviance       -2 ln L up to a constant shared by every simulation; for the
                     sums of squares the profile likelihood with sigma unknown, N ln SSR
      null_deviance  the same with the simulation switched off
      score          the criterion's own sum: SSR, or -2 ln L for Rician
      N              points scored
      model          what the fit predicts for the measured magnitude, region shape
    """
    E = Exp[Mask]
    N = int(E.size)
    if FIT_CRITERIA[criterion]['needs_noise'] and not bed:
        raise ValueError(f"fit criterion '{criterion}' needs a measured noise level")
    s2_bed = 2.0 * float(bed) ** 2 / np.pi if bed else None       # sigma^2 from the bed height
    # simulation scaled to a maximum of 1, so its units cannot look like "no simulation"
    smax = float(np.max(np.abs(Sim[Mask]))) if N else 0.0
    Sim = Sim / smax if smax > 0.0 else np.zeros_like(Sim, dtype=float)
    S = Sim[Mask]

    if criterion in ('magnitude', 'constant bed'):
        # least squares on the magnitude, E ~ c S + o
        o = float(bed) if criterion == 'constant bed' else 0.0
        denom = np.sum(S ** 2)
        c = max(np.sum((E - o) * S) / denom, 0.0) if denom > 0.0 else 0.0
        score = float(np.sum((E - c * S - o) ** 2))
        null = float(np.sum((E - o) ** 2))
        return N * np.log(score), N * np.log(null), score, N, c * Sim + o

    if criterion in ('squared fitted', 'squared measured'):
        # least squares on the squared magnitude, E^2 ~ a S^2 + b, a = c^2 >= 0, b = 2 sigma^2 >= 0
        E2, S2 = E ** 2, S ** 2
        denom = np.sum(S2 ** 2)
        if criterion == 'squared fitted':
            # constrained optimum is the unconstrained one if feasible, else on an edge
            S2m, E2m = S2.mean(), E2.mean()
            null = float(np.sum((E2 - E2m) ** 2))
            candidates = [(0.0, E2m)]
            if denom > 0.0:
                candidates.append((max(np.sum(E2 * S2) / denom, 0.0), 0.0))
            var = np.sum((S2 - S2m) ** 2)
            if var > 1e-12 * N:
                a = np.sum((S2 - S2m) * (E2 - E2m)) / var
                if a >= 0.0 and E2m - a * S2m >= 0.0:
                    candidates.append((a, E2m - a * S2m))
            a, b = min(candidates, key=lambda ab: np.sum((E2 - ab[0] * S2 - ab[1]) ** 2))
        else:
            b = 2.0 * s2_bed
            null = float(np.sum((E2 - b) ** 2))
            a = max(np.sum((E2 - b) * S2) / denom, 0.0) if denom > 0.0 else 0.0
        score = float(np.sum((E2 - a * S2 - b) ** 2))
        return N * np.log(score), N * np.log(null), score, N, np.sqrt(a * Sim ** 2 + b)

    # Rician likelihood, signal c S, noise sigma per real/imaginary part; the data-only
    # term -2 sum ln E is left out, so the deviance has no absolute zero
    fit_sigma = criterion == 'rician fitted'
    if fit_sigma:
        s2_null = max(np.sum(E ** 2) / (2 * N), 1e-300)
        null = float(2 * N * np.log(s2_null) + 2 * N)
    else:
        s2_null = s2_bed
        null = float(np.sum(2 * np.log(s2_null) + E ** 2 / s2_null))
    flat = np.full_like(Sim, np.sqrt(2 * s2_null), dtype=float)
    # starting amplitude from the squared magnitude, E^2 ~ c^2 S^2 + 2 sigma^2; also the scale of c
    denom = np.sum(S ** 4)
    c0 = np.sqrt(max(np.sum((E ** 2 - 2 * s2_null) * S ** 2) / denom, 0.0)) if denom > 0.0 else 0.0
    if c0 <= 0.0 and denom > 0.0:
        c0 = np.sqrt(np.sum(E ** 2 * S ** 2) / denom)
    if c0 <= 0.0:
        return null, null, null, N, flat
    u0 = 0.5 * np.log(s2_null)

    def dev(q):
        c = q[0] * c0
        u = q[1] if fit_sigma else u0
        s2 = np.exp(2 * u)
        A = c * S
        x = E * A / s2
        i0 = i0e(x)
        R = i1e(x) / i0
        f = np.sum(2 * np.log(s2) + (E - A) ** 2 / s2 - 2 * np.log(i0))
        g_c = np.sum(2 * (c * S ** 2 - R * E * S) / s2) * c0
        g_u = np.sum(4 - 2 * (E - A) ** 2 / s2 + 4 * x * (R - 1)) if fit_sigma else 0.0
        return f, np.array([g_c, g_u])
    r = minimize(dev, [1.0, u0], jac=True, method='L-BFGS-B',
                 bounds=[(0.0, None), (u0 - 5.0, u0 + 5.0) if fit_sigma else (u0, u0)])
    if not r.fun < null:
        return null, null, null, N, flat
    c = r.x[0] * c0
    s2 = np.exp(2 * (r.x[1] if fit_sigma else u0))
    return float(r.fun), null, float(r.fun), N, np.sqrt((c * Sim) ** 2 + 2 * s2)

if __name__ == "__main__":
    RR=RotMatrix(np.array([np.pi/3, np.pi/2, np.pi]))
    print(RR)
    
    AA=RotTransDiag(np.array([1., 2., 3.]), np.array([np.pi/3, np.pi/2, np.pi]))
    print(AA)
    
    BB=RotTrans3x3(AA, np.array([-np.pi/3, -np.pi/2, -np.pi]))
    print(BB)
    print(RR.transpose()@AA@RR)
    
    SX1 = SpinOp([1/2, 1/2], ['x','e'])
    print(SX1)
    
    SZ2 = SpinOp([1/2, 1/2], ['e','z'])
    print(SZ2)