"""
physics.py  —  Non-ideal physics: scatter, noise, beam hardening.

Scatter (Eq 27):
    Ȳ^S = κ [ h_σ ∗ (N₀ − Ȳ^P) ]
    κ  = scatter-to-primary ratio
    h_σ = Gaussian blur kernel (models broad scatter spread)

Total expected counts (Eq 28):
    Ȳ = Ȳ^P + Ȳ^S + Y_dark
    Y ~ Poisson(Ȳ)

Log projection (Eq 29):
    p̂ = −log((Y + ε) / N₀)

Effective attenuation (Eq 32):
    μ_eff(d) = −(1/d) ln(Σ w_l exp(−μ_l d))
"""

import numpy as np
from scipy.ndimage import gaussian_filter


# ── scatter model ─────────────────────────────────────────────────────

def scatter_estimate(primary_counts, N0=1e5, kappa=0.02, sigma_px=5.0):
    """
    Phenomenological scatter  (Eq 27).

    Applies per 2-D projection slice (angle, v, u) independently:
      Ȳ^S = κ · GaussBlur(N₀ − Ȳ^P, σ)

    Parameters
    ----------
    primary_counts : (n_angles, nv, nu)
    N0, kappa, sigma_px : scalar parameters.

    Returns
    -------
    scatter : same shape as primary_counts.
    """
    transmitted = N0 - primary_counts
    scatter = np.zeros_like(primary_counts)
    for i in range(primary_counts.shape[0]):
        scatter[i] = kappa * gaussian_filter(transmitted[i], sigma=sigma_px)
    return np.clip(scatter, 0, None)


# ── total counts + Poisson noise ──────────────────────────────────────

def total_expected_counts(primary, scatter, dark=10.0):
    """Ȳ = Ȳ^P + Ȳ^S + Y_dark   (Eq 28)."""
    return primary + scatter + dark


def simulate_noisy_counts(expected, rng=None):
    """Y ~ Poisson(Ȳ)   (Eq 28)."""
    if rng is None:
        rng = np.random.default_rng(42)
    safe = np.clip(expected, 0, 1e9)
    return rng.poisson(safe).astype(np.float64)


# ── log projection ────────────────────────────────────────────────────

def log_projection(counts, N0=1e5, eps=1.0):
    """p̂ = −log((Y + ε) / N₀)   (Eq 29)."""
    return -np.log((counts + eps) / N0)


# ── beam-hardening analysis ──────────────────────────────────────────

def effective_attenuation(d, mu_energies, weights):
    """
    μ_eff(d) = −(1/d) ln( Σ_l w_l exp(−μ_l d) )    (Eq 32).

    Parameters
    ----------
    d           : array of path lengths [cm].
    mu_energies : (L,)  linear attenuation coefficients for each energy.
    weights     : (L,)  spectral weights.

    Returns
    -------
    mu_eff : same shape as d.
    """
    d = np.asarray(d, dtype=np.float64)
    mu_energies = np.asarray(mu_energies)
    weights = np.asarray(weights)

    # Σ w_l exp(−μ_l d)
    exponents = -mu_energies[:, None] * d[None, :]       # (L, len(d))
    total = np.sum(weights[:, None] * np.exp(exponents), axis=0)

    mu_eff = np.zeros_like(d)
    nonzero = d > 0
    mu_eff[nonzero] = -np.log(total[nonzero]) / d[nonzero]
    return mu_eff
