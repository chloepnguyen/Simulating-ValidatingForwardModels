"""
validation.py  —  Section 8.5 validation tests (all 3-D cone-beam).

Tests
-----
1. Empty volume         — projection of zeros must be zero everywhere.
2. Sphere chord length  — central-slice projection ≈ analytic 2R chord.
3. Linearity            — proj(α·μ) = α · proj(μ).
4. Beer–Lambert         — Ȳ^P = N₀ exp(−p) for monoenergetic beam.
5. Magnification        — blob projects to M × true size  (M = D_SD/D_SO).
6. Scatter properties   — scatter is non-negative, smooth, < primary.
7. Poisson statistics   — mean ≈ variance for Poisson noise.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from phantom import create_phantom, mu_at_energy, DEFAULT_ENERGIES
from forward_model import make_geometry, forward_project, ideal_counts
from physics import (scatter_estimate, total_expected_counts,
                     simulate_noisy_counts, log_projection,
                     effective_attenuation)


# ── helpers ───────────────────────────────────────────────────────────

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"

def _small_geo():
    """Small geometry for fast testing."""
    return make_geometry(D_SO=50.0, D_SD=100.0, n_angles=36,
                         det_nu=32, det_nv=32, det_pitch=0.15)

def _small_phantom(N=32):
    return create_phantom(N=N, voxel_size=0.1)


# ── 1. empty volume ──────────────────────────────────────────────────

def test_empty_volume():
    geo = _small_geo()
    vol = np.zeros((32, 32, 32))
    coords = dict(
        x=np.linspace(-1.55, 1.55, 32),
        y=np.linspace(-1.55, 1.55, 32),
        z=np.linspace(-1.55, 1.55, 32),
        voxel_size=0.1,
    )
    proj = forward_project(vol, coords, geo)
    max_err = np.max(np.abs(proj))
    ok = max_err < 1e-12
    tag = PASS if ok else FAIL
    print(f"[{tag}] 1. Empty volume:  max |p| = {max_err:.2e}")
    return ok


# ── 2. sphere chord length ──────────────────────────────────────────

def test_sphere_chord():
    """
    For a uniform sphere of radius R and μ, the projection through the
    centre should approximate 2R·μ.  We allow 15 % error (voxelisation).
    """
    N = 48
    vs = 0.08
    half = (N - 1) / 2.0 * vs
    c = np.linspace(-half, half, N)
    xx, yy, zz = np.meshgrid(c, c, c, indexing='ij')
    R = 1.0
    mu_val = 0.5
    vol = np.where(xx**2 + yy**2 + zz**2 <= R**2, mu_val, 0.0)
    coords = dict(x=c, y=c, z=c, voxel_size=vs)

    geo = make_geometry(D_SO=50.0, D_SD=100.0, n_angles=1,
                        det_nu=48, det_nv=48, det_pitch=0.08)

    proj = forward_project(vol, coords, geo)
    # central pixel of the single view
    centre_val = proj[0, 24, 24]
    expected = 2 * R * mu_val
    err = abs(centre_val - expected) / expected
    ok = err < 0.15
    tag = PASS if ok else FAIL
    print(f"[{tag}] 2. Sphere chord:  measured={centre_val:.4f}  "
          f"expected={expected:.4f}  err={err:.1%}")
    return ok


# ── 3. linearity ─────────────────────────────────────────────────────

def test_linearity():
    mu, _, _, coords = _small_phantom(32)
    geo = _small_geo()
    alpha = 2.5

    p1 = forward_project(mu, coords, geo)
    p2 = forward_project(alpha * mu, coords, geo)
    max_err = np.max(np.abs(p2 - alpha * p1))
    ok = max_err < 1e-10
    tag = PASS if ok else FAIL
    print(f"[{tag}] 3. Linearity:  max |p(αμ) − α·p(μ)| = {max_err:.2e}")
    return ok


# ── 4. Beer–Lambert ──────────────────────────────────────────────────

def test_beer_lambert():
    mu, _, _, coords = _small_phantom(32)
    geo = _small_geo()
    N0 = 1e5

    proj = forward_project(mu, coords, geo)
    counts = ideal_counts(proj, N0)
    p_back = -np.log(counts / N0)
    max_err = np.max(np.abs(p_back - proj))
    ok = max_err < 1e-8
    tag = PASS if ok else FAIL
    print(f"[{tag}] 4. Beer–Lambert:  max |−ln(Y/N₀) − p| = {max_err:.2e}")
    return ok


# ── 5. magnification ─────────────────────────────────────────────────

def test_magnification():
    """
    A small sphere at the isocentre should project to a spot whose
    half-width on the detector ≈ M × R  where M = D_SD / D_SO.
    """
    N = 48
    vs = 0.06
    half = (N - 1) / 2.0 * vs
    c = np.linspace(-half, half, N)
    xx, yy, zz = np.meshgrid(c, c, c, indexing='ij')
    R = 0.3
    vol = np.where(xx**2 + yy**2 + zz**2 <= R**2, 1.0, 0.0)
    coords = dict(x=c, y=c, z=c, voxel_size=vs)

    D_SO, D_SD = 50.0, 100.0
    M = D_SD / D_SO
    geo = make_geometry(D_SO=D_SO, D_SD=D_SD, n_angles=1,
                        det_nu=64, det_nv=64, det_pitch=0.05)
    proj = forward_project(vol, coords, geo)

    row = proj[0, 32, :]  # central row
    threshold = row.max() * 0.5
    above = np.where(row > threshold)[0]
    if len(above) == 0:
        print(f"[{FAIL}] 5. Magnification:  no signal above threshold")
        return False
    measured_width = (above[-1] - above[0]) * geo['det_pitch']
    expected_width = 2 * R * M
    err = abs(measured_width - expected_width) / expected_width
    ok = err < 0.25
    tag = PASS if ok else FAIL
    print(f"[{tag}] 5. Magnification:  measured={measured_width:.3f} cm  "
          f"expected≈{expected_width:.3f} cm  err={err:.1%}")
    return ok


# ── 6. scatter properties ────────────────────────────────────────────

def test_scatter_properties():
    mu, _, _, coords = _small_phantom(32)
    geo = _small_geo()
    N0 = 1e5

    proj = forward_project(mu, coords, geo)
    primary = ideal_counts(proj, N0)
    scat = scatter_estimate(primary, N0=N0, kappa=0.02, sigma_px=5.0)

    non_neg = np.all(scat >= 0)
    less_primary = np.all(scat < primary + 1)  # +1 for float tolerance

    # smoothness: scatter gradient magnitude should be small vs primary
    grad_scat = np.max(np.abs(np.diff(scat[0, 16, :])))
    grad_prim = np.max(np.abs(np.diff(primary[0, 16, :])))
    smooth = (grad_scat < grad_prim) if grad_prim > 0 else True

    ok = non_neg and less_primary and smooth
    tag = PASS if ok else FAIL
    print(f"[{tag}] 6. Scatter:  non-neg={non_neg}  "
          f"<primary={less_primary}  smooth={smooth}")
    return ok


# ── 7. Poisson statistics ────────────────────────────────────────────

def test_poisson_stats():
    mu, _, _, coords = _small_phantom(32)
    geo = _small_geo()
    N0 = 1e5

    proj = forward_project(mu, coords, geo)
    primary = ideal_counts(proj, N0)
    scat = scatter_estimate(primary, N0=N0)
    expected = total_expected_counts(primary, scat, dark=10.0)

    n_trials = 200
    rng = np.random.default_rng(0)
    # pick one detector pixel to test
    samples = np.array([
        simulate_noisy_counts(expected, rng)[0, 16, 16]
        for _ in range(n_trials)
    ])
    sample_mean = samples.mean()
    sample_var = samples.var()
    ratio = sample_var / sample_mean if sample_mean > 0 else 0

    ok = 0.7 < ratio < 1.3
    tag = PASS if ok else FAIL
    print(f"[{tag}] 7. Poisson stats:  mean={sample_mean:.1f}  "
          f"var={sample_var:.1f}  var/mean={ratio:.3f}")
    return ok


# ── runner ────────────────────────────────────────────────────────────

def run_all():
    results = [
        test_empty_volume(),
        test_sphere_chord(),
        test_linearity(),
        test_beer_lambert(),
        test_magnification(),
        test_scatter_properties(),
        test_poisson_stats(),
    ]
    passed = sum(results)
    total = len(results)
    print(f"\n{'='*40}")
    print(f"  {passed}/{total} tests passed")
    print(f"{'='*40}")
    return all(results)


if __name__ == "__main__":
    run_all()
