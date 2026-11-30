"""
phantom.py  —  3-D CBCT attenuation phantom with material maps.

All volumes are (Nx, Ny, Nz) arrays in units of cm⁻¹.
Coordinate system: x, y span the axial plane; z is the axial (rotation) axis.

Phantom contents (Section 4.1 / 8.1 requirements):
  • Soft-tissue ellipsoid background
  • High-contrast bone sphere
  • Low-contrast soft-tissue sphere (5 % above background)
  • Small sphere near the resolution limit (2–3 voxels)
  • Bone shell to expose beam-hardening cupping artefact

Energy-dependent μ(E) tables are provided for the polychromatic
beam-hardening model (Section 8.2).  Values are simplified from
NIST XCOM for water / cortical bone.
"""

import numpy as np

# ── energy-dependent attenuation data ──────────────────────────────────
DEFAULT_ENERGIES = np.array([30.0, 50.0, 70.0, 90.0, 110.0])   # keV
DEFAULT_WEIGHTS  = np.array([0.35, 0.30, 0.20, 0.10, 0.05])    # sum = 1

MU_SOFT = np.array([0.38, 0.23, 0.19, 0.17, 0.16])   # cm⁻¹  water-like
MU_BONE = np.array([1.80, 0.60, 0.35, 0.28, 0.24])   # cm⁻¹  cortical bone

MU_SOFT_MONO = 0.20   # effective monoenergetic  (~70 keV water)
MU_BONE_MONO = 0.40   # effective monoenergetic  (~70 keV bone)


# ── 3-D phantom builder ───────────────────────────────────────────────

def create_phantom(N=64, voxel_size=0.05):
    """
    Build a 3-D cone-beam phantom volume.

    Parameters
    ----------
    N : int            Voxels per side (isotropic).
    voxel_size : float Voxel pitch in cm.

    Returns
    -------
    mu_mono : (N,N,N) float64   Monoenergetic attenuation  [cm⁻¹].
    q_soft  : (N,N,N) float64   Soft-tissue fraction  (0 or 1).
    q_bone  : (N,N,N) float64   Bone fraction  (0 or 1).
    coords  : dict               'x','y','z' 1-D arrays [cm], 'voxel_size'.
    """
    half = N * voxel_size / 2.0
    ax = np.linspace(-half + voxel_size / 2, half - voxel_size / 2, N)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing='ij')

    mu_mono = np.zeros((N, N, N), dtype=np.float64)
    q_soft  = np.zeros_like(mu_mono)
    q_bone  = np.zeros_like(mu_mono)

    fov = half * 2  # full side length

    # 1) Background ellipsoid  (soft tissue)
    #    slightly squashed in z to look like a torso cross-section
    rx, ry, rz = 0.42 * fov, 0.38 * fov, 0.44 * fov
    ell = (X / rx)**2 + (Y / ry)**2 + (Z / rz)**2
    bg = ell <= 1.0
    mu_mono[bg] = MU_SOFT_MONO
    q_soft[bg]  = 1.0

    # 2) High-contrast bone sphere  (off-centre in x)
    r_bone = 0.12 * fov
    c_bone = np.array([0.22 * fov, 0.0, 0.0])
    d_bone = np.sqrt((X - c_bone[0])**2 + (Y - c_bone[1])**2 +
                     (Z - c_bone[2])**2)
    m_bone = d_bone <= r_bone
    mu_mono[m_bone] = MU_BONE_MONO
    q_soft[m_bone]  = 0.0
    q_bone[m_bone]  = 1.0

    # 3) Low-contrast insert  (soft tissue +5 %)
    r_low = 0.09 * fov
    c_low = np.array([-0.18 * fov, 0.14 * fov, 0.0])
    d_low = np.sqrt((X - c_low[0])**2 + (Y - c_low[1])**2 +
                    (Z - c_low[2])**2)
    m_low = d_low <= r_low
    mu_mono[m_low] = MU_SOFT_MONO * 1.05
    q_soft[m_low]  = 1.0

    # 4) Small sphere near resolution limit  (2–3 voxel diameter)
    r_sm = 1.5 * voxel_size
    c_sm = np.array([0.0, -0.22 * fov, 0.0])
    d_sm = np.sqrt((X - c_sm[0])**2 + (Y - c_sm[1])**2 +
                   (Z - c_sm[2])**2)
    m_sm = d_sm <= r_sm
    mu_mono[m_sm] = MU_BONE_MONO
    q_soft[m_sm]  = 0.0
    q_bone[m_sm]  = 1.0

    # 5) Bone shell  (annular ring inside background — cupping test)
    R_xy = np.sqrt(X**2 + Y**2)
    r_out, r_in = 0.38 * fov, 0.33 * fov
    m_ring = (R_xy >= r_in) & (R_xy <= r_out) & (np.abs(Z) < 0.3 * fov) & bg
    mu_mono[m_ring] = MU_BONE_MONO
    q_soft[m_ring]  = 0.0
    q_bone[m_ring]  = 1.0

    coords = dict(x=ax, y=ax, z=ax, voxel_size=voxel_size)
    return mu_mono, q_soft, q_bone, coords


# ── energy-dependent volume ───────────────────────────────────────────

def mu_at_energy(q_soft, q_bone, energies=None):
    """
    μ(r, E_l) = q_soft(r)·μ_soft(E_l) + q_bone(r)·μ_bone(E_l)   (Eq 26).

    Returns
    -------
    mu_E : (L, Nx, Ny, Nz) float64   [cm⁻¹]
    """
    if energies is None:
        energies = DEFAULT_ENERGIES
    L = len(energies)
    mu_E = np.zeros((L,) + q_soft.shape, dtype=np.float64)
    for l in range(L):
        mu_E[l] = q_soft * MU_SOFT[l] + q_bone * MU_BONE[l]
    return mu_E


# ── simple uniform sphere (validation) ────────────────────────────────

def uniform_sphere(N=64, voxel_size=0.05, radius=0.8, mu0=0.20):
    """Single centred sphere for analytic validation tests."""
    half = N * voxel_size / 2.0
    ax = np.linspace(-half + voxel_size / 2, half - voxel_size / 2, N)
    X, Y, Z = np.meshgrid(ax, ax, ax, indexing='ij')
    R = np.sqrt(X**2 + Y**2 + Z**2)
    vol = np.where(R <= radius, mu0, 0.0)
    coords = dict(x=ax, y=ax, z=ax, voxel_size=voxel_size)
    return vol, coords
