"""
forward_model.py  —  3-D cone-beam forward projector.

Geometry (Section 8.1, Eqs 18–24):
    Source:       s_β  = D_SO (cos β, sin β, 0)
    Unit normal:  n̂_β  = (−cos β, −sin β, 0)
    Detector u:   û_β  = (−sin β,  cos β, 0)
    Detector v:   v̂    = (0, 0, 1)
    Det centre:   c_β  = s_β + D_SD · n̂_β
    Det pixel:    d_βuv = c_β + u·û_β + v·v̂

Line integral:    p_βuv = ∫_{ℓ} μ(r) dl            (Eq 23)
Mono counts:      Ȳ^P   = N₀ exp(−p)               (Eq 24)
Poly counts:      Ȳ^P   = N₀ Σ_l w_l exp(−p_l)     (Eq 25)

The projector is vectorised over detector pixels for each view angle,
using uniform ray-marching with nearest-neighbour voxel lookup.
"""

import numpy as np


# ── geometry ──────────────────────────────────────────────────────────

def make_geometry(D_SO=50.0, D_SD=100.0, n_angles=180,
                  det_nu=64, det_nv=64, det_pitch=0.1):
    """
    Build a geometry dictionary for a circular cone-beam scan.

    Returns dict with all geometric parameters.
    """
    angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False)
    u = (np.arange(det_nu) - (det_nu - 1) / 2.0) * det_pitch
    v = (np.arange(det_nv) - (det_nv - 1) / 2.0) * det_pitch
    return dict(D_SO=D_SO, D_SD=D_SD, angles=angles,
                u=u, v=v, det_pitch=det_pitch,
                det_nu=det_nu, det_nv=det_nv, n_angles=n_angles)


# ── vectorised ray-marching projector ─────────────────────────────────

def _project_one_view(volume, coords, src, u_hat, v_hat, c_det,
                      u_arr, v_arr, step=None):
    """
    Compute line integrals for every (u, v) detector pixel of one view.

    Vectorised over all pixels: rays are marched simultaneously.
    """
    vs = coords['voxel_size']
    if step is None:
        step = vs / 2.0

    nv, nu = len(v_arr), len(u_arr)

    # detector pixel positions  (nu*nv, 3)
    uu, vv = np.meshgrid(u_arr, v_arr, indexing='xy')   # (nv, nu)
    uu_f = uu.ravel()
    vv_f = vv.ravel()
    n_rays = len(uu_f)

    det_pts = (c_det[None, :]
               + uu_f[:, None] * u_hat[None, :]
               + vv_f[:, None] * v_hat[None, :])        # (n_rays, 3)

    dirs = det_pts - src[None, :]                        # (n_rays, 3)
    lengths = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs /= lengths                                      # unit direction

    max_len = float(lengths.max())
    n_steps = int(np.ceil(max_len / step))
    dt = max_len / n_steps

    # voxel grid origin
    x0 = coords['x'][0]
    y0 = coords['y'][0]
    z0 = coords['z'][0]
    Nx, Ny, Nz = volume.shape

    accum = np.zeros(n_rays, dtype=np.float64)

    for k in range(n_steps):
        t = (k + 0.5) * dt
        pts = src[None, :] + t * dirs                    # (n_rays, 3)

        ix = np.clip(np.round((pts[:, 0] - x0) / vs).astype(int), 0, Nx - 1)
        iy = np.clip(np.round((pts[:, 1] - y0) / vs).astype(int), 0, Ny - 1)
        iz = np.clip(np.round((pts[:, 2] - z0) / vs).astype(int), 0, Nz - 1)

        accum += volume[ix, iy, iz]

    result = accum * dt
    return result.reshape(nv, nu)


def forward_project(volume, coords, geo, step=None):
    """
    Full 3-D cone-beam forward projection.

    Returns
    -------
    projections : (n_angles, det_nv, det_nu) float64   line integrals [cm].
    """
    angles = geo['angles']
    u_arr, v_arr = geo['u'], geo['v']
    D_SO, D_SD = geo['D_SO'], geo['D_SD']
    v_hat = np.array([0.0, 0.0, 1.0])

    proj = np.zeros((len(angles), len(v_arr), len(u_arr)), dtype=np.float64)

    for ia, beta in enumerate(angles):
        cb, sb = np.cos(beta), np.sin(beta)
        src   = D_SO * np.array([cb, sb, 0.0])
        n_hat = np.array([-cb, -sb, 0.0])
        u_hat = np.array([-sb,  cb, 0.0])
        c_det = src + D_SD * n_hat

        proj[ia] = _project_one_view(volume, coords, src, u_hat, v_hat,
                                      c_det, u_arr, v_arr, step)
    return proj


# ── ideal monoenergetic counts ────────────────────────────────────────

def ideal_counts(projections, N0=1e5):
    """Ȳ^P = N₀ exp(−p)   (Eq 24)."""
    return N0 * np.exp(-projections)


# ── polychromatic projector (beam hardening) ──────────────────────────

def forward_project_poly(mu_E, coords, geo, weights, N0=1e5, step=None):
    """
    Polychromatic primary counts  (Eq 25).

    Ȳ^P = N₀ Σ_l w_l exp(−∫ μ(r, E_l) dl)

    Parameters
    ----------
    mu_E    : (L, Nx, Ny, Nz)  energy-dependent volumes.
    weights : (L,)              spectral weights, Σ w_l = 1.

    Returns
    -------
    counts  : (n_angles, nv, nu)   expected primary photon counts.
    proj_E  : (L, n_angles, nv, nu) per-energy line integrals.
    """
    L = mu_E.shape[0]
    proj_E = np.stack([forward_project(mu_E[l], coords, geo, step)
                       for l in range(L)], axis=0)

    counts = N0 * np.sum(weights[:, None, None, None] *
                         np.exp(-proj_E), axis=0)
    return counts, proj_E
