"""
reconstruction.py  —  FDK (Feldkamp–Davis–Kress) cone-beam reconstruction.

The FDK algorithm filters each row of the 2-D projection with a ramp
(Ram-Lak) filter, then back-projects with cone-angle cosine weighting.

Steps per view angle β:
  1.  Weight each projection pixel by  D_SO / sqrt(D_SO² + u² + v²)
  2.  Apply 1-D ramp filter along the u-direction (each row).
  3.  For every voxel x in the volume, compute its projection onto the
      detector plane and accumulate the weighted, filtered value.
"""

import numpy as np
from numpy.fft import fft, ifft, fftfreq


# ── Ram-Lak ramp filter ──────────────────────────────────────────────

def ramp_filter_1d(n):
    """Return the frequency-domain Ram-Lak filter for *n* samples."""
    freqs = fftfreq(n)
    filt = np.abs(2.0 * freqs)
    return filt


def filter_projections(proj_weighted, det_pitch):
    """
    Apply ramp filter row-by-row along the u-axis (last axis).

    Parameters
    ----------
    proj_weighted : (n_angles, nv, nu)  cosine-weighted projections.
    det_pitch     : detector pixel spacing [cm].

    Returns
    -------
    filtered : same shape, ramp-filtered along u.
    """
    nu = proj_weighted.shape[-1]
    # zero-pad to next power of 2 for FFT efficiency
    npad = int(2 ** np.ceil(np.log2(2 * nu)))
    ramp = ramp_filter_1d(npad) / det_pitch

    out = np.zeros_like(proj_weighted)
    for ia in range(proj_weighted.shape[0]):
        for iv in range(proj_weighted.shape[1]):
            row = proj_weighted[ia, iv, :]
            padded = np.zeros(npad)
            padded[:nu] = row
            filtered = np.real(ifft(fft(padded) * ramp))[:nu]
            out[ia, iv, :] = filtered
    return out


# ── FDK back-projection ──────────────────────────────────────────────

def fdk_reconstruct(projections, geo, recon_N=None, recon_voxel=None):
    """
    FDK filtered back-projection for cone-beam CT.

    Parameters
    ----------
    projections : (n_angles, nv, nu)  log-projections  p̂ = −log(Y/N₀).
    geo         : geometry dict from make_geometry().
    recon_N     : voxel count per side (default = det_nu).
    recon_voxel : voxel size [cm] (default = det_pitch).

    Returns
    -------
    volume : (recon_N, recon_N, recon_N) reconstructed μ [cm⁻¹].
    coords : dict with x, y, z arrays and voxel_size.
    """
    D_SO = geo['D_SO']
    D_SD = geo['D_SD']
    angles = geo['angles']
    u_arr = geo['u']
    v_arr = geo['v']
    det_pitch = geo['det_pitch']
    nu = geo['det_nu']
    nv = geo['det_nv']

    if recon_N is None:
        recon_N = nu
    if recon_voxel is None:
        recon_voxel = det_pitch

    # reconstruction grid centred at origin
    half = (recon_N - 1) / 2.0 * recon_voxel
    c = np.linspace(-half, half, recon_N)
    xx, yy, zz = np.meshgrid(c, c, c, indexing='ij')  # (N,N,N)
    xx_f = xx.ravel()
    yy_f = yy.ravel()
    zz_f = zz.ravel()

    # ── step 1: cosine weighting ──────────────────────────────────
    uu, vv = np.meshgrid(u_arr, v_arr, indexing='xy')   # (nv, nu)
    w_cos = D_SO / np.sqrt(D_SO**2 + uu**2 + vv**2)    # (nv, nu)

    weighted = projections * w_cos[None, :, :]           # (na, nv, nu)

    # ── step 2: ramp filter each row ──────────────────────────────
    filtered = filter_projections(weighted, det_pitch)

    # ── step 3: back-projection ───────────────────────────────────
    vol_flat = np.zeros(recon_N**3, dtype=np.float64)
    n_angles = len(angles)
    d_beta = angles[1] - angles[0] if n_angles > 1 else 2 * np.pi

    for ia, beta in enumerate(angles):
        cb, sb = np.cos(beta), np.sin(beta)

        # signed distance from source to each voxel projected onto
        # the central ray:  t = D_SO - (x cosβ + y sinβ)
        t = D_SO - (xx_f * cb + yy_f * sb)

        # projected detector coordinates
        u_proj = D_SD * (-xx_f * sb + yy_f * cb) / t
        v_proj = D_SD * zz_f / t

        # distance weighting  (D_SO / t)²
        w = (D_SO / t) ** 2

        # bilinear interpolation indices in detector
        u_idx = (u_proj - u_arr[0]) / det_pitch
        v_idx = (v_proj - v_arr[0]) / det_pitch

        iu0 = np.floor(u_idx).astype(int)
        iv0 = np.floor(v_idx).astype(int)
        du = u_idx - iu0
        dv = v_idx - iv0

        # bounds mask
        valid = ((iu0 >= 0) & (iu0 < nu - 1) &
                 (iv0 >= 0) & (iv0 < nv - 1))

        iu0c = np.clip(iu0, 0, nu - 2)
        iv0c = np.clip(iv0, 0, nv - 2)

        # bilinear lookup
        f = filtered[ia]   # (nv, nu)
        val = ((1 - dv) * ((1 - du) * f[iv0c, iu0c] +
                           du * f[iv0c, iu0c + 1]) +
               dv * ((1 - du) * f[iv0c + 1, iu0c] +
                     du * f[iv0c + 1, iu0c + 1]))

        vol_flat += np.where(valid, w * val, 0.0)

    volume = vol_flat.reshape(recon_N, recon_N, recon_N)
    volume *= d_beta / 2.0   # scale by angular increment / (2)

    coords = dict(x=c, y=c, z=c, voxel_size=recon_voxel)
    return volume, coords
