"""
fan_beam_sim_gui.py — Interactive 2-D Fan-Beam CT Simulation
=============================================================
A live GUI for demonstrating fan-beam CT reconstruction algorithms.
Adjust sliders on the left panel; the reconstructed image updates in
real time on the right.

Reconstruction methods implemented:
  1. FBP via rebinning to parallel (rebin → ramp filter → back-project)
  2. Direct fan-beam FBP (geometry-weighted ramp filter → weighted BP)
  3. MLEM / Richardson-Lucy (iterative, Poisson noise model)
  4. OSEM — Ordered Subsets EM (clinical standard, fast convergence)

Requirements:  numpy, matplotlib, scipy, tkinter (standard with Python)
Run:  python fan_beam_sim_gui.py
"""

import numpy as np
import os, sys
from scipy.ndimage import zoom, map_coordinates
from scipy.interpolate import RegularGridInterpolator
import pydicom
import tkinter as tk
from tkinter import ttk
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import threading, time

# ═══════════════════════════════════════════════════════════════════════
#  PHANTOM SOURCES — Real CT + Analytical Phantoms
# ═══════════════════════════════════════════════════════════════════════

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DICOM_PATH = os.path.join(_SCRIPT_DIR, "data", "2602")


def load_chest_ct(N=128):
    """Load real patient chest CT slice and convert HU → μ (cm⁻¹).

    Returns an N×N attenuation map in cm⁻¹.
    """
    if not os.path.isfile(_DICOM_PATH):
        raise FileNotFoundError(
            f"DICOM file not found at {_DICOM_PATH}\n"
            "Place the file at ./data/2602 relative to this script."
        )
    ds = pydicom.dcmread(_DICOM_PATH)
    hu = (ds.pixel_array.astype(np.float64)
          * float(getattr(ds, 'RescaleSlope', 1))
          + float(getattr(ds, 'RescaleIntercept', 0)))
    # HU → linear attenuation: μ = (HU + 1000)/1000 × μ_water
    mu_water = 0.2   # cm⁻¹ at diagnostic energies
    mu_full = np.clip((hu + 1000.0) / 1000.0 * mu_water, 0, None)
    # Downsample to N×N
    mu = zoom(mu_full, N / mu_full.shape[0], order=1)
    return mu


def shepp_logan_phantom(N=128):
    """Generate a modified Shepp-Logan phantom (N×N) in cm⁻¹.

    Returns an attenuation map with realistic μ values.
    The Shepp-Logan phantom consists of 10 overlapping ellipses that
    approximate a cross-section of the human head.
    """
    mu_water = 0.2
    ellipses = [
        ( 0.0,    0.0,    0.69,   0.92,    0,   mu_water * 1.0),
        ( 0.0,   -0.0184, 0.6624, 0.874,   0,  -mu_water * 0.02),
        ( 0.22,   0.0,    0.11,   0.31,   -18,  -mu_water * 0.02),
        (-0.22,   0.0,    0.16,   0.41,    18,  -mu_water * 0.02),
        ( 0.0,    0.35,   0.21,   0.25,    0,   mu_water * 0.01),
        ( 0.0,    0.1,    0.046,  0.046,   0,   mu_water * 0.01),
        ( 0.0,   -0.1,    0.046,  0.046,   0,   mu_water * 0.01),
        (-0.08,  -0.605,  0.046,  0.023,   0,   mu_water * 0.01),
        ( 0.0,   -0.605,  0.023,  0.023,   0,   mu_water * 0.01),
        ( 0.06,  -0.605,  0.023,  0.046,   0,   mu_water * 0.01),
    ]

    image = np.zeros((N, N), dtype=np.float64)
    x = np.linspace(-1, 1, N)
    X, Y = np.meshgrid(x, x, indexing='ij')

    for cx, cy, a, b, angle, mu_val in ellipses:
        theta = np.deg2rad(angle)
        Xr = np.cos(theta) * (X - cx) + np.sin(theta) * (Y - cy)
        Yr = -np.sin(theta) * (X - cx) + np.cos(theta) * (Y - cy)
        mask = (Xr / a) ** 2 + (Yr / b) ** 2 <= 1.0
        image[mask] += mu_val

    return np.clip(image, 0, None)


def circle_phantom(N=128):
    """Single uniform disk — validates uniformity and ring artefacts."""
    mu_water = 0.2
    x = np.linspace(-1, 1, N)
    X, Y = np.meshgrid(x, x, indexing='ij')
    R = np.sqrt(X ** 2 + Y ** 2)
    image = np.zeros((N, N), dtype=np.float64)
    image[R <= 0.75] = mu_water
    return image


def multi_circle_phantom(N=128):
    """Several circles of known μ — validates contrast and resolution."""
    mu_water = 0.2
    x = np.linspace(-1, 1, N)
    X, Y = np.meshgrid(x, x, indexing='ij')

    image = np.zeros((N, N), dtype=np.float64)
    R = np.sqrt(X ** 2 + Y ** 2)
    image[R <= 0.85] = mu_water * 0.5

    inserts = [
        ( 0.0,   0.4,  0.12, mu_water * 2.0),   # bone-like
        ( 0.0,  -0.4,  0.12, mu_water * 1.5),   # dense tissue
        ( 0.4,   0.0,  0.12, mu_water * 1.0),   # water
        (-0.4,   0.0,  0.12, mu_water * 0.3),   # fat-like
        ( 0.0,   0.0,  0.15, mu_water * 0.8),   # soft tissue
    ]
    for cx, cy, r, mu_val in inserts:
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        image[dist <= r] = mu_val

    return image


_PHANTOM_GENERATORS = {
    "Shepp-Logan":  shepp_logan_phantom,
    "Circle":       circle_phantom,
    "Multi-Circle": multi_circle_phantom,
}


# ═══════════════════════════════════════════════════════════════════════
#  FAN-BEAM FORWARD PROJECTOR
# ═══════════════════════════════════════════════════════════════════════

def fan_beam_forward(image, n_views, n_det, D_SO, D_SD):
    """
    Fan-beam forward projection using ray-driven line integrals.

    Parameters
    ----------
    image  : (N, N) attenuation map
    n_views: number of source angles over 360°
    n_det  : number of detector bins
    D_SO   : source-to-origin distance
    D_SD   : source-to-detector distance

    Returns
    -------
    sinogram : (n_views, n_det)
    """
    N = image.shape[0]
    # pixel coords centred at origin
    pix = np.linspace(-1, 1, N)
    interp = RegularGridInterpolator((pix, pix), image,
                                     method='linear',
                                     bounds_error=False, fill_value=0.0)

    det_width = 2.5  # normalised detector half-width
    det_pos = np.linspace(-det_width, det_width, n_det)
    betas = np.linspace(0, 2 * np.pi, n_views, endpoint=False)

    sino = np.zeros((n_views, n_det), dtype=np.float64)
    n_steps = int(3 * N)

    for ib, beta in enumerate(betas):
        # source position
        sx = D_SO * np.cos(beta)
        sy = D_SO * np.sin(beta)
        # detector centre (opposite side)
        dx_c = -D_SD * np.cos(beta) + sx
        dy_c = -D_SD * np.sin(beta) + sy
        # detector tangent direction
        tx = -np.sin(beta)
        ty =  np.cos(beta)

        for id_, d in enumerate(det_pos):
            # detector pixel position
            dx = dx_c + d * tx
            dy = dy_c + d * ty
            # ray from source to detector pixel
            ts = np.linspace(0, 1, n_steps)
            rx = sx + ts * (dx - sx)
            ry = sy + ts * (dy - sy)
            pts = np.column_stack([rx, ry])
            vals = interp(pts)
            ray_len = np.sqrt((dx - sx)**2 + (dy - sy)**2)
            sino[ib, id_] = np.sum(vals) * (ray_len / n_steps)

    return sino


def fan_beam_forward_fast(image, n_views, n_det, D_SO, D_SD):
    """Vectorised fan-beam forward projector.

    Each ray is clipped to the image square [-1, 1]² and sampled only
    inside it, at half-pixel spacing (midpoint rule).  Sampling the full
    source→detector segment would waste most samples on empty space and
    leave several pixels between samples inside the object.
    """
    N = image.shape[0]
    dx_pix = 2.0 / (N - 1)                 # pixel spacing on [-1, 1]
    chord_max = 2.0 * np.sqrt(2.0)         # longest chord through the square
    n_steps = int(np.ceil(chord_max / (0.5 * dx_pix)))
    frac = ((np.arange(n_steps) + 0.5) / n_steps).reshape(-1, 1)  # midpoints

    det_width = 2.5
    det_pos = np.linspace(-det_width, det_width, n_det)
    betas = np.linspace(0, 2 * np.pi, n_views, endpoint=False)

    sino = np.zeros((n_views, n_det), dtype=np.float64)

    t_start = time.time()
    for ib, beta in enumerate(betas):
        sx = D_SO * np.cos(beta)
        sy = D_SO * np.sin(beta)
        dx_c = -D_SD * np.cos(beta) + sx
        dy_c = -D_SD * np.sin(beta) + sy
        tx = -np.sin(beta)
        ty =  np.cos(beta)

        # all detector positions at once
        dx_all = dx_c + det_pos * tx   # (n_det,)
        dy_all = dy_c + det_pos * ty
        ux = dx_all - sx               # ray direction (unnormalised), t ∈ [0, 1]
        uy = dy_all - sy
        ray_lens = np.sqrt(ux**2 + uy**2)

        # Slab intersection of each ray with the square [-1, 1]²
        ux_s = np.where(np.abs(ux) < 1e-12, 1e-12, ux)
        uy_s = np.where(np.abs(uy) < 1e-12, 1e-12, uy)
        tx1, tx2 = (-1 - sx) / ux_s, (1 - sx) / ux_s
        ty1, ty2 = (-1 - sy) / uy_s, (1 - sy) / uy_s
        t_in  = np.maximum.reduce([np.minimum(tx1, tx2), np.minimum(ty1, ty2),
                                   np.zeros(n_det)])
        t_out = np.minimum.reduce([np.maximum(tx1, tx2), np.maximum(ty1, ty2),
                                   np.ones(n_det)])
        dt = np.clip(t_out - t_in, 0, None)          # 0 for rays that miss

        # sample points: (n_steps, n_det)
        ts = t_in + frac * dt
        rx = sx + ts * ux
        ry = sy + ts * uy

        # world [-1, 1] → array index [0, N-1]; bilinear, zero outside
        ix = (rx + 1) * 0.5 * (N - 1)
        iy = (ry + 1) * 0.5 * (N - 1)
        vals = map_coordinates(image, [ix.ravel(), iy.ravel()], order=1,
                               mode='constant', cval=0.0).reshape(n_steps, n_det)

        chord = dt * ray_lens
        sino[ib, :] = np.sum(vals, axis=0) * (chord / n_steps)

        # Progress every 10 views
        if (ib + 1) % 10 == 0 or ib == n_views - 1:
            elapsed = time.time() - t_start
            print(f"  [fwd] view {ib+1}/{n_views}  ({elapsed:.1f}s)")

    return sino


# ═══════════════════════════════════════════════════════════════════════
#  RECONSTRUCTION ALGORITHMS
# ═══════════════════════════════════════════════════════════════════════

def _ramp_filter(sino, dt=1.0, window='ramp'):
    """Apply ramp (Ram-Lak) filter to each row of a sinogram.

    Parameters
    ----------
    sino : (n_views, n_det) sinogram
    dt   : detector bin spacing (in the same length units as the sinogram)
    window : 'ramp' (pure Ram-Lak) or 'hann' (ramp × Hann, reduces ringing)

    The ramp in frequency domain is |ν| where ν is in cycles per unit length.
    Since np.fft.fftfreq returns cycles per *sample*, we divide by dt to
    convert, giving |freq| / dt.
    """
    n_det = sino.shape[1]
    # zero-pad to next power of 2
    n_pad = int(2 ** np.ceil(np.log2(2 * n_det)))
    padded = np.zeros((sino.shape[0], n_pad))
    padded[:, :n_det] = sino

    # ramp in frequency domain — scale to physical units
    freqs = np.fft.fftfreq(n_pad)
    ramp = np.abs(freqs) / dt

    if window == 'hann':
        # Hann window suppresses high-freq ringing from truncation
        hann = 0.5 * (1 + np.cos(2 * np.pi * freqs))
        ramp = ramp * hann

    # filter
    filtered = np.real(np.fft.ifft(np.fft.fft(padded, axis=1) * ramp, axis=1))
    return filtered[:, :n_det]


def recon_fbp_rebin(sinogram, n_views, n_det, D_SO, D_SD, N_recon=256):
    """
    FBP via rebinning: fan-beam → parallel-beam → standard FBP.

    Step 1: Rebin fan-beam sinogram to parallel-beam sinogram
    Step 2: Apply ramp filter
    Step 3: Back-project
    """
    det_width = 2.5
    det_pos = np.linspace(-det_width, det_width, n_det)
    betas = np.linspace(0, 2 * np.pi, n_views, endpoint=False)

    # --- Step 1: Rebin fan → parallel ---
    # fan angle for each detector bin
    gamma = np.arctan2(det_pos, D_SD)
    gamma_max = np.max(np.abs(gamma))

    # parallel-beam parameters — ensure par_t covers the full fan
    n_par_det = n_det
    # Fan beam has n_views over 2π; only n_views/2 are unique over π
    n_par_views = max(n_views // 2, 10)
    s_max = D_SO * np.sin(gamma_max) * 1.05   # 5 % margin
    par_t = np.linspace(-s_max, s_max, n_par_det)
    par_theta = np.linspace(0, np.pi, n_par_views, endpoint=False)

    par_sino = np.zeros((n_par_views, n_par_det))

    for it, theta in enumerate(par_theta):
        for is_, s in enumerate(par_t):
            # corresponding fan-beam coords
            # θ = β + π/2 − γ  ⟹  β = θ + γ − π/2
            # (the π/2 offset accounts for the code's source convention:
            #  source at (D_SO·cos β, D_SO·sin β), not the textbook default)
            gamma_val = np.arcsin(np.clip(s / D_SO, -1, 1))
            beta_val = theta + gamma_val - np.pi / 2
            # wrap beta to [0, 2π)
            beta_val = beta_val % (2 * np.pi)

            # interpolate from fan sinogram
            ib_float = beta_val / (2 * np.pi) * n_views
            # map fan angle back to detector POSITION, then to index
            # (det bins are equally spaced in position, not angle)
            d_val = D_SD * np.tan(gamma_val)
            id_float = (d_val - det_pos[0]) / (det_pos[-1] - det_pos[0]) * (n_det - 1)

            ib0 = int(np.floor(ib_float)) % n_views
            ib1 = (ib0 + 1) % n_views
            id0 = int(np.clip(np.floor(id_float), 0, n_det - 2))
            id1 = id0 + 1

            wb = ib_float - np.floor(ib_float)
            wd = id_float - id0

            val = ((1 - wb) * (1 - wd) * sinogram[ib0, id0] +
                   (1 - wb) * wd * sinogram[ib0, id1] +
                   wb * (1 - wd) * sinogram[ib1, id0] +
                   wb * wd * sinogram[ib1, id1])
            par_sino[it, is_] = val

    # --- Step 2: Ramp filter (Hann-windowed to reduce rebinning ringing) ---
    dt_par = par_t[1] - par_t[0]
    filtered = _ramp_filter(par_sino, dt=dt_par, window='hann')

    # --- Step 3: Back-project ---
    recon = np.zeros((N_recon, N_recon))
    x = np.linspace(-1, 1, N_recon)
    X, Y = np.meshgrid(x, x, indexing='ij')

    for it, theta in enumerate(par_theta):
        t_vals = X * np.cos(theta) + Y * np.sin(theta)
        # interpolate filtered projection
        proj = filtered[it, :]
        indices = (t_vals - par_t[0]) / (par_t[-1] - par_t[0]) * (n_par_det - 1)
        idx0 = np.clip(np.floor(indices).astype(int), 0, n_par_det - 2)
        w = indices - idx0
        bp = (1 - w) * proj[idx0] + w * proj[np.clip(idx0 + 1, 0, n_par_det - 1)]
        recon += bp

    recon *= np.pi / n_par_views
    return np.clip(recon, 0, None)


def recon_fbp_direct(sinogram, n_views, n_det, D_SO, D_SD, N_recon=256):
    """
    Direct fan-beam FBP (no rebinning).

    Step 1: Geometry-dependent cosine weighting
    Step 2: Ramp filter
    Step 3: Distance-weighted back-projection

    This is the 2-D analogue of 3-D FDK.
    """
    det_width = 2.5
    det_pos = np.linspace(-det_width, det_width, n_det)
    betas = np.linspace(0, 2 * np.pi, n_views, endpoint=False)

    # --- Step 1: Cosine weight ---
    gamma = np.arctan2(det_pos, D_SD)
    cos_weight = np.cos(gamma)
    weighted_sino = sinogram * cos_weight[np.newaxis, :]

    # --- Step 2: Ramp filter (with correct detector spacing) ---
    dt_fan = det_pos[1] - det_pos[0]
    filtered = _ramp_filter(weighted_sino, dt=dt_fan)

    # --- Step 3: Distance-weighted back-projection ---
    recon = np.zeros((N_recon, N_recon))
    x = np.linspace(-1, 1, N_recon)
    X, Y = np.meshgrid(x, x, indexing='ij')

    for ib, beta in enumerate(betas):
        # rotate pixel coords into source frame
        Xr =  X * np.cos(beta) + Y * np.sin(beta)
        Yr = -X * np.sin(beta) + Y * np.cos(beta)

        # distance from source to pixel along central ray
        U = D_SO - Xr   # Xr = component along source direction

        # detector coordinate for each voxel (perpendicular displacement)
        det_val = D_SD * Yr / U

        # distance weight
        L2 = U ** 2

        # interpolate filtered projection
        indices = (det_val - det_pos[0]) / (det_pos[-1] - det_pos[0]) * (n_det - 1)
        idx0 = np.clip(np.floor(indices).astype(int), 0, n_det - 2)
        w = np.clip(indices - idx0, 0, 1)
        proj = filtered[ib, :]
        bp = (1 - w) * proj[idx0] + w * proj[np.clip(idx0 + 1, 0, n_det - 1)]

        recon += bp * D_SO**2 / np.clip(L2, 1e-10, None)

    # Factor: (1/2)*dbeta = (1/2)*(2π/n_views) = π/n_views
    # D_SD/D_SO corrects the Jacobian: ramp filter in flat-detector
    # coordinate a needs scaling to match fan-angle γ space.
    recon *= np.pi / n_views * (D_SD / D_SO)
    return np.clip(recon, 0, None)


def _build_voxel_projectors(n_views, n_det, D_SO, D_SD, N_recon,
                             view_indices=None):
    """Build matched voxel-driven forward/back-projector pair.

    For each view, every pixel is mapped to its detector bin coordinate
    via the fan-beam geometry.  The forward projector splatters pixel
    values to detector bins; the back-projector gathers detector values
    to pixels.  The two are exact numerical transposes of each other,
    which is required for MLEM/OSEM convergence.

    Note: the sinogram is *generated* by a ray-driven projector
    (fan_beam_forward_fast), so there is a small model mismatch.  A
    production system would use the same system matrix everywhere.
    """
    det_width = 2.5
    det_pos = np.linspace(-det_width, det_width, n_det)
    all_betas = np.linspace(0, 2 * np.pi, n_views, endpoint=False)

    if view_indices is None:
        view_indices = np.arange(n_views)
    betas = all_betas[view_indices]
    n_sub = len(view_indices)

    pix = np.linspace(-1, 1, N_recon)
    dx_pix = pix[1] - pix[0]
    d_det = det_pos[1] - det_pos[0]
    X, Y = np.meshgrid(pix, pix, indexing='ij')

    # Pixel-footprint model.  Each pixel is a box of width dx_pix; seen from
    # the source it is magnified by D_SD/U onto the detector, so it covers
    #     2·h = dx_pix · D_SD / (U · d_det)   detector bins.
    # A bin's line integral is (object area inside its ray strip) / (strip
    # width at the pixel).  The strip width there is d_det·U/D_SD, so a pixel
    # adds μ·dx_pix² / (d_det·U/D_SD) spread over its footprint, which is
    # μ·dx_pix per bin-width of overlap.  (Ray obliquity, ≤ 3 % at the fan
    # edge here, is ignored.)
    # Precompute footprint centre and half-width (in bins) for each view.
    proj_idx = np.zeros((n_sub, N_recon, N_recon))
    half_w   = np.zeros((n_sub, N_recon, N_recon))
    for i, beta in enumerate(betas):
        Xr =  X * np.cos(beta) + Y * np.sin(beta)
        Yr = -X * np.sin(beta) + Y * np.cos(beta)
        U = D_SO + Yr
        det_val = D_SD * Xr / U
        proj_idx[i] = (det_val - det_pos[0]) / d_det
        half_w[i] = 0.5 * dx_pix * D_SD / (U * d_det)

    # most bins any footprint can touch
    n_off = int(np.ceil(2 * half_w.max())) + 1

    def _footprint(i):
        """Yield (bin index, overlap in bins, valid mask) per offset for view i."""
        lo = proj_idx[i].ravel() - half_w[i].ravel()
        hi = proj_idx[i].ravel() + half_w[i].ravel()
        j_start = np.floor(lo + 0.5).astype(int)     # bin containing lo
        for m in range(n_off):
            j = j_start + m
            ov = np.minimum(hi, j + 0.5) - np.maximum(lo, j - 0.5)
            ok = (ov > 0) & (j >= 0) & (j < n_det)
            yield j, ov, ok

    def forward(image):
        """Voxel-driven forward projector (pixel footprints → detector bins)."""
        sino = np.zeros((n_sub, n_det))
        vals = image.ravel() * dx_pix
        for i in range(n_sub):
            for j, ov, ok in _footprint(i):
                sino[i] += np.bincount(j[ok], weights=(vals * ov)[ok],
                                       minlength=n_det)
        return sino

    def backproject(sino_data):
        """Matched back-projector (exact transpose of forward)."""
        result = np.zeros(N_recon * N_recon)
        for i in range(n_sub):
            proj = sino_data[i]
            for j, ov, ok in _footprint(i):
                result[ok] += proj[j[ok]] * ov[ok]
        return (result * dx_pix).reshape(N_recon, N_recon)

    return forward, backproject


def recon_mlem(sinogram, n_views, n_det, D_SO, D_SD, N_recon=256,
               n_iter=10, image_for_projector=None):
    """
    MLEM (Maximum-Likelihood Expectation-Maximisation) for transmission CT.

    Uses the Richardson-Lucy / transmission ML update:
      μ^(k+1) = μ^(k) / (A^T 1) · A^T (p / A μ^(k))

    Uses a matched voxel-driven projector / back-projector pair so that
    A^T is the exact numerical transpose of A — required for convergence.
    """
    forward, backproject = _build_voxel_projectors(
        n_views, n_det, D_SO, D_SD, N_recon)

    # Sensitivity image (A^T 1)
    ones_sino = np.ones((n_views, n_det))
    sens = backproject(ones_sino)
    sens = np.clip(sens, 1e-6, None)

    # Initial estimate
    recon = np.ones((N_recon, N_recon)) * 0.05

    # Measured sinogram (avoid zeros)
    measured = np.clip(sinogram, 1e-10, None)

    for iteration in range(n_iter):
        est_sino = forward(recon)
        est_sino = np.clip(est_sino, 1e-10, None)
        ratio = measured / est_sino
        bp_ratio = backproject(ratio)
        recon = recon / sens * bp_ratio
        recon = np.clip(recon, 0, None)

    return recon


def recon_osem(sinogram, n_views, n_det, D_SO, D_SD, N_recon=256,
               n_iter=5, n_subsets=12):
    """
    OSEM (Ordered Subsets Expectation-Maximisation) — the clinical standard.

    Identical to MLEM but processes views in subsets: each subset triggers
    an image update, so one OSEM "iteration" (all subsets) ≈ n_subsets
    MLEM iterations in convergence speed.

    Typical clinical settings: 4–20 subsets, 2–5 iterations.
    """
    # Divide views into interleaved subsets for better angular coverage
    all_views = np.arange(n_views)
    subsets = [all_views[i::n_subsets] for i in range(n_subsets)]

    # Precompute projector pairs and sensitivity images per subset
    print(f"  [OSEM] Precomputing {n_subsets} subset projectors…")
    subset_ops = []
    for s_idx, s_views in enumerate(subsets):
        fwd, bp = _build_voxel_projectors(
            n_views, n_det, D_SO, D_SD, N_recon, view_indices=s_views)
        # Subset sensitivity
        ones_sub = np.ones((len(s_views), n_det))
        sens_sub = bp(ones_sub)
        sens_sub = np.clip(sens_sub, 1e-6, None)
        subset_ops.append((s_views, fwd, bp, sens_sub))

    # Initial estimate
    recon = np.ones((N_recon, N_recon)) * 0.05

    # Measured sinogram (avoid zeros)
    measured = np.clip(sinogram, 1e-10, None)

    for iteration in range(n_iter):
        for s_idx, (s_views, fwd, bp, sens_sub) in enumerate(subset_ops):
            meas_sub = measured[s_views, :]

            est_sub = fwd(recon)
            est_sub = np.clip(est_sub, 1e-10, None)

            ratio = meas_sub / est_sub
            bp_ratio = bp(ratio)

            recon = recon / sens_sub * bp_ratio
            recon = np.clip(recon, 0, None)

        print(f"  [OSEM] iteration {iteration + 1}/{n_iter} done")

    return recon


# ═══════════════════════════════════════════════════════════════════════
#  GUI APPLICATION
# ═══════════════════════════════════════════════════════════════════════

class FanBeamSimGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("2-D Fan-Beam CT Simulation")
        self.root.configure(bg="#1e1e2e")

        # Try to maximise window
        try:
            self.root.state('zoomed')
        except:
            self.root.geometry("1400x900")

        # --- phantom cache ---
        self.phantom_size = 128  # keep small for speed
        self.phantom = None
        self.sinogram = None
        self.recon_image = None
        self.busy = False

        # --- layout: left panel (1/5) + right panel (4/5) ---
        self.left_frame = tk.Frame(root, bg="#1e1e2e", width=320)
        self.left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=0, pady=0)
        self.left_frame.pack_propagate(False)

        self.right_frame = tk.Frame(root, bg="#1e1e2e")
        self.right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # ═══ LEFT PANEL — Controls ═══
        self._build_controls()

        # Load initial phantom (after controls so var_phantom exists)
        self._load_phantom()

        # ═══ RIGHT PANEL — Figures ═══
        self._build_figures()

        # Initial run
        self.root.after(500, self.run_simulation)

    def _load_phantom(self):
        """Load the currently selected phantom."""
        choice = self.var_phantom.get() if hasattr(self, 'var_phantom') else "Real CT (Chest 2602)"
        N = self.phantom_size

        if choice == "Real CT (Chest 2602)":
            print("[DEBUG] Loading DICOM chest slice...")
            try:
                self.phantom = load_chest_ct(N)
                print(f"[DEBUG] Loaded OK — shape {self.phantom.shape}, "
                      f"range [{self.phantom.min():.4f}, {self.phantom.max():.4f}] cm⁻¹")
            except Exception as e:
                print(f"[WARNING] Could not load DICOM: {e}")
                print("[DEBUG] Falling back to Shepp-Logan phantom.")
                self.phantom = shepp_logan_phantom(N)
        else:
            gen = _PHANTOM_GENERATORS.get(choice, shepp_logan_phantom)
            print(f"[DEBUG] Generating {choice} phantom...")
            self.phantom = gen(N)
            print(f"[DEBUG] Generated — shape {self.phantom.shape}, "
                  f"range [{self.phantom.min():.4f}, {self.phantom.max():.4f}] cm⁻¹")

    def _on_phantom_change(self, event=None):
        """Called when phantom dropdown selection changes."""
        choice = self.var_phantom.get()
        if choice == "Real CT (Chest 2602)":
            self.phantom_info_label.config(text="Real CT: Chest slice 2602")
        else:
            self.phantom_info_label.config(text=f"Analytical: {choice}")
        self._load_phantom()
        self._refresh_phantom_display()
        self.run_simulation()

    def _refresh_phantom_display(self):
        """Update the ground truth display after phantom change."""
        self.ax_phantom.clear()
        self.ax_phantom.set_facecolor('#1e1e2e')
        self.ax_phantom.set_title("Ground Truth", color='#cdd6f4', fontsize=11, pad=10)
        vmax_display = max(self.phantom.max() * 0.80, 0.01)
        self.ax_phantom.imshow(self.phantom.T, cmap='gray', origin='lower',
                               extent=[-1, 1, -1, 1], vmin=0, vmax=vmax_display)
        self.ax_phantom.set_xlabel("x [cm]", color='#a6adc8', fontsize=8)
        self.ax_phantom.set_ylabel("y [cm]", color='#a6adc8', fontsize=8)
        self.ax_phantom.tick_params(colors='#a6adc8', labelsize=7)
        self.canvas.draw()

    def _build_controls(self):
        f = self.left_frame

        # Title
        tk.Label(f, text="CT Simulation", font=("Arial", 16, "bold"),
                 fg="#cdd6f4", bg="#1e1e2e").pack(pady=(15, 2))
        tk.Label(f, text="Fan-Beam Parameters", font=("Arial", 10),
                 fg="#a6adc8", bg="#1e1e2e").pack(pady=(0, 15))

        sep_color = "#45475a"

        # --- Phantom selector ---
        self._section_label("PHANTOM")

        self.var_phantom = tk.StringVar(value="Real CT (Chest 2602)")
        tk.Label(f, text="Input Image", font=("Arial", 9),
                 fg="#a6adc8", bg="#1e1e2e").pack(anchor='w', padx=20)
        phantoms = ["Real CT (Chest 2602)", "Shepp-Logan",
                    "Circle", "Multi-Circle"]
        self.phantom_combo = ttk.Combobox(f, textvariable=self.var_phantom,
                                           values=phantoms, state='readonly', width=25)
        self.phantom_combo.pack(padx=20, pady=(2, 2))
        self.phantom_combo.bind("<<ComboboxSelected>>", self._on_phantom_change)

        tk.Label(f, text="Analytical phantoms have known μ for validation",
                 font=("Arial", 7), fg="#6c7086", bg="#1e1e2e",
                 wraplength=240).pack(anchor='w', padx=25, pady=(0, 5))

        ttk.Separator(f, orient='horizontal').pack(fill=tk.X, padx=15, pady=8)

        # --- Acquisition parameters ---
        self._section_label("ACQUISITION")

        self.var_views = tk.IntVar(value=90)
        self._make_slider("Projection Views", self.var_views, 10, 720,
                          "Number of source angles around the object")

        self.var_det = tk.IntVar(value=64)
        self._make_slider("Detector Bins", self.var_det, 32, 256,
                          "Number of detector elements")

        ttk.Separator(f, orient='horizontal').pack(fill=tk.X, padx=15, pady=8)

        # --- Noise ---
        self._section_label("NOISE MODEL")

        self.var_N0 = tk.IntVar(value=10000)
        self._make_slider("Photon Count (N₀)", self.var_N0, 100, 50000,
                          "Incident photons per ray — lower = noisier")

        ttk.Separator(f, orient='horizontal').pack(fill=tk.X, padx=15, pady=8)

        # --- Reconstruction ---
        self._section_label("RECONSTRUCTION")

        self.var_method = tk.StringVar(value="Direct Fan-Beam FBP")
        tk.Label(f, text="Algorithm", font=("Arial", 9),
                 fg="#a6adc8", bg="#1e1e2e").pack(anchor='w', padx=20)
        methods = ["FBP (Rebin→Parallel)", "Direct Fan-Beam FBP",
                   "MLEM (Iterative)", "OSEM (Clinical)"]
        self.method_combo = ttk.Combobox(f, textvariable=self.var_method,
                                          values=methods, state='readonly', width=25)
        self.method_combo.pack(padx=20, pady=(2, 8))
        self.method_combo.bind("<<ComboboxSelected>>", lambda e: self.run_simulation())

        self.var_mlem_iter = tk.IntVar(value=5)
        self._make_slider("MLEM/OSEM Iterations", self.var_mlem_iter, 1, 30,
                          "More iterations = sharper but slower")

        self.var_osem_subsets = tk.IntVar(value=12)
        self._make_slider("OSEM Subsets", self.var_osem_subsets, 2, 24,
                          "Subsets per iteration (OSEM only, typical: 6–16)")

        ttk.Separator(f, orient='horizontal').pack(fill=tk.X, padx=15, pady=8)

        # --- Geometry (less commonly changed) ---
        self._section_label("GEOMETRY (fixed)")

        tk.Label(f, text="D_SO = 5.0    D_SD = 10.0", font=("Arial", 9),
                 fg="#6c7086", bg="#1e1e2e").pack(anchor='w', padx=20)
        self.phantom_info_label = tk.Label(f, text="Real CT: Chest slice 2602",
                 font=("Arial", 9), fg="#6c7086", bg="#1e1e2e")
        self.phantom_info_label.pack(anchor='w', padx=20)
        tk.Label(f, text="128×128 (downsampled)", font=("Arial", 9),
                 fg="#6c7086", bg="#1e1e2e").pack(anchor='w', padx=20, pady=(0, 10))

        # --- Run button ---
        self.btn_run = tk.Button(f, text="▶  Reconstruct", font=("Arial", 12, "bold"),
                                 fg="#1e1e2e", bg="#a6e3a1", activebackground="#94e2d5",
                                 relief='flat', padx=20, pady=8,
                                 command=self.run_simulation)
        self.btn_run.pack(pady=(10, 5), padx=20, fill=tk.X)

        self.status_label = tk.Label(f, text="Ready", font=("Arial", 9, "italic"),
                                      fg="#a6adc8", bg="#1e1e2e")
        self.status_label.pack(pady=(0, 10))

        # --- Metrics ---
        self.metrics_label = tk.Label(f, text="", font=("Arial", 9),
                                       fg="#cdd6f4", bg="#1e1e2e",
                                       justify=tk.LEFT)
        self.metrics_label.pack(anchor='w', padx=20, pady=(5, 10))

    def _section_label(self, text):
        tk.Label(self.left_frame, text=text, font=("Arial", 9, "bold"),
                 fg="#89b4fa", bg="#1e1e2e").pack(anchor='w', padx=20, pady=(5, 2))

    def _make_slider(self, label, var, lo, hi, tooltip=""):
        f = self.left_frame
        tk.Label(f, text=label, font=("Arial", 9),
                 fg="#a6adc8", bg="#1e1e2e").pack(anchor='w', padx=20)

        slider_frame = tk.Frame(f, bg="#1e1e2e")
        slider_frame.pack(fill=tk.X, padx=20)

        slider = tk.Scale(slider_frame, variable=var, from_=lo, to=hi,
                          orient=tk.HORIZONTAL, bg="#1e1e2e", fg="#cdd6f4",
                          troughcolor="#313244", highlightthickness=0,
                          sliderrelief='flat', length=200,
                          font=("Arial", 8))
        slider.pack(fill=tk.X)

        if tooltip:
            tk.Label(f, text=tooltip, font=("Arial", 7),
                     fg="#6c7086", bg="#1e1e2e", wraplength=240).pack(
                         anchor='w', padx=25, pady=(0, 5))

    def _build_figures(self):
        from matplotlib.gridspec import GridSpec
        self.fig = Figure(figsize=(12, 5), dpi=100, facecolor='#1e1e2e')

        # Wider phantom & recon, narrower sinogram (ratio 4:2:4)
        gs = GridSpec(1, 3, figure=self.fig, width_ratios=[4, 2, 4])
        self.ax_phantom = self.fig.add_subplot(gs[0, 0])
        self.ax_sino    = self.fig.add_subplot(gs[0, 1])
        self.ax_recon   = self.fig.add_subplot(gs[0, 2])

        for ax in [self.ax_phantom, self.ax_sino, self.ax_recon]:
            ax.set_facecolor('#1e1e2e')
            ax.tick_params(colors='#a6adc8', labelsize=7)
            for spine in ax.spines.values():
                spine.set_color('#45475a')

        self.ax_phantom.set_title("Ground Truth", color='#cdd6f4', fontsize=11, pad=10)
        self.ax_sino.set_title("Fan-Beam Sinogram", color='#cdd6f4', fontsize=11, pad=10)
        self.ax_recon.set_title("Reconstruction", color='#cdd6f4', fontsize=11, pad=10)

        # show phantom — brighter display (vmax at 80% of peak)
        vmax_display = max(self.phantom.max() * 0.80, 0.01)
        self.ax_phantom.imshow(self.phantom.T, cmap='gray', origin='lower',
                               extent=[-1, 1, -1, 1], vmin=0, vmax=vmax_display)
        self.ax_phantom.set_xlabel("x [cm]", color='#a6adc8', fontsize=8)
        self.ax_phantom.set_ylabel("y [cm]", color='#a6adc8', fontsize=8)

        self.fig.tight_layout(pad=2)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.right_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.draw()

    def run_simulation(self):
        if self.busy:
            return
        self.busy = True
        self.btn_run.config(state='disabled', text="⏳ Working…")
        self.status_label.config(text="Forward projecting…")
        self.root.update()

        # Run in thread to keep GUI responsive
        t = threading.Thread(target=self._do_simulation, daemon=True)
        t.start()

    def _do_simulation(self):
        try:
            n_views = self.var_views.get()
            n_det   = self.var_det.get()
            N0      = self.var_N0.get()
            method  = self.var_method.get()
            n_iter  = self.var_mlem_iter.get()
            n_subsets = self.var_osem_subsets.get()

            D_SO = 5.0
            D_SD = 10.0
            N_recon = self.phantom_size

            print(f"[DEBUG] Starting simulation: {n_views} views, {n_det} det, "
                  f"N0={N0}, method={method}")

            # --- Forward project ---
            t0 = time.time()
            sino = fan_beam_forward_fast(self.phantom, n_views, n_det, D_SO, D_SD)
            t_fwd = time.time() - t0
            print(f"[DEBUG] Forward projection done in {t_fwd:.1f}s, "
                  f"sino shape={sino.shape}, range=[{sino.min():.4f}, {sino.max():.4f}]")

            self.root.after(0, lambda: self.status_label.config(
                text=f"Forward done ({t_fwd:.1f}s). Reconstructing…"))

            # --- Add Poisson noise ---
            sino_clean = sino.copy()
            primary = N0 * np.exp(-sino)
            noisy_counts = np.random.poisson(np.clip(primary, 0.1, None))
            noisy_counts = np.clip(noisy_counts, 1, None).astype(float)
            sino_noisy = -np.log(noisy_counts / N0)
            sino_noisy = np.clip(sino_noisy, 0, None)

            self.sinogram = sino_noisy

            # --- Reconstruct ---
            t1 = time.time()
            if method == "FBP (Rebin→Parallel)":
                recon = recon_fbp_rebin(sino_noisy, n_views, n_det, D_SO, D_SD, N_recon)
            elif method == "Direct Fan-Beam FBP":
                recon = recon_fbp_direct(sino_noisy, n_views, n_det, D_SO, D_SD, N_recon)
            elif method == "MLEM (Iterative)":
                recon = recon_mlem(sino_noisy, n_views, n_det, D_SO, D_SD, N_recon, n_iter)
            elif method == "OSEM (Clinical)":
                # Cap subsets to not exceed number of views
                n_sub = min(n_subsets, n_views)
                recon = recon_osem(sino_noisy, n_views, n_det, D_SO, D_SD,
                                   N_recon, n_iter, n_sub)
            else:
                recon = recon_fbp_direct(sino_noisy, n_views, n_det, D_SO, D_SD, N_recon)

            t_recon = time.time() - t1
            self.recon_image = recon

            # --- Compute metrics ---
            # RMSE vs true phantom
            mask = self.phantom > 0.001
            if mask.any():
                rmse = np.sqrt(np.mean((recon[mask] - self.phantom[mask])**2))
            else:
                rmse = np.sqrt(np.mean((recon - self.phantom)**2))

            # Peak value
            peak = recon.max()

            metrics_text = (f"Forward:  {t_fwd:.1f} s\n"
                           f"Recon:    {t_recon:.1f} s\n"
                           f"RMSE:     {rmse:.4f} cm⁻¹\n"
                           f"Peak μ:   {peak:.4f} cm⁻¹")

            print(f"[DEBUG] Recon done in {t_recon:.1f}s — RMSE={rmse:.4f}, peak={peak:.4f}")

            # --- Update plots (must be on main thread) ---
            self.root.after(0, lambda: self._update_plots(sino_noisy, recon,
                                                           method, metrics_text))
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[ERROR] Simulation failed: {e}")
            self.root.after(0, lambda: self.status_label.config(text=f"Error: {e}"))
            self.root.after(0, lambda: self._reset_button())

    def _update_plots(self, sino, recon, method, metrics_text):
        # Sinogram
        self.ax_sino.clear()
        self.ax_sino.set_title("Fan-Beam Sinogram", color='#cdd6f4', fontsize=11, pad=10)
        self.ax_sino.imshow(sino, cmap='hot', aspect='auto', origin='lower')
        self.ax_sino.set_xlabel("Detector bin", color='#a6adc8', fontsize=8)
        self.ax_sino.set_ylabel("View angle", color='#a6adc8', fontsize=8)
        self.ax_sino.tick_params(colors='#a6adc8', labelsize=7)

        # Reconstruction — match ground truth brightness (80% of peak)
        self.ax_recon.clear()
        short_name = method.split("(")[0].strip() if "(" in method else method
        self.ax_recon.set_title(f"Recon: {short_name}", color='#cdd6f4', fontsize=11, pad=10)
        vmax = max(self.phantom.max() * 0.80, 0.01)
        self.ax_recon.imshow(recon.T, cmap='gray', origin='lower',
                             extent=[-1, 1, -1, 1], vmin=0, vmax=vmax)
        self.ax_recon.set_xlabel("x [cm]", color='#a6adc8', fontsize=8)
        self.ax_recon.set_ylabel("y [cm]", color='#a6adc8', fontsize=8)
        self.ax_recon.tick_params(colors='#a6adc8', labelsize=7)

        self.fig.tight_layout(pad=2)
        self.canvas.draw()

        self.metrics_label.config(text=metrics_text)
        self._reset_button()

    def _reset_button(self):
        self.busy = False
        self.btn_run.config(state='normal', text="▶  Reconstruct")
        self.status_label.config(text="Done ✓")


# ═══════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    root = tk.Tk()

    # Dark theme for ttk widgets
    style = ttk.Style()
    style.theme_use('clam')
    style.configure("TCombobox",
                    fieldbackground="#313244",
                    background="#313244",
                    foreground="#cdd6f4",
                    selectbackground="#45475a")
    style.configure("TSeparator", background="#45475a")

    app = FanBeamSimGUI(root)
    root.mainloop()