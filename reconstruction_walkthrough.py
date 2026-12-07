"""
reconstruction_walkthrough.py  —  how the image is actually reconstructed.

This is a teaching / demonstration script.  It opens up the reconstruction
algorithm so you can see every stage of the inverse problem and watch the
data turn into an actual 3-D image of the phantom — not just "what the
detector sees".

The inverse problem
-------------------
Forward model (what we simulate):     p = A mu            (line integrals)
                                       Y = N0 exp(-p)      (photon counts)
We measure Y, form log projections    p_hat = -log(Y/N0),
and must RECOVER the volume mu from p_hat.  That recovery is the inverse
problem.

Three ideas, demonstrated with figures:
  1. Naive (unfiltered) backprojection  mu ~ A^T p  blurs the image, because
     A^T A behaves like a 1/|omega| low-pass smear.
  2. Filtered backprojection (FBP) fixes this by applying a ramp filter
     |omega| to each projection before backprojecting.
  3. Feldkamp–Davis–Kress (FDK) is FBP generalised to a cone beam: it adds a
     cosine cone-angle weight and a 1/distance^2 backprojection weight.

We also verify the MATHEMATICS of the projector/backprojector pair with the
adjointness (inner-product) test  <A x, y> = <x, A^T y>, which the
assignment calls the most direct way to catch a projector–backprojector
mismatch.

Outputs
-------
  recon_stage_filter.png     ramp filter + a projection before/after filtering
  recon_unfiltered_vs_fdk.png true phantom vs unfiltered BP vs FDK vs error
  recon_view_buildup.png     the image forming as 1,3,6,12,24,all views add
  recon_phantom_3slices.png  final FDK volume, three orthogonal slices
  recon_fdk_vs_mlem.png      FDK vs MLEM/Richardson–Lucy on noisy data
                             (optional iterative-reconstruction extension)

All figures are written into the recon_results/ folder.

Reconstructors implemented here:
  recon_unfiltered()  naive backprojection A^T p        (blurry baseline)
  recon_fdk()         Feldkamp filtered backprojection  (required for CBCT)
  mlem_reconstruct()  MLEM / Richardson–Lucy, iterative  (optional extension)

Run:  python3 reconstruction_walkthrough.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from numpy.fft import fft, ifft, fftfreq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from phantom import create_phantom
from forward_model import make_geometry, forward_project
from reconstruction import ramp_filter_1d, filter_projections
from visualizations import make_orthoslice_gif


# ═══════════════════════════════════════════════════════════════════════
#  PART A — the projector A and its exact adjoint A^T  (the mathematics)
# ═══════════════════════════════════════════════════════════════════════
#
#  The ray-marching forward projector computes, for each detector ray r,
#        (A mu)_r = dt * sum_k  mu[voxel_k(r)]
#  i.e. a weighted sum of the voxels the ray passes through.  Its exact
#  transpose A^T deposits each ray value back into those same voxels:
#        (A^T g)[voxel] = dt * sum_{(r,k): voxel_k=voxel} g_r .
#  If A and A^T are an exact pair, <A x, y> = <x, A^T y> to machine
#  precision.  We implement both below with identical ray stepping.

def _view_rays(beta, geo, coords, n_samp=None):
    """
    Build the ray geometry for one view; shared by A and A^T.

    Each ray is marched only through the volume's bounding box (via a
    ray–box intersection), using n_samp evenly spaced samples.  dt is a
    per-ray constant, so A and A^T remain an exact transpose pair.
    """
    D_SO, D_SD = geo['D_SO'], geo['D_SD']
    u_arr, v_arr = geo['u'], geo['v']
    vs = coords['voxel_size']
    Nx = len(coords['x'])
    if n_samp is None:
        n_samp = 2 * Nx     # ~half-voxel sampling across the object

    cb, sb = np.cos(beta), np.sin(beta)
    src = D_SO * np.array([cb, sb, 0.0])
    n_hat = np.array([-cb, -sb, 0.0])
    u_hat = np.array([-sb, cb, 0.0])
    v_hat = np.array([0.0, 0.0, 1.0])
    c_det = src + D_SD * n_hat

    uu, vv = np.meshgrid(u_arr, v_arr, indexing='xy')     # (nv, nu)
    det_pts = (c_det[None, :]
               + uu.ravel()[:, None] * u_hat[None, :]
               + vv.ravel()[:, None] * v_hat[None, :])
    dirs = det_pts - src[None, :]
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    # volume axis-aligned bounding box (include boundary half-voxel)
    lo = np.array([coords['x'][0], coords['y'][0], coords['z'][0]]) - vs / 2
    hi = np.array([coords['x'][-1], coords['y'][-1], coords['z'][-1]]) + vs / 2

    d = np.where(np.abs(dirs) < 1e-12, 1e-12, dirs)
    t1 = (lo[None, :] - src[None, :]) / d
    t2 = (hi[None, :] - src[None, :]) / d
    t_near = np.max(np.minimum(t1, t2), axis=1)
    t_far = np.min(np.maximum(t1, t2), axis=1)
    t_near = np.clip(t_near, 0.0, None)
    miss = t_far <= t_near
    t_far = np.where(miss, t_near, t_far)                 # dt=0 for misses

    dt_ray = (t_far - t_near) / n_samp                    # per-ray dt
    return (src, dirs, t_near, dt_ray, n_samp,
            (len(v_arr), len(u_arr)))


def project(volume, coords, geo, n_samp=None):
    """A : attenuation volume -> line-integral projections."""
    vs = coords['voxel_size']
    x0, y0, z0 = coords['x'][0], coords['y'][0], coords['z'][0]
    Nx, Ny, Nz = volume.shape
    out = np.zeros((geo['n_angles'], geo['det_nv'], geo['det_nu']))

    for ia, beta in enumerate(geo['angles']):
        src, dirs, t_near, dt_ray, n_samp_v, shp = _view_rays(
            beta, geo, coords, n_samp)
        accum = np.zeros(dirs.shape[0])
        for k in range(n_samp_v):
            t = t_near + (k + 0.5) * dt_ray               # per-ray t
            pts = src[None, :] + t[:, None] * dirs
            ix = np.clip(np.round((pts[:, 0] - x0) / vs).astype(int), 0, Nx - 1)
            iy = np.clip(np.round((pts[:, 1] - y0) / vs).astype(int), 0, Ny - 1)
            iz = np.clip(np.round((pts[:, 2] - z0) / vs).astype(int), 0, Nz - 1)
            accum += volume[ix, iy, iz]
        out[ia] = (accum * dt_ray).reshape(shp)
    return out


def adjoint(projections, coords, geo, n_samp=None):
    """A^T : projections -> volume (exact transpose of `project`)."""
    vs = coords['voxel_size']
    x0, y0, z0 = coords['x'][0], coords['y'][0], coords['z'][0]
    Nx, Ny, Nz = len(coords['x']), len(coords['y']), len(coords['z'])
    vol_flat = np.zeros(Nx * Ny * Nz)

    for ia, beta in enumerate(geo['angles']):
        src, dirs, t_near, dt_ray, n_samp_v, shp = _view_rays(
            beta, geo, coords, n_samp)
        g = projections[ia].ravel() * dt_ray              # per-ray weight
        for k in range(n_samp_v):
            t = t_near + (k + 0.5) * dt_ray
            pts = src[None, :] + t[:, None] * dirs
            ix = np.clip(np.round((pts[:, 0] - x0) / vs).astype(int), 0, Nx - 1)
            iy = np.clip(np.round((pts[:, 1] - y0) / vs).astype(int), 0, Ny - 1)
            iz = np.clip(np.round((pts[:, 2] - z0) / vs).astype(int), 0, Nz - 1)
            flat = (ix * Ny + iy) * Nz + iz
            vol_flat += np.bincount(flat, weights=g, minlength=vol_flat.size)
    return vol_flat.reshape(Nx, Ny, Nz)


def adjoint_test():
    """Verify <A x, y> = <x, A^T y> for random x, y."""
    N = 16
    coords = dict(x=np.linspace(-0.4, 0.4, N),
                  y=np.linspace(-0.4, 0.4, N),
                  z=np.linspace(-0.4, 0.4, N), voxel_size=0.8 / (N - 1))
    geo = make_geometry(50.0, 100.0, n_angles=12,
                        det_nu=16, det_nv=16, det_pitch=0.12)
    rng = np.random.default_rng(0)
    x = rng.random((N, N, N))
    y = rng.random((geo['n_angles'], geo['det_nv'], geo['det_nu']))

    Ax = project(x, coords, geo)
    Aty = adjoint(y, coords, geo)
    lhs = np.sum(Ax * y)          # <A x, y>
    rhs = np.sum(x * Aty)         # <x, A^T y>
    rel = abs(lhs - rhs) / abs(lhs)
    print("  Adjointness test  <Ax,y> = <x,A^T y>:")
    print(f"     <Ax, y>   = {lhs:.6e}")
    print(f"     <x, A^T y>= {rhs:.6e}")
    print(f"     rel. error= {rel:.2e}  -> "
          f"{'PASS' if rel < 1e-10 else 'CHECK'}")
    return rel


# ═══════════════════════════════════════════════════════════════════════
#  PART B — image-forming backprojector (cone-beam, distance weighted)
# ═══════════════════════════════════════════════════════════════════════
#
#  For IMAGING we backproject with the FDK distance weight (D_SO/t)^2 so the
#  reconstruction has the right amplitude.  Feeding it RAW projections gives
#  unfiltered backprojection (blurry); feeding it RAMP-FILTERED, cosine-
#  weighted projections gives the FDK reconstruction (sharp).

def image_backproject(proj_stack, geo, recon_N, recon_voxel):
    """Cone-beam backprojection of a projection stack into a volume."""
    D_SO, D_SD = geo['D_SO'], geo['D_SD']
    angles, u_arr, v_arr = geo['angles'], geo['u'], geo['v']
    det_pitch, nu, nv = geo['det_pitch'], geo['det_nu'], geo['det_nv']

    half = (recon_N - 1) / 2.0 * recon_voxel
    c = np.linspace(-half, half, recon_N)
    xx, yy, zz = np.meshgrid(c, c, c, indexing='ij')
    xf, yf, zf = xx.ravel(), yy.ravel(), zz.ravel()
    vol = np.zeros(recon_N ** 3)

    d_beta = angles[1] - angles[0] if len(angles) > 1 else 2 * np.pi
    for ia, beta in enumerate(angles):
        cb, sb = np.cos(beta), np.sin(beta)
        t = D_SO - (xf * cb + yf * sb)
        u_proj = D_SD * (-xf * sb + yf * cb) / t
        v_proj = D_SD * zf / t
        w = (D_SO / t) ** 2

        u_idx = (u_proj - u_arr[0]) / det_pitch
        v_idx = (v_proj - v_arr[0]) / det_pitch
        iu0 = np.floor(u_idx).astype(int)
        iv0 = np.floor(v_idx).astype(int)
        du, dv = u_idx - iu0, v_idx - iv0
        valid = (iu0 >= 0) & (iu0 < nu - 1) & (iv0 >= 0) & (iv0 < nv - 1)
        iu0c, iv0c = np.clip(iu0, 0, nu - 2), np.clip(iv0, 0, nv - 2)

        f = proj_stack[ia]
        val = ((1 - dv) * ((1 - du) * f[iv0c, iu0c] + du * f[iv0c, iu0c + 1]) +
               dv * ((1 - du) * f[iv0c + 1, iu0c] + du * f[iv0c + 1, iu0c + 1]))
        vol += np.where(valid, w * val, 0.0)

    return (vol * d_beta / 2.0).reshape(recon_N, recon_N, recon_N)


def cosine_weight(projections, geo):
    """Multiply each pixel by D_SO / sqrt(D_SO^2 + u^2 + v^2)  (FDK)."""
    uu, vv = np.meshgrid(geo['u'], geo['v'], indexing='xy')
    w = geo['D_SO'] / np.sqrt(geo['D_SO'] ** 2 + uu ** 2 + vv ** 2)
    return projections * w[None, :, :]


def recon_unfiltered(logp, geo, N, vox):
    """Naive backprojection A^T p — demonstrates blur."""
    return image_backproject(logp, geo, N, vox)


def recon_fdk(logp, geo, N, vox, return_stages=False):
    """Full FDK: cosine weight -> ramp filter -> backproject."""
    weighted = cosine_weight(logp, geo)
    filtered = filter_projections(weighted, geo['det_pitch'])
    recon = image_backproject(filtered, geo, N, vox)
    if return_stages:
        return recon, weighted, filtered
    return recon


# ═══════════════════════════════════════════════════════════════════════
#  PART B2 — MLEM / Richardson–Lucy  (iterative, statistical)
# ═══════════════════════════════════════════════════════════════════════
#
#  FDK is a one-shot analytic inverse: fast, but it ignores noise.  MLEM
#  (Maximum-Likelihood Expectation-Maximization), of which Richardson–Lucy
#  is the deblurring form, instead ITERATES toward the volume that best
#  explains the measured data under a Poisson model.  It reuses exactly the
#  validated matched pair A = project() and A^T = adjoint():
#
#       x_{k+1} = x_k / (A^T 1) * A^T ( b / (A x_k) )
#
#  where b is the measured (nonnegative) projection data, A x_k is the
#  current estimate's forward projection, and A^T 1 is the "sensitivity"
#  image.  The update is multiplicative, so a nonnegative start stays
#  nonnegative — a natural fit for attenuation (mu >= 0).

def mlem_reconstruct(data, coords, geo, n_iter=15, n_samp=None, verbose=True):
    """
    Richardson–Lucy / MLEM reconstruction on the object grid.

    Parameters
    ----------
    data   : (n_angles, nv, nu)  nonnegative projection data (log line
             integrals; clip any small negative noise to 0 before calling).
    n_iter : number of EM iterations.

    Returns
    -------
    x : (N, N, N) reconstructed attenuation volume.
    """
    N = len(coords['x'])
    eps = 1e-9

    # sensitivity image  A^T 1  (how strongly each voxel is seen)
    sens = adjoint(np.ones_like(data), coords, geo, n_samp)
    sens = np.clip(sens, eps, None)

    # nonnegative starting estimate
    x = np.full((N, N, N), 0.05, dtype=np.float64)

    for it in range(n_iter):
        fwd = project(x, coords, geo, n_samp)          # A x_k
        fwd = np.clip(fwd, eps, None)
        ratio = data / fwd                           # b / (A x_k)
        correction = adjoint(ratio, coords, geo, n_samp)   # A^T(...)
        x = x / sens * correction                    # multiplicative update
        x = np.clip(x, 0, None)
        if verbose:
            print(f"     MLEM iter {it + 1:2d}/{n_iter}  "
                  f"mu range [{x.min():.3f}, {x.max():.3f}]")
    return x


# ═══════════════════════════════════════════════════════════════════════
#  PART C — figures
# ═══════════════════════════════════════════════════════════════════════

def demo_filter_stage(logp, geo, filtered, save='recon_stage_filter.png'):
    """Show the ramp filter and a projection row before/after filtering."""
    nu = geo['det_nu']
    npad = int(2 ** np.ceil(np.log2(2 * nu)))
    ramp = ramp_filter_1d(npad)
    freqs = fftfreq(npad)
    order = np.argsort(freqs)

    view, row = 0, geo['det_nv'] // 2
    before = logp[view, row, :]
    after = filtered[view, row, :]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(freqs[order], ramp[order], 'b-')
    ax[0].set_title('Ram-Lak ramp filter  |omega|')
    ax[0].set_xlabel('frequency'); ax[0].set_ylabel('gain')
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(geo['u'], before, 'k-')
    ax[1].set_title('Projection row — BEFORE filtering')
    ax[1].set_xlabel('u [cm]'); ax[1].set_ylabel('p̂')
    ax[1].grid(True, alpha=0.3)

    ax[2].plot(geo['u'], after, 'r-')
    ax[2].set_title('Projection row — AFTER ramp filter')
    ax[2].set_xlabel('u [cm]'); ax[2].set_ylabel('filtered')
    ax[2].grid(True, alpha=0.3)

    fig.suptitle('Stage: ramp filtering sharpens each projection', fontsize=13)
    fig.tight_layout(); fig.savefig(save, dpi=140); plt.close(fig)
    print(f"  Saved {save}")


def demo_unfiltered_vs_fdk(true_mu, bp, fdk, save='recon_unfiltered_vs_fdk.png'):
    """Ground truth vs unfiltered BP vs FDK vs error."""
    mid = true_mu.shape[2] // 2
    rmid = fdk.shape[2] // 2
    # resample-free: assume same N for display slice indices
    t = true_mu[:, :, true_mu.shape[2] // 2].T
    b = bp[:, :, rmid].T
    f = fdk[:, :, rmid].T
    err = f - (t if t.shape == f.shape else np.zeros_like(f))

    fig, ax = plt.subplots(1, 4, figsize=(17, 4.3))
    for a, img, title, cm in [
        (ax[0], t, 'True phantom', 'gray'),
        (ax[1], b, 'Unfiltered backprojection\n(A^T p — blurred)', 'gray'),
        (ax[2], f, 'FDK reconstruction\n(ramp-filtered)', 'gray'),
    ]:
        im = a.imshow(img, cmap=cm, origin='lower'); a.set_title(title)
        fig.colorbar(im, ax=a, shrink=0.7)
    im = ax[3].imshow(err, cmap='seismic', origin='lower',
                      vmin=-abs(err).max() or -1, vmax=abs(err).max() or 1)
    ax[3].set_title('FDK − true (error)')
    fig.colorbar(im, ax=ax[3], shrink=0.7)

    fig.suptitle('Why filtering matters: backprojection alone blurs; '
                 'the ramp filter recovers edges', fontsize=13)
    fig.tight_layout(); fig.savefig(save, dpi=140); plt.close(fig)
    print(f"  Saved {save}")


def demo_view_buildup(logp, geo, N, vox, save='recon_view_buildup.png'):
    """FDK reconstruction using increasing numbers of views."""
    n_all = geo['n_angles']
    counts = [1, 3, 6, 12, 24, n_all]
    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    for a, nv_used in zip(ax.ravel(), counts):
        idx = np.linspace(0, n_all - 1, nv_used, dtype=int)
        sub_geo = dict(geo)
        sub_geo['angles'] = geo['angles'][idx]
        sub_geo['n_angles'] = nv_used
        r = recon_fdk(logp[idx], sub_geo, N, vox)
        im = a.imshow(r[:, :, N // 2].T, cmap='gray', origin='lower')
        a.set_title(f'{nv_used} view' + ('s' if nv_used > 1 else ''))
        fig.colorbar(im, ax=a, shrink=0.6)
    fig.suptitle('Image formation: the phantom emerges as views accumulate',
                 fontsize=13)
    fig.tight_layout(); fig.savefig(save, dpi=140); plt.close(fig)
    print(f"  Saved {save}")


def demo_fdk_vs_mlem(true_mu, p_clean, coords, geo, N, vox,
                     N0_lowdose=3000.0, n_iter=15,
                     save='recon_fdk_vs_mlem.png'):
    """
    Compare FDK (analytic) vs MLEM (iterative) on the SAME noisy low-dose
    data.  MLEM models the Poisson statistics, so it usually looks cleaner
    at low dose, at the cost of being iterative.
    """
    # ── make noisy low-dose data from the clean line integrals ────
    rng = np.random.default_rng(7)
    mean_counts = N0_lowdose * np.exp(-p_clean)
    Y = rng.poisson(np.clip(mean_counts, 0, None)).astype(float)
    p_hat = -np.log((Y + 1.0) / N0_lowdose)

    # ── reconstruct both ways ─────────────────────────────────────
    print("   FDK on noisy data ...")
    fdk = recon_fdk(p_hat, geo, N, vox)
    print(f"   MLEM on noisy data ({n_iter} iterations) ...")
    mlem = mlem_reconstruct(np.clip(p_hat, 0, None), coords, geo, n_iter)

    rmid = N // 2
    t = true_mu[:, :, true_mu.shape[2] // 2].T
    f = fdk[:, :, rmid].T
    mg = mlem[:, :, rmid].T

    fig, ax = plt.subplots(1, 4, figsize=(17, 4.3))
    vmax = float(true_mu.max())
    for a, img, title in [
        (ax[0], t, 'True phantom'),
        (ax[1], f, f'FDK (noisy, N0={N0_lowdose:g})'),
        (ax[2], mg, f'MLEM ({n_iter} iter, same data)'),
    ]:
        im = a.imshow(img, cmap='gray', origin='lower', vmin=0, vmax=vmax)
        a.set_title(title)
        fig.colorbar(im, ax=a, shrink=0.7)

    # central-line profile comparison
    mid = t.shape[0] // 2
    ax[3].plot(t[mid], 'k-', lw=1.6, label='true')
    ax[3].plot(f[mid], 'r-', lw=0.9, alpha=0.8, label='FDK')
    ax[3].plot(mg[mid], 'b-', lw=1.1, alpha=0.9, label='MLEM')
    ax[3].set_title('Central line profile')
    ax[3].set_xlabel('voxel'); ax[3].set_ylabel('mu [cm$^{-1}$]')
    ax[3].legend(); ax[3].grid(True, alpha=0.3)

    fig.suptitle('FDK vs MLEM (Richardson–Lucy) on identical noisy data',
                 fontsize=13)
    fig.tight_layout(); fig.savefig(save, dpi=140); plt.close(fig)
    print(f"  Saved {save}")


def demo_final_slices(true_mu, fdk, save='recon_phantom_3slices.png'):
    """Final FDK volume as three orthogonal slices vs the true phantom."""
    N = true_mu.shape[0]; R = fdk.shape[0]
    tm, rm = N // 2, R // 2
    fig, ax = plt.subplots(2, 3, figsize=(13, 8))
    rows = [('True phantom', true_mu, tm), ('FDK reconstruction', fdk, rm)]
    for ri, (label, vol, m) in enumerate(rows):
        for ci, (title, sl) in enumerate([
            ('axial (z)', vol[:, :, m]),
            ('coronal (y)', vol[:, m, :]),
            ('sagittal (x)', vol[m, :, :]),
        ]):
            im = ax[ri, ci].imshow(sl.T, cmap='gray', origin='lower')
            ax[ri, ci].set_title(f'{label} — {title}')
            fig.colorbar(im, ax=ax[ri, ci], shrink=0.6)
    fig.suptitle('Reconstructed 3-D image of the phantom', fontsize=13)
    fig.tight_layout(); fig.savefig(save, dpi=140); plt.close(fig)
    print(f"  Saved {save}")


# ═══════════════════════════════════════════════════════════════════════
#  main
# ═══════════════════════════════════════════════════════════════════════

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reconstruction_walkthrough")   # all figures are written here


def main():
    N, VOX = 48, 0.05
    N0 = 1e5

    os.makedirs(OUTDIR, exist_ok=True)

    print("=" * 60)
    print("  Reconstruction walkthrough: object -> data -> image")
    print(f"  Output folder: {OUTDIR}/")
    print("=" * 60)

    # ── 1. object and simulated data ──────────────────────────────
    print("\n[1] Phantom + forward projection (the data) ...")
    mu, q_soft, q_bone, coords = create_phantom(N, VOX)
    geo = make_geometry(50.0, 100.0, n_angles=60,
                        det_nu=64, det_nv=64, det_pitch=0.10)
    p = forward_project(mu, coords, geo)         # line integrals  p = A mu
    logp = p.copy()                              # clean p_hat (noiseless)

    # ── 2. the mathematics: adjointness test ──────────────────────
    print("\n[2] Mathematics — projector/backprojector adjoint test ...")
    adjoint_test()

    # ── 3. unfiltered backprojection vs FDK ───────────────────────
    print("\n[3] Reconstructing (unfiltered BP and FDK) ...")
    bp = recon_unfiltered(logp, geo, N, VOX)
    fdk, weighted, filtered = recon_fdk(logp, geo, N, VOX, return_stages=True)

    # ── 4. figures (all saved into OUTDIR) ────────────────────────
    print("\n[4] Writing figures ...")
    demo_filter_stage(logp, geo, filtered,
                      os.path.join(OUTDIR, 'recon_stage_filter.png'))
    demo_unfiltered_vs_fdk(mu, bp, fdk,
                           os.path.join(OUTDIR, 'recon_unfiltered_vs_fdk.png'))
    demo_view_buildup(logp, geo, N, VOX,
                      os.path.join(OUTDIR, 'recon_view_buildup.png'))
    demo_final_slices(mu, fdk,
                      os.path.join(OUTDIR, 'recon_phantom_3slices.png'))

    # ── 5. optional extension: MLEM / Richardson–Lucy vs FDK ──────
    print("\n[5] MLEM (Richardson–Lucy) vs FDK on noisy data "
          "(optional extension) ...")
    demo_fdk_vs_mlem(mu, p, coords, geo, N, VOX,
                     save=os.path.join(OUTDIR, 'recon_fdk_vs_mlem.png'))

    # ── 6. coronal/sagittal 3-D slice-sweep animation ─────────────
    print("\n[6] Coronal + sagittal 3-D slice-sweep GIF ...")
    make_orthoslice_gif(fdk, coords,
                        os.path.join(OUTDIR, 'ortho_slices_3d.gif'),
                        n_frames=48, title='FDK reconstruction')

    print(f"\n✓ Done. Output written to {OUTDIR}/:")
    for f in ['recon_stage_filter.png', 'recon_unfiltered_vs_fdk.png',
              'recon_view_buildup.png', 'recon_phantom_3slices.png',
              'recon_fdk_vs_mlem.png', 'ortho_slices_3d.gif']:
        print(f"    {OUTDIR}/{f}")


if __name__ == "__main__":
    main()