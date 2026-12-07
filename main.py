"""
main.py  —  End-to-end 3-D cone-beam CT simulation pipeline.

Workflow:
  1. Create 3-D phantom  (phantom.py)
  2. Forward-project      (forward_model.py)
  3. Add scatter + noise  (physics.py)
  4. FDK reconstruct      (reconstruction.py)
  5. Generate outputs     (visualizations.py)
  6. Run validation       (validation.py)

All sizes are kept small (N=64, 60 angles, 64×64 detector) so the
pipeline finishes in reasonable time on a laptop with pure Python/NumPy.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main")
os.makedirs(OUTDIR, exist_ok=True)

from phantom import create_phantom, mu_at_energy, DEFAULT_ENERGIES, DEFAULT_WEIGHTS
from forward_model import make_geometry, forward_project, ideal_counts, forward_project_poly
from reconstruction import fdk_reconstruct
from physics import (scatter_estimate, total_expected_counts,
                     simulate_noisy_counts, log_projection,
                     effective_attenuation)
from visualizations import (phantom_3d_render, geometry_3d, sinogram_display,
                            noise_comparison, make_3d_scan_gif,
                            make_detector_view_gif)
from validation import run_all as run_validation

# ── configuration ─────────────────────────────────────────────────────

N_VOX       = 64        # phantom voxels per side
VOXEL_SIZE  = 0.05      # cm  → phantom spans 3.2 cm
D_SO        = 50.0      # source–isocentre [cm]
D_SD        = 100.0     # source–detector  [cm]
N_ANGLES    = 60        # projection views (full 360°)
DET_NU      = 64        # detector columns
DET_NV      = 64        # detector rows
DET_PITCH   = 0.10      # detector pixel spacing [cm]
N0          = 1e5       # photon fluence per pixel
KAPPA       = 0.02      # scatter-to-primary ratio
SIGMA_PX    = 5.0       # scatter kernel width [pixels]
DARK        = 10.0      # dark-current counts
RECON_N     = 64        # reconstruction voxels per side
RECON_VOXEL = 0.05      # reconstruction voxel size [cm]


def main():
    print("=" * 55)
    print("  3-D Cone-Beam CT Simulation Pipeline")
    print("=" * 55)

    # ── 1. phantom ────────────────────────────────────────────────
    print("\n[1/6] Creating 3-D phantom …")
    mu_mono, q_soft, q_bone, coords = create_phantom(N_VOX, VOXEL_SIZE)
    print(f"       Volume shape: {mu_mono.shape}")

    # ── 2. geometry + forward projection ──────────────────────────
    print("\n[2/6] Forward projecting (monoenergetic) …")
    geo = make_geometry(D_SO, D_SD, N_ANGLES, DET_NU, DET_NV, DET_PITCH)
    projections = forward_project(mu_mono, coords, geo)
    print(f"       Projections shape: {projections.shape}")
    print(f"       p range: [{projections.min():.4f}, {projections.max():.4f}]")

    # ── 3. polychromatic (beam hardening) ─────────────────────────
    print("\n[3/6] Polychromatic forward projection …")
    mu_E = mu_at_energy(q_soft, q_bone, DEFAULT_ENERGIES)  # (L, N, N, N)
    poly_counts, proj_E = forward_project_poly(mu_E, coords, geo,
                                                DEFAULT_WEIGHTS, N0)
    print(f"       Polychromatic counts range: "
          f"[{poly_counts.min():.0f}, {poly_counts.max():.0f}]")

    # ── 4. scatter + noise ────────────────────────────────────────
    print("\n[4/6] Adding scatter and Poisson noise …")
    primary = ideal_counts(projections, N0)
    scatter = scatter_estimate(primary, N0, KAPPA, SIGMA_PX)
    expected = total_expected_counts(primary, scatter, DARK)
    noisy = simulate_noisy_counts(expected)
    print(f"       Noisy counts range: [{noisy.min():.0f}, {noisy.max():.0f}]")

    # log-projection for reconstruction
    log_proj_clean = log_projection(primary, N0, eps=1.0)
    log_proj_noisy = log_projection(noisy, N0, eps=1.0)

    # ── 5. FDK reconstruction ─────────────────────────────────────
    print("\n[5/6] FDK reconstruction (clean projections) …")
    recon, recon_coords = fdk_reconstruct(log_proj_clean, geo,
                                          RECON_N, RECON_VOXEL)
    print(f"       Recon shape: {recon.shape}")
    print(f"       μ range: [{recon.min():.4f}, {recon.max():.4f}]")

    # ── 6. save result slices ─────────────────────────────────────
    print("\n[6/6] Generating outputs …")

    # 6a. three orthogonal slices of phantom and reconstruction
    mid = N_VOX // 2
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))

    for i, (title, sl) in enumerate([
        ('Phantom axial (z)', mu_mono[:, :, mid]),
        ('Phantom coronal (y)', mu_mono[:, mid, :]),
        ('Phantom sagittal (x)', mu_mono[mid, :, :]),
    ]):
        im = axes[0, i].imshow(sl.T, cmap='gray', origin='lower')
        axes[0, i].set_title(title)
        fig.colorbar(im, ax=axes[0, i], shrink=0.7)

    rmid = RECON_N // 2
    for i, (title, sl) in enumerate([
        ('Recon axial (z)', recon[:, :, rmid]),
        ('Recon coronal (y)', recon[:, rmid, :]),
        ('Recon sagittal (x)', recon[rmid, :, :]),
    ]):
        im = axes[1, i].imshow(sl.T, cmap='gray', origin='lower')
        axes[1, i].set_title(title)
        fig.colorbar(im, ax=axes[1, i], shrink=0.7)

    fig.suptitle('3-D CBCT: Phantom vs FDK Reconstruction', fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, 'slices.png'), dpi=150)
    plt.close(fig)
    print("  Saved slices.png")

    # 6b. beam-hardening curve
    d = np.linspace(0.01, 4.0, 200)
    from phantom import MU_SOFT
    mu_eff = effective_attenuation(d, MU_SOFT, DEFAULT_WEIGHTS)
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.plot(d, mu_eff, 'b-', lw=2)
    ax2.axhline(MU_SOFT[len(MU_SOFT)//2], color='r', ls='--',
                label=f'mono μ @ {DEFAULT_ENERGIES[len(DEFAULT_ENERGIES)//2]} keV')
    ax2.set_xlabel('Path length d [cm]')
    ax2.set_ylabel('μ_eff [cm⁻¹]')
    ax2.set_title('Beam-Hardening: Effective Attenuation vs Path Length')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(os.path.join(OUTDIR, 'beam_hardening.png'), dpi=150)
    plt.close(fig2)
    print("  Saved beam_hardening.png")

    # 6c. TRUE 3-D phantom render
    phantom_3d_render(mu_mono, q_soft, q_bone, coords, os.path.join(OUTDIR, 'phantom_3d.png'))

    # 6d. TRUE 3-D geometry diagram
    geometry_3d(geo, os.path.join(OUTDIR, 'geometry_3d.png'))

    # 6e. sinogram (2-D)
    sinogram_display(projections, geo, os.path.join(OUTDIR, 'sinogram.png'))

    # 6f. noise comparison (2-D)
    noise_comparison(projections, noisy, N0, geo, os.path.join(OUTDIR, 'noise_comparison.png'))

    # 6g. TRUE 3-D scan GIF (gantry + sinogram build-up)
    print("  Creating 3-D scan animation (this may take a moment) …")
    make_3d_scan_gif(mu_mono, q_soft, q_bone, coords, projections, geo,
                     os.path.join(OUTDIR, 'cbct_scan.gif'), n_frames=40)

    # 6h. Detector-view GIF (gantry + live 2-D detector image)
    print("  Creating detector-view animation …")
    make_detector_view_gif(mu_mono, q_soft, q_bone, coords, projections,
                           geo, N0, os.path.join(OUTDIR, 'detector_scan.gif'), n_frames=72)

    # ── validation ────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("  Running validation tests …")
    print("=" * 55 + "\n")
    run_validation()

    print(f"\n✓ Pipeline complete.  Output files in {OUTDIR}/:")
    for f in ['slices.png', 'beam_hardening.png', 'phantom_3d.png',
              'geometry_3d.png', 'sinogram.png', 'noise_comparison.png',
              'cbct_scan.gif', 'detector_scan.gif']:
        print(f"    {OUTDIR}/{f}")


if __name__ == "__main__":
    main()