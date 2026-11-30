"""
visualizations.py  —  3-D cone-beam CT visualisations.

Outputs (all saved to disk):
  1. phantom_3d.png        — TRUE 3-D render of the phantom volume
  2. geometry_3d.png       — TRUE 3-D source / detector / cone diagram
  3. sinogram.png          — 2-D central-row sinogram (sinograms stay 2-D)
  4. noise_comparison.png  — 2-D clean vs noisy central projections
  5. cbct_scan.gif         — TRUE 3-D animated gantry rotation + sinogram
  6. detector_scan.gif     — 3-D gantry + the live 2-D DETECTOR IMAGE
                             (what the flat panel reads out each view)

The phantom and the scan animation are drawn on real mpl 3-D axes
(projection='3d'), so you see the volume and the cone-beam orbit in space.

For the scan GIF the tiny phantom (~1.6 cm) is scaled up visually inside
the large gantry (D_SO = 50 cm) so it is actually visible — this is a
display-only scale; the physics / geometry code is never altered.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# ── helper: phantom point cloud ──────────────────────────────────────

def _phantom_points(mu_volume, q_soft, q_bone, coords, ds=2, thresh=0.08):
    """
    Return (soft_pts, bone_pts) as physical-coordinate point clouds,
    downsampled by factor *ds*.
    """
    xc = coords['x'][::ds]
    yc = coords['y'][::ds]
    zc = coords['z'][::ds]
    mu = mu_volume[::ds, ::ds, ::ds]
    qs = q_soft[::ds, ::ds, ::ds]
    qb = q_bone[::ds, ::ds, ::ds]

    X, Y, Z = np.meshgrid(xc, yc, zc, indexing='ij')

    bone_mask = qb > 0.1
    soft_mask = (mu > mu.max() * thresh) & (~bone_mask)

    soft_pts = np.column_stack([X[soft_mask], Y[soft_mask], Z[soft_mask]])
    bone_pts = np.column_stack([X[bone_mask], Y[bone_mask], Z[bone_mask]])
    return soft_pts, bone_pts


# ── 1. TRUE 3-D phantom render ───────────────────────────────────────

def phantom_3d_render(mu_volume, q_soft, q_bone, coords,
                      save_path='phantom_3d.png'):
    """Render the phantom volume in 3-D from three viewpoints."""
    soft_pts, bone_pts = _phantom_points(mu_volume, q_soft, q_bone,
                                         coords, ds=2)

    views = [(18, 45, 'Perspective'), (0, 0, 'Front (x–z)'),
             (90, -90, 'Top (x–y)')]

    fig = plt.figure(figsize=(16, 5.5))
    for i, (elev, azim, title) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        if len(soft_pts):
            ax.scatter(soft_pts[:, 0], soft_pts[:, 1], soft_pts[:, 2],
                       c='lightgray', s=6, alpha=0.08, marker='o',
                       edgecolors='none', label='soft tissue')
        if len(bone_pts):
            ax.scatter(bone_pts[:, 0], bone_pts[:, 1], bone_pts[:, 2],
                       c='crimson', s=12, alpha=0.6, marker='o',
                       edgecolors='none', label='bone')
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title)
        ax.set_xlabel('x [cm]')
        ax.set_ylabel('y [cm]')
        ax.set_zlabel('z [cm]')
        lim = coords['x'][-1]
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_box_aspect((1, 1, 1))

    fig.suptitle('3-D Phantom (attenuation volume)', fontsize=14)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {save_path}")


# ── 2. TRUE 3-D geometry diagram ─────────────────────────────────────

def _detector_quad(src, c_det, u_hat, v_hat, hw):
    """Return the 4 corners of the detector plane (schematic size *hw*)."""
    return [
        c_det - hw * u_hat - hw * v_hat,
        c_det + hw * u_hat - hw * v_hat,
        c_det + hw * u_hat + hw * v_hat,
        c_det - hw * u_hat + hw * v_hat,
    ]


def geometry_3d(geo, save_path='geometry_3d.png'):
    """3-D diagram of one cone-beam view: source, cone, detector plane."""
    D_SO, D_SD = geo['D_SO'], geo['D_SD']
    det_vis_hw = 0.45 * D_SO    # schematic detector half-size

    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection='3d')

    beta = 0.3
    cb, sb = np.cos(beta), np.sin(beta)
    src = D_SO * np.array([cb, sb, 0.0])
    n_hat = np.array([-cb, -sb, 0.0])
    u_hat = np.array([-sb, cb, 0.0])
    v_hat = np.array([0.0, 0.0, 1.0])
    c_det = src + D_SD * n_hat

    # gantry orbit (source path)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(D_SO * np.cos(th), D_SO * np.sin(th), 0, 'k--', alpha=0.3)

    # source
    ax.scatter(*src, color='red', s=70, zorder=5)
    ax.text(src[0], src[1], src[2] + 4, 'Source', color='red')

    # isocentre
    ax.scatter(0, 0, 0, color='black', marker='+', s=120)
    ax.text(0, 0, -6, 'Isocentre', color='black')

    # detector plane
    corners = _detector_quad(src, c_det, u_hat, v_hat, det_vis_hw)
    quad = Poly3DCollection([corners], alpha=0.25, facecolor='royalblue',
                            edgecolor='navy')
    ax.add_collection3d(quad)
    ax.text(c_det[0], c_det[1], c_det[2] - det_vis_hw - 4,
            'Detector', color='navy')

    # cone rays to detector corners + centre
    for corner in corners + [c_det]:
        ax.plot([src[0], corner[0]], [src[1], corner[1]],
                [src[2], corner[2]], 'y-', lw=0.8, alpha=0.7)

    lim = D_SD * 0.7
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel('x [cm]')
    ax.set_ylabel('y [cm]')
    ax.set_zlabel('z [cm]')
    ax.set_title('Cone-Beam CT Geometry (3-D)')
    ax.view_init(elev=22, azim=50)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {save_path}")


# ── 3. sinogram (2-D) ────────────────────────────────────────────────

def sinogram_display(projections, geo, save_path='sinogram.png'):
    """Central-row sinogram: (angle, u) slice at v = nv//2."""
    nv = projections.shape[1]
    sino = projections[:, nv // 2, :]

    fig, ax = plt.subplots(figsize=(8, 5))
    extent = [geo['u'][0], geo['u'][-1],
              np.degrees(geo['angles'][-1]),
              np.degrees(geo['angles'][0])]
    im = ax.imshow(sino, aspect='auto', cmap='hot', extent=extent)
    ax.set_xlabel('Detector u [cm]')
    ax.set_ylabel('Angle [deg]')
    ax.set_title('Sinogram (central row, v = 0)')
    fig.colorbar(im, ax=ax, label='Line integral [cm]')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {save_path}")


# ── 4. noise comparison (2-D) ────────────────────────────────────────

def noise_comparison(clean_proj, noisy_counts, N0, geo,
                     save_path='noise_comparison.png'):
    """Side-by-side: clean line integral vs noisy log-projection."""
    idx = 0
    nv = clean_proj.shape[1]
    mid = nv // 2

    clean_row = clean_proj[idx, mid, :]
    noisy_row = -np.log((noisy_counts[idx, mid, :] + 1) / N0)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(geo['u'], clean_row, 'b-', lw=1.2)
    axes[0].set_title('Clean projection (central row)')
    axes[0].set_xlabel('u [cm]')
    axes[0].set_ylabel('Line integral [cm]')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(geo['u'], noisy_row, 'r-', lw=0.8, alpha=0.8)
    axes[1].plot(geo['u'], clean_row, 'b--', lw=0.8, alpha=0.5, label='clean')
    axes[1].set_title('Noisy log-projection (central row)')
    axes[1].set_xlabel('u [cm]')
    axes[1].set_ylabel('p̂ = −log((Y+ε)/N₀)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"  Saved {save_path}")


# ── 5. TRUE 3-D scan GIF ─────────────────────────────────────────────

def make_3d_scan_gif(mu_volume, q_soft, q_bone, coords, projections, geo,
                     save_path='cbct_scan.gif', n_frames=40):
    """
    Animated 3-D GIF: the source orbits the phantom on the gantry circle,
    the detector plane tracks opposite it, the cone of rays is drawn, and
    the central-row sinogram builds up beside the 3-D scene.
    """
    D_SO, D_SD = geo['D_SO'], geo['D_SD']
    angles = geo['angles']
    n_angles = len(angles)
    det_vis_hw = 0.42 * D_SO

    # phantom point cloud, scaled up visually inside the gantry
    soft_pts, bone_pts = _phantom_points(mu_volume, q_soft, q_bone,
                                         coords, ds=3)
    phys_half = max(abs(coords['x'][0]), 1e-6)
    vis_scale = (0.32 * D_SO) / phys_half
    soft_pts = soft_pts * vis_scale
    bone_pts = bone_pts * vis_scale

    # sinogram (central row)
    nv = projections.shape[1]
    sino = projections[:, nv // 2, :]

    frame_idx = np.linspace(0, n_angles - 1, n_frames, dtype=int)
    v_hat = np.array([0.0, 0.0, 1.0])

    fig = plt.figure(figsize=(13, 6))
    ax3d = fig.add_subplot(1, 2, 1, projection='3d')
    ax2d = fig.add_subplot(1, 2, 2)

    th = np.linspace(0, 2 * np.pi, 160)
    orbit = (D_SO * np.cos(th), D_SO * np.sin(th), np.zeros_like(th))

    def draw(fi):
        ia = frame_idx[fi]
        beta = angles[ia]
        cb, sb = np.cos(beta), np.sin(beta)

        # ── 3-D scene ──────────────────────────────────────────
        ax3d.clear()
        ax3d.plot(orbit[0], orbit[1], orbit[2], 'k--', alpha=0.25)

        # phantom
        if len(soft_pts):
            ax3d.scatter(soft_pts[:, 0], soft_pts[:, 1], soft_pts[:, 2],
                         c='lightgray', s=5, alpha=0.10,
                         edgecolors='none')
        if len(bone_pts):
            ax3d.scatter(bone_pts[:, 0], bone_pts[:, 1], bone_pts[:, 2],
                         c='crimson', s=10, alpha=0.55,
                         edgecolors='none')

        src = D_SO * np.array([cb, sb, 0.0])
        n_hat = np.array([-cb, -sb, 0.0])
        u_hat = np.array([-sb, cb, 0.0])
        c_det = src + D_SD * n_hat

        # source
        ax3d.scatter(*src, color='red', s=55, zorder=6)

        # detector plane
        corners = _detector_quad(src, c_det, u_hat, v_hat, det_vis_hw)
        quad = Poly3DCollection([corners], alpha=0.22,
                                facecolor='royalblue', edgecolor='navy')
        ax3d.add_collection3d(quad)

        # cone rays
        for corner in corners:
            ax3d.plot([src[0], corner[0]], [src[1], corner[1]],
                      [src[2], corner[2]], 'y-', lw=0.6, alpha=0.6)

        lim = D_SO * 1.15
        ax3d.set_xlim(-lim, lim)
        ax3d.set_ylim(-lim, lim)
        ax3d.set_zlim(-lim, lim)
        ax3d.set_box_aspect((1, 1, 1))
        ax3d.set_xlabel('x [cm]')
        ax3d.set_ylabel('y [cm]')
        ax3d.set_zlabel('z [cm]')
        ax3d.set_title(f'3-D CBCT scan   β = {np.degrees(beta):.0f}°')
        ax3d.view_init(elev=20, azim=35)

        # ── sinogram build-up ──────────────────────────────────
        ax2d.clear()
        partial = sino[:ia + 1, :]
        if partial.shape[0] > 1:
            ax2d.imshow(partial, aspect='auto', cmap='hot',
                        extent=[geo['u'][0], geo['u'][-1],
                                np.degrees(angles[ia]), 0],
                        origin='upper')
        ax2d.set_xlim(geo['u'][0], geo['u'][-1])
        ax2d.set_ylim(360, 0)
        ax2d.set_xlabel('u [cm]')
        ax2d.set_ylabel('Angle [deg]')
        ax2d.set_title('Sinogram (building)')

    ani = animation.FuncAnimation(fig, draw, frames=n_frames, interval=100)
    ani.save(save_path, writer='pillow', fps=10)
    plt.close(fig)
    print(f"  Saved {save_path}")


# ── 6. 3-D gantry + live 2-D DETECTOR IMAGE GIF ──────────────────────

def _draw_gantry_3d(ax3d, beta, geo, soft_pts, bone_pts, orbit,
                    det_vis_hw, v_hat):
    """Draw one 3-D gantry frame (phantom + source + detector + cone)."""
    D_SO, D_SD = geo['D_SO'], geo['D_SD']
    ax3d.plot(orbit[0], orbit[1], orbit[2], 'k--', alpha=0.25)

    if len(soft_pts):
        ax3d.scatter(soft_pts[:, 0], soft_pts[:, 1], soft_pts[:, 2],
                     c='lightgray', s=5, alpha=0.10, edgecolors='none')
    if len(bone_pts):
        ax3d.scatter(bone_pts[:, 0], bone_pts[:, 1], bone_pts[:, 2],
                     c='crimson', s=10, alpha=0.55, edgecolors='none')

    cb, sb = np.cos(beta), np.sin(beta)
    src = D_SO * np.array([cb, sb, 0.0])
    n_hat = np.array([-cb, -sb, 0.0])
    u_hat = np.array([-sb, cb, 0.0])
    c_det = src + D_SD * n_hat

    ax3d.scatter(*src, color='red', s=55, zorder=6)

    corners = _detector_quad(src, c_det, u_hat, v_hat, det_vis_hw)
    quad = Poly3DCollection([corners], alpha=0.22, facecolor='royalblue',
                            edgecolor='navy')
    ax3d.add_collection3d(quad)
    for corner in corners:
        ax3d.plot([src[0], corner[0]], [src[1], corner[1]],
                  [src[2], corner[2]], 'y-', lw=0.6, alpha=0.6)

    lim = D_SO * 1.15
    ax3d.set_xlim(-lim, lim)
    ax3d.set_ylim(-lim, lim)
    ax3d.set_zlim(-lim, lim)
    ax3d.set_box_aspect((1, 1, 1))
    ax3d.set_xlabel('x [cm]')
    ax3d.set_ylabel('y [cm]')
    ax3d.set_zlabel('z [cm]')
    ax3d.view_init(elev=20, azim=35)


def make_detector_view_gif(mu_volume, q_soft, q_bone, coords, projections,
                           geo, N0=1e5, save_path='detector_scan.gif',
                           n_frames=72):
    """
    3-D gantry (left) beside the live 2-D DETECTOR IMAGE (right).

    The right panel is what the flat-panel detector actually reads out at
    each view angle β: the 2-D photon-count radiograph  Y = N0·exp(−p),
    with u across and v up.  As the source orbits slowly, the panel
    refreshes to the projection for that angle — no sinogram involved.
    """
    D_SO = geo['D_SO']
    angles = geo['angles']
    n_angles = len(angles)
    det_vis_hw = 0.42 * D_SO
    v_hat = np.array([0.0, 0.0, 1.0])

    # phantom cloud, scaled up visually inside the gantry
    soft_pts, bone_pts = _phantom_points(mu_volume, q_soft, q_bone,
                                         coords, ds=3)
    phys_half = max(abs(coords['x'][0]), 1e-6)
    vis_scale = (0.32 * D_SO) / phys_half
    soft_pts = soft_pts * vis_scale
    bone_pts = bone_pts * vis_scale

    # detector photon-count images for every view (radiographs)
    counts = N0 * np.exp(-projections)        # (na, nv, nu)
    vmin, vmax = counts.min(), counts.max()
    u0, u1 = geo['u'][0], geo['u'][-1]
    v0, v1 = geo['v'][0], geo['v'][-1]

    frame_idx = np.linspace(0, n_angles - 1, n_frames, dtype=int)

    th = np.linspace(0, 2 * np.pi, 160)
    orbit = (D_SO * np.cos(th), D_SO * np.sin(th), np.zeros_like(th))

    fig = plt.figure(figsize=(12.5, 6))
    ax3d = fig.add_subplot(1, 2, 1, projection='3d')
    ax2d = fig.add_subplot(1, 2, 2)

    def draw(fi):
        ia = frame_idx[fi]
        beta = angles[ia]

        ax3d.clear()
        _draw_gantry_3d(ax3d, beta, geo, soft_pts, bone_pts, orbit,
                        det_vis_hw, v_hat)
        ax3d.set_title(f'Source orbiting   β = {np.degrees(beta):.0f}°')

        ax2d.clear()
        ax2d.imshow(counts[ia], cmap='gray', vmin=vmin, vmax=vmax,
                    extent=[u0, u1, v0, v1], origin='lower', aspect='equal')
        ax2d.set_xlabel('detector u [cm]')
        ax2d.set_ylabel('detector v [cm]')
        ax2d.set_title(f'What the detector sees (photon counts)\n'
                       f'view β = {np.degrees(beta):.0f}°')

    ani = animation.FuncAnimation(fig, draw, frames=n_frames, interval=125)
    ani.save(save_path, writer='pillow', fps=8)
    plt.close(fig)
    print(f"  Saved {save_path}")


# ── 7. 3-D orthogonal-slice sweep GIF (coronal + sagittal) ───────────

def make_orthoslice_gif(volume, coords, save_path='ortho_slices_3d.gif',
                        n_frames=48, title='Reconstructed volume'):
    """
    3-D fly-through of a volume: a coronal plane and a sagittal plane
    sweep through the 3-D point cloud (left), with the corresponding
    2-D coronal and sagittal slices shown live (middle, right).

    coronal  = fixed y (x–z plane);  sagittal = fixed x (y–z plane).
    """
    Nx, Ny, Nz = volume.shape
    xc, yc, zc = coords['x'], coords['y'], coords['z']

    # faint point cloud for 3-D context
    thr = volume.max() * 0.12
    ds = 2
    sub = volume[::ds, ::ds, ::ds]
    ix, iy, iz = np.where(sub > thr)
    px, py, pz = xc[::ds][ix], yc[::ds][iy], zc[::ds][iz]

    lim = max(abs(xc[0]), abs(xc[-1]))
    frames = np.linspace(0, Nx - 1, n_frames).astype(int)
    vmax = float(volume.max())

    fig = plt.figure(figsize=(15, 5))
    ax3d = fig.add_subplot(1, 3, 1, projection='3d')
    ax_cor = fig.add_subplot(1, 3, 2)
    ax_sag = fig.add_subplot(1, 3, 3)

    def plane(ax, kind, pos):
        if kind == 'coronal':   # fixed y, spans x–z
            c = [[-lim, pos, -lim], [lim, pos, -lim],
                 [lim, pos, lim], [-lim, pos, lim]]
            fc = 'royalblue'
        else:                   # sagittal: fixed x, spans y–z
            c = [[pos, -lim, -lim], [pos, lim, -lim],
                 [pos, lim, lim], [pos, -lim, lim]]
            fc = 'crimson'
        ax.add_collection3d(Poly3DCollection([c], alpha=0.25,
                                             facecolor=fc, edgecolor='k'))

    def draw(fi):
        j = frames[fi]                # same index for coronal & sagittal
        y_pos, x_pos = yc[j], xc[j]

        ax3d.clear()
        if len(px):
            ax3d.scatter(px, py, pz, c='lightgray', s=5, alpha=0.10,
                         edgecolors='none')
        plane(ax3d, 'coronal', y_pos)
        plane(ax3d, 'sagittal', x_pos)
        ax3d.set_xlim(-lim, lim); ax3d.set_ylim(-lim, lim)
        ax3d.set_zlim(-lim, lim); ax3d.set_box_aspect((1, 1, 1))
        ax3d.set_xlabel('x'); ax3d.set_ylabel('y'); ax3d.set_zlabel('z')
        ax3d.view_init(elev=18, azim=40)
        ax3d.set_title(f'{title}\ncoronal (blue) + sagittal (red)')

        ax_cor.clear()
        ax_cor.imshow(volume[:, j, :].T, cmap='gray', origin='lower',
                      vmin=0, vmax=vmax)
        ax_cor.set_title(f'Coronal slice  y[{j}]')
        ax_cor.set_xlabel('x'); ax_cor.set_ylabel('z')

        ax_sag.clear()
        ax_sag.imshow(volume[j, :, :].T, cmap='gray', origin='lower',
                      vmin=0, vmax=vmax)
        ax_sag.set_title(f'Sagittal slice  x[{j}]')
        ax_sag.set_xlabel('y'); ax_sag.set_ylabel('z')

    ani = animation.FuncAnimation(fig, draw, frames=n_frames, interval=120)
    ani.save(save_path, writer='pillow', fps=10)
    plt.close(fig)
    print(f"  Saved {save_path}")