"""Configurable educational cone-beam CT (CBCT) simulation.

The program models a circular cone-beam scan of a small 3-D attenuation
volume.  It creates either an included material phantom or loads a custom
``.npy`` attenuation volume, produces ray-marched detector data, and forms a
central-slice unfiltered backprojection and FDK-style filtered backprojection.

It is deliberately compact and transparent rather than clinically complete.
The projector uses tri-linear interpolation; the FDK reconstruction is an
approximation for a circular trajectory.  Units are cm and 1/cm throughout.

Examples
--------
python CBCTSimulation.py --phantom materials --save-dir results
python CBCTSimulation.py --phantom-file my_volume.npy --n-views 180 --noise
python CBCTSimulation.py --monoenergetic --no-scatter --volume-size 64
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

# Keep the normal interactive backend for PyCharm and local runs.  Only force
# Agg for explicit headless runs, where figures are saved but never displayed.
if "--no-show" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Educational 3-D CBCT simulation")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--phantom", choices=("materials", "sphere"), default="materials",
                        help="Built-in volume (default: materials)")
    source.add_argument("--phantom-file", type=Path, metavar="VOLUME.npy",
                        help="Custom 3-D attenuation volume, shaped (z, y, x), in 1/cm")
    parser.add_argument("--volume-size", type=int, default=48, metavar="N",
                        help="Built-in phantom voxel count in every dimension (default: 48)")
    parser.add_argument("--fov-cm", type=float, default=20.0, metavar="CM",
                        help="Cubic volume field of view in cm (default: 20)")
    parser.add_argument("--n-views", type=int, default=360, metavar="N",
                        help="Number of views over 360 degrees (default: 360)")
    parser.add_argument("--detector-u", type=int, default=96, metavar="N",
                        help="Detector columns (default: 96)")
    parser.add_argument("--detector-v", type=int, default=64, metavar="N",
                        help="Detector rows (default: 64)")
    parser.add_argument("--detector-spacing-cm", type=float, default=0.60, metavar="CM",
                        help="Square detector-pixel pitch (default: 0.60 cm)")
    parser.add_argument("--dso-cm", type=float, default=50.0, metavar="CM",
                        help="Source-to-isocenter distance (default: 50 cm)")
    parser.add_argument("--dsd-cm", type=float, default=100.0, metavar="CM",
                        help="Source-to-detector distance (default: 100 cm)")
    parser.add_argument("--ray-step-cm", type=float, default=None, metavar="CM",
                        help="Ray-march step; defaults to half the voxel spacing")
    parser.add_argument("--photons", type=float, default=50000.0, metavar="N0",
                        help="Incident photons per detector pixel (default: 50000)")
    parser.add_argument("--scatter-strength", type=float, default=0.12, metavar="KAPPA",
                        help="Scatter fraction kappa, zero disables scatter (default: 0.12)")
    parser.add_argument("--scatter-sigma-px", type=float, default=7.0, metavar="SIGMA",
                        help="Scatter Gaussian sigma in detector pixels (default: 7)")
    parser.add_argument("--dark-counts", type=float, default=5.0, metavar="N",
                        help="Expected additive dark counts (default: 5)")
    parser.add_argument("--monoenergetic", action="store_true",
                        help="Use one energy-independent attenuation map")
    parser.add_argument("--no-scatter", action="store_true", help="Disable scatter")
    parser.add_argument("--noise", action="store_true", help="Draw Poisson count data")
    parser.add_argument("--seed", type=int, default=20261118, help="Random seed")
    _script_dir = Path(__file__).resolve().parent
    parser.add_argument("--save-dir", type=Path, default=_script_dir / "CBCTSimulation", metavar="DIR",
                        help="Folder for figures and NumPy arrays (default: CBCTSimulation)")
    parser.add_argument("--no-show", action="store_true", help="Do not open figures")
    return parser.parse_args()


def centered_axis(n: int, fov_cm: float) -> np.ndarray:
    return (np.arange(n) + 0.5) * (fov_cm / n) - 0.5 * fov_cm


def sphere_mask(x: np.ndarray, y: np.ndarray, z: np.ndarray, center: tuple[float, float, float], radius: float) -> np.ndarray:
    return (x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2 <= radius ** 2


def make_builtin_phantom(kind: str, n: int, fov_cm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return attenuation plus soft-tissue and bone material fractions."""
    axis = centered_axis(n, fov_cm)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="xy")
    soft = sphere_mask(x, y, z, (0.0, 0.0, 0.0), 8.3).astype(float)
    bone = np.zeros_like(soft)
    if kind == "sphere":
        soft[:] = 0.0
        soft[sphere_mask(x, y, z, (0.0, 0.0, 0.0), 7.0)] = 1.0
    else:
        # Dense feature, low-contrast insert, air cavity and fine resolution rods.
        bone[sphere_mask(x, y, z, (-2.2, 1.2, 0.0), 2.2)] = 1.0
        soft[sphere_mask(x, y, z, (3.3, -1.7, 0.0), 1.65)] = 0.72
        soft[sphere_mask(x, y, z, (0.0, -4.4, 0.0), 1.25)] = 0.0
        for z0 in (-1.0, 1.0):
            bone[sphere_mask(x, y, z, (4.0, 3.8, z0), 0.38)] = 1.0
    soft[bone > 0] = 0.0
    # Reference attenuation at 70 keV: soft tissue 0.20/cm, bone 0.50/cm.
    mu = 0.20 * soft + 0.50 * bone
    return mu, soft, bone


def load_phantom(path: Path, fov_cm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    volume = np.load(path).astype(float)
    if volume.ndim != 3 or min(volume.shape) < 4:
        raise ValueError("--phantom-file must be a 3-D NumPy array shaped (z, y, x).")
    if np.any(volume < 0):
        raise ValueError("Attenuation values must be nonnegative.")
    # A conservative material split enables the polychromatic experiment for a custom volume.
    bone = np.clip((volume - 0.25) / 0.25, 0.0, 1.0)
    soft = np.clip(volume / 0.25, 0.0, 1.0) * (1.0 - bone)
    return volume, soft, bone


def trilinear(volume: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray, fov_cm: float) -> np.ndarray:
    """Sample a (z, y, x) volume at physical coordinates, returning zero outside."""
    nz, ny, nx = volume.shape
    ix = (x / fov_cm + 0.5) * nx - 0.5
    iy = (y / fov_cm + 0.5) * ny - 0.5
    iz = (z / fov_cm + 0.5) * nz - 0.5
    x0, y0, z0 = np.floor(ix).astype(int), np.floor(iy).astype(int), np.floor(iz).astype(int)
    valid = (x0 >= 0) & (x0 + 1 < nx) & (y0 >= 0) & (y0 + 1 < ny) & (z0 >= 0) & (z0 + 1 < nz)
    answer = np.zeros(np.broadcast(x, y, z).shape, dtype=float)
    if not np.any(valid):
        return answer
    dx, dy, dz = ix[valid] - x0[valid], iy[valid] - y0[valid], iz[valid] - z0[valid]
    a, b, c = x0[valid], y0[valid], z0[valid]
    answer[valid] = (
        volume[c, b, a] * (1-dx) * (1-dy) * (1-dz) + volume[c, b, a+1] * dx * (1-dy) * (1-dz)
        + volume[c, b+1, a] * (1-dx) * dy * (1-dz) + volume[c, b+1, a+1] * dx * dy * (1-dz)
        + volume[c+1, b, a] * (1-dx) * (1-dy) * dz + volume[c+1, b, a+1] * dx * (1-dy) * dz
        + volume[c+1, b+1, a] * (1-dx) * dy * dz + volume[c+1, b+1, a+1] * dx * dy * dz
    )
    return answer


def geometry(beta: float, u: np.ndarray, v: np.ndarray, dso: float, dsd: float) -> tuple[np.ndarray, np.ndarray]:
    source = np.array([dso * np.cos(beta), dso * np.sin(beta), 0.0])
    normal = np.array([-np.cos(beta), -np.sin(beta), 0.0])
    u_hat = np.array([-np.sin(beta), np.cos(beta), 0.0])
    center = source + dsd * normal
    detector = center + u[..., None] * u_hat + v[..., None] * np.array([0.0, 0.0, 1.0])
    return source, detector


def project_materials(soft: np.ndarray, bone: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ray march two material maps; return beta, u, v, soft and bone line integrals."""
    nu, nv = args.detector_u, args.detector_v
    pitch = args.detector_spacing_cm
    u = (np.arange(nu) - (nu - 1) / 2) * pitch
    v = (np.arange(nv) - (nv - 1) / 2) * pitch
    uu, vv = np.meshgrid(u, v, indexing="xy")
    betas = np.linspace(0.0, 2 * np.pi, args.n_views, endpoint=False)
    step = args.ray_step_cm or args.fov_cm / (2 * max(soft.shape))
    # Only the segment that can intersect the cubic FOV needs sampling.  Keeping
    # this bounded is important: most of a source-to-detector ray is in air.
    half_diagonal = 0.5 * args.fov_cm * np.sqrt(3.0)
    start = max(0.0, args.dso_cm - half_diagonal)
    stop = min(args.dsd_cm, args.dso_cm + half_diagonal)
    n_steps = int(np.ceil((stop - start) / step)) + 1
    distances = np.linspace(start, stop, n_steps)
    ds = distances[1] - distances[0]
    line_soft = np.empty((args.n_views, nv, nu), dtype=np.float32)
    line_bone = np.empty_like(line_soft)
    for i, beta in enumerate(betas):
        source, detector = geometry(beta, uu, vv, args.dso_cm, args.dsd_cm)
        direction = detector - source
        length = np.linalg.norm(direction, axis=-1)
        direction /= length[..., None]
        # Evaluate all samples for a view together.  The resulting (step, v, u)
        # block is modest for the default grid and avoids slow Python inner loops.
        points = source + distances[:, None, None, None] * direction[None, ...]
        acc_soft = trilinear(soft, points[..., 0], points[..., 1], points[..., 2], args.fov_cm).sum(axis=0)
        acc_bone = trilinear(bone, points[..., 0], points[..., 1], points[..., 2], args.fov_cm).sum(axis=0)
        # Each ray's actual spacing is ds because direction is normalized.
        line_soft[i] = acc_soft * ds
        line_bone[i] = acc_bone * ds
    return betas, u, v, line_soft, line_bone


def gaussian_blur2d(images: np.ndarray, sigma: float) -> np.ndarray:
    """FFT Gaussian blur of every detector image, no SciPy dependency."""
    if sigma <= 0:
        return images.copy()
    nv, nu = images.shape[-2:]
    fy = np.fft.fftfreq(nv)[:, None]
    fx = np.fft.rfftfreq(nu)[None, :]
    kernel = np.exp(-2.0 * np.pi**2 * sigma**2 * (fx**2 + fy**2))
    return np.fft.irfft2(np.fft.rfft2(images, axes=(-2, -1)) * kernel, s=(nv, nu), axes=(-2, -1))


def simulate_counts(line_soft: np.ndarray, line_bone: np.ndarray, args: argparse.Namespace, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if args.monoenergetic:
        primary = args.photons * np.exp(-(0.20 * line_soft + 0.50 * line_bone))
    else:
        # Simple 3-bin spectrum: lower energy is attenuated more strongly, especially in bone.
        weights = np.array([0.28, 0.48, 0.24])
        soft_mu = np.array([0.255, 0.200, 0.165])
        bone_mu = np.array([0.760, 0.500, 0.360])
        primary = sum(w * np.exp(-(ms * line_soft + mb * line_bone)) for w, ms, mb in zip(weights, soft_mu, bone_mu))
        primary *= args.photons
    scatter = np.zeros_like(primary)
    if not args.no_scatter and args.scatter_strength > 0:
        scatter = args.scatter_strength * gaussian_blur2d(args.photons - primary, args.scatter_sigma_px)
        scatter = np.maximum(scatter, 0.0)
    expected = primary + scatter + args.dark_counts
    measured = rng.poisson(expected).astype(float) if args.noise else expected
    return primary, scatter, expected, measured


def ramp_filter(projections: np.ndarray, du: float) -> np.ndarray:
    """Ramp-filter detector rows along u using physical detector spacing."""
    nu = projections.shape[-1]
    pad = 1 << int(np.ceil(np.log2(2 * nu)))
    freq = np.fft.rfftfreq(pad, d=du)
    spectrum = np.fft.rfft(projections, n=pad, axis=-1)
    return np.fft.irfft(spectrum * np.abs(freq), n=pad, axis=-1)[..., :nu]


def backproject_center(logproj: np.ndarray, betas: np.ndarray, u: np.ndarray, v: np.ndarray, args: argparse.Namespace, filtered: bool) -> np.ndarray:
    """FDK-style central axial slice; filtered=False gives unfiltered BP."""
    n = logproj.shape[-1]  # recon square side uses detector columns for a useful default
    axis = centered_axis(n, args.fov_cm)
    x, y = np.meshgrid(axis, axis, indexing="xy")
    uu, vv = np.meshgrid(u, v, indexing="xy")
    # Cone-angle weighting before filtering; retain it for unfiltered BP too.
    weighted = logproj * args.dsd_cm / np.sqrt(args.dsd_cm**2 + uu[None]**2 + vv[None]**2)
    views = ramp_filter(weighted, args.detector_spacing_cm) if filtered else weighted
    recon = np.zeros_like(x, dtype=float)
    dbeta = 2 * np.pi / len(betas)
    for beta, projection in zip(betas, views):
        source_x, source_y = args.dso_cm * np.cos(beta), args.dso_cm * np.sin(beta)
        normal_x, normal_y = -np.cos(beta), -np.sin(beta)
        uh_x, uh_y = -np.sin(beta), np.cos(beta)
        rx, ry = x - source_x, y - source_y
        denom = rx * normal_x + ry * normal_y
        valid = denom > 1e-9
        scale = args.dsd_cm / np.where(valid, denom, 1.0)
        det_u = scale * (rx * uh_x + ry * uh_y)
        det_v = np.zeros_like(det_u)
        col = (det_u - u[0]) / (u[1] - u[0])
        row = (det_v - v[0]) / (v[1] - v[0])
        c0, r0 = np.floor(col).astype(int), np.floor(row).astype(int)
        ok = valid & (c0 >= 0) & (c0 + 1 < len(u)) & (r0 >= 0) & (r0 + 1 < len(v))
        values = np.zeros_like(x)
        dc, dr = col[ok] - c0[ok], row[ok] - r0[ok]
        values[ok] = ((1-dc) * (1-dr) * projection[r0[ok], c0[ok]] + dc * (1-dr) * projection[r0[ok], c0[ok]+1]
                      + (1-dc) * dr * projection[r0[ok]+1, c0[ok]] + dc * dr * projection[r0[ok]+1, c0[ok]+1])
        recon += values * (args.dsd_cm / np.where(valid, denom, 1.0))**2
    return recon * dbeta


def save_figures(mu: np.ndarray, primary: np.ndarray, scatter: np.ndarray, total: np.ndarray, logproj: np.ndarray, unfiltered: np.ndarray, fbp: np.ndarray, u: np.ndarray, v: np.ndarray, betas: np.ndarray, args: argparse.Namespace) -> None:
    args.save_dir.mkdir(parents=True, exist_ok=True)
    mid_z, mid_v, mid_view = mu.shape[0] // 2, len(v) // 2, 0
    extent = [-args.fov_cm/2, args.fov_cm/2, -args.fov_cm/2, args.fov_cm/2]
    sino_extent = [u[0], u[-1], np.degrees(betas[0]), np.degrees(betas[-1])]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    items = ((mu[mid_z], "Initial phantom attenuation", "gray", "1/cm"),
             (logproj[:, mid_v], "Central-row sinogram", "viridis", "line integral"),
             (unfiltered, "Unfiltered backprojection", "magma", "relative value"),
             (fbp, "Filtered backprojection (FDK-style)", "gray", "1/cm (relative scale)"))
    for ax, (data, title, cmap, label) in zip(axes.flat, items):
        image = ax.imshow(data, origin="lower", cmap=cmap, aspect="auto" if "sinogram" in title else "equal", extent=sino_extent if "sinogram" in title else extent)
        ax.set_title(title)
        ax.set_xlabel("Detector u (cm)" if "sinogram" in title else "x (cm)")
        ax.set_ylabel("View angle (degrees)" if "sinogram" in title else "y (cm)")
        fig.colorbar(image, ax=ax, shrink=0.82, label=label)
    fig.suptitle("Cone-beam CT reconstruction findings")
    fig.savefig(args.save_dir / "cbct_reconstruction_summary.png", dpi=180)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    for ax, data, title in zip(axes, (primary[mid_view], scatter[mid_view], total[mid_view]), ("Primary counts", "Scatter counts", "Total detector counts")):
        image = ax.imshow(data, origin="lower", cmap="viridis", aspect="auto", extent=[u[0], u[-1], v[0], v[-1]])
        ax.set(title=title, xlabel="Detector u (cm)", ylabel="Detector v (cm)")
        fig.colorbar(image, ax=ax, shrink=0.82, label="expected photons")
    fig.suptitle("Detector data at view 0 degrees")
    fig.savefig(args.save_dir / "cbct_detector_components.png", dpi=180)
    plt.close("all")


def main() -> None:
    args = parse_args()
    if min(args.volume_size, args.n_views, args.detector_u, args.detector_v) < 4:
        raise SystemExit("Volume, detector, and view dimensions must be at least 4.")
    if args.dsd_cm <= args.dso_cm or args.fov_cm <= 0 or args.photons <= 0:
        raise SystemExit("Require positive FOV/photons and DSD > DSO.")
    if args.phantom_file:
        mu, soft, bone = load_phantom(args.phantom_file, args.fov_cm)
        phantom_name = args.phantom_file.name
    else:
        mu, soft, bone = make_builtin_phantom(args.phantom, args.volume_size, args.fov_cm)
        phantom_name = args.phantom
    rng = np.random.default_rng(args.seed)
    print("Projecting material volumes...")
    betas, u, v, line_soft, line_bone = project_materials(soft, bone, args)
    primary, scatter, total, measured = simulate_counts(line_soft, line_bone, args, rng)
    # Conventional monoenergetic log correction is intentionally imperfect with beam hardening/scatter.
    logproj = -np.log((measured + 1e-6) / args.photons)
    print("Reconstructing central slice...")
    unfiltered = backproject_center(logproj, betas, u, v, args, filtered=False)
    fbp = backproject_center(logproj, betas, u, v, args, filtered=True)
    args.save_dir.mkdir(parents=True, exist_ok=True)
    np.save(args.save_dir / "line_integrals.npy", logproj)
    np.save(args.save_dir / "reconstruction_unfiltered.npy", unfiltered)
    np.save(args.save_dir / "reconstruction_fbp.npy", fbp)
    save_figures(mu, primary, scatter, total, logproj, unfiltered, fbp, u, v, betas, args)
    print(f"CBCT simulation complete: {phantom_name}")
    print(f"  Projection shape (views, v, u): {logproj.shape}")
    print(f"  Geometry: DSO={args.dso_cm:g} cm, DSD={args.dsd_cm:g} cm, magnification={args.dsd_cm/args.dso_cm:.3f}")
    print(f"  Output directory: {args.save_dir.resolve()}")
    if not args.no_show:
        # The reconstruction summary was just saved; reopen it from the in-memory figure by rerunning a compact preview.
        image = plt.imread(args.save_dir / "cbct_reconstruction_summary.png")
        plt.figure(figsize=(12, 10)); plt.imshow(image); plt.axis("off"); plt.show()


if __name__ == "__main__":
    main()
