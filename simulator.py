"""
simulator.py  —  Interactive CBCT "machine console".

This is a *what-if* tool on top of the validated pipeline.  It lets you
change scanner settings one at a time and watch how the **received signal**
(photon counts / projections) and the **reconstructed image** respond.
This is exactly the §4.4 "controlled realism" experiment of the
assignment: vary one parameter while holding the rest fixed.

Interactive flow
----------------
  1. The current settings (defaults on first run) are printed.
  2. You are asked whether you want to change anything.
  3. If yes, you enter a list of settings to change (numbers or names).
  4. You are prompted for a new value for each one.
  5. The simulation runs and a comparison figure + metrics are produced.
  6. You may run again (settings persist, so you can tweak iteratively).

Run with:   python3 simulator.py
Headless / scripted test:   CBCT_SHOW=0 python3 simulator.py < answers.txt
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
# Use a non-interactive backend when no display is wanted (headless/testing).
SHOW = os.environ.get('CBCT_SHOW', '1') != '0'
if not SHOW:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt

from phantom import (create_phantom, uniform_sphere, mu_at_energy,
                     DEFAULT_ENERGIES, DEFAULT_WEIGHTS, MU_SOFT)
from forward_model import (make_geometry, forward_project, ideal_counts,
                           forward_project_poly)
from reconstruction import fdk_reconstruct
from physics import (scatter_estimate, total_expected_counts,
                     simulate_noisy_counts, log_projection)


# ═══════════════════════════════════════════════════════════════════════
#  Adjustable settings  (key -> metadata)
# ═══════════════════════════════════════════════════════════════════════
#
#  Each entry:  (default, type, group, help text)
#  type is one of: 'int', 'float', 'bool', 'choice', 'list'
#
PARAMS = [
    # key            default               type      group        help
    ("phantom_type", "phantom",            "choice", "Phantom",   "phantom | sphere"),
    ("N_vox",        48,                   "int",    "Phantom",   "voxels per side of the object volume"),
    ("voxel_size",   0.05,                 "float",  "Phantom",   "object voxel size [cm]"),

    ("D_SO",         50.0,                 "float",  "Geometry",  "source-to-isocentre distance [cm]"),
    ("D_SD",         100.0,                "float",  "Geometry",  "source-to-detector distance [cm]"),
    ("n_angles",     60,                   "int",    "Geometry",  "number of projection views over 360 deg"),

    ("det_nu",       64,                   "int",    "Detector",  "detector columns (u)"),
    ("det_nv",       64,                   "int",    "Detector",  "detector rows (v)"),
    ("det_pitch",    0.10,                 "float",  "Detector",  "detector pixel size [cm]"),

    ("N0",           1e5,                  "float",  "Dose/Noise","incident photons per pixel (dose)"),
    ("add_noise",    True,                 "bool",   "Dose/Noise","apply Poisson counting noise"),
    ("dark",         10.0,                 "float",  "Dose/Noise","dark-current counts Y_dark"),
    ("seed",         42,                   "int",    "Dose/Noise","random seed for the noise"),

    ("use_scatter",  True,                 "bool",   "Scatter",   "include the scatter component"),
    ("kappa",        0.02,                 "float",  "Scatter",   "scatter-to-primary strength kappa"),
    ("sigma_px",     5.0,                  "float",  "Scatter",   "scatter Gaussian kernel width [px]"),

    ("use_poly",     True,                 "bool",   "Spectrum",  "polychromatic beam (beam hardening) on/off"),
    ("energies",     list(DEFAULT_ENERGIES),"list",  "Spectrum",  "energy bins [keV], comma-separated"),
    ("weights",      list(DEFAULT_WEIGHTS), "list",  "Spectrum",  "spectral weights (auto-normalised)"),

    ("recon_N",      48,                   "int",    "Recon",     "reconstruction voxels per side"),
    ("recon_voxel",  0.05,                 "float",  "Recon",     "reconstruction voxel size [cm]"),
]

PARAM_BY_KEY = {p[0]: p for p in PARAMS}
DEFAULTS = {p[0]: p[1] for p in PARAMS}


# ═══════════════════════════════════════════════════════════════════════
#  Input helpers
# ═══════════════════════════════════════════════════════════════════════

def _ask(prompt):
    """Read one line; return '' on EOF so scripted/headless runs don't crash."""
    try:
        return input(prompt).strip()
    except EOFError:
        print("")
        return ""


def _is_yes(s):
    return s.lower() in ("y", "yes", "1", "true", "t")


def _fmt(v):
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, list):
        return "[" + ", ".join(f"{x:g}" for x in v) + "]"
    return str(v)


def _cast(key, raw):
    """Cast a raw string to the correct type for *key*. Raises ValueError."""
    meta = PARAM_BY_KEY[key]
    t = meta[2]
    if t == "int":
        return int(float(raw))
    if t == "float":
        return float(raw)
    if t == "bool":
        return _is_yes(raw)
    if t == "choice":
        choices = [c.strip() for c in meta[4].split("|")]
        if raw not in choices:
            raise ValueError(f"must be one of {choices}")
        return raw
    if t == "list":
        vals = [float(x) for x in raw.replace(",", " ").split()]
        if not vals:
            raise ValueError("enter at least one number")
        return vals
    return raw


# ═══════════════════════════════════════════════════════════════════════
#  Display the current settings
# ═══════════════════════════════════════════════════════════════════════

def print_settings(s):
    print("\n" + "=" * 68)
    print("  CURRENT SCANNER SETTINGS")
    print("=" * 68)
    last_group = None
    for i, (key, *_rest) in enumerate(PARAMS):
        group = PARAM_BY_KEY[key][3]
        if group != last_group:
            print(f"\n  [{group}]")
            last_group = group
        help_txt = PARAM_BY_KEY[key][4]
        print(f"    {i:>2}. {key:<13} = {_fmt(s[key]):<22}  ({help_txt})")
    print("=" * 68)


def edit_settings(s):
    """Implement the change flow: list which to change, then prompt each."""
    if not _is_yes(_ask("\nChange any settings? (y/n): ")):
        return s

    print("\nEnter the settings to change — their NUMBERS or NAMES, "
          "comma-separated.")
    print("  e.g.  9, 13, use_poly      (blank = change nothing)")
    raw = _ask("Settings to change: ")
    if not raw:
        return s

    tokens = [t.strip() for t in raw.replace(",", " ").split()]
    keys = []
    for tok in tokens:
        if tok.isdigit():
            idx = int(tok)
            if 0 <= idx < len(PARAMS):
                keys.append(PARAMS[idx][0])
            else:
                print(f"  (ignoring out-of-range index {idx})")
        elif tok in PARAM_BY_KEY:
            keys.append(tok)
        else:
            print(f"  (ignoring unknown setting '{tok}')")

    for key in keys:
        meta = PARAM_BY_KEY[key]
        while True:
            raw_val = _ask(f"  {key} [{_fmt(s[key])}] "
                           f"-> new value ({meta[4]}): ")
            if raw_val == "":
                break  # keep current
            try:
                s[key] = _cast(key, raw_val)
                print(f"    set {key} = {_fmt(s[key])}")
                break
            except ValueError as e:
                print(f"    invalid: {e}. Try again or press Enter to keep.")
    return s


# ═══════════════════════════════════════════════════════════════════════
#  Run one simulation with the given settings
# ═══════════════════════════════════════════════════════════════════════

def run_simulation(s):
    """Execute object -> forward model -> data -> reconstruction."""
    # ── 1. object ─────────────────────────────────────────────────
    if s["phantom_type"] == "sphere":
        mu, coords = uniform_sphere(s["N_vox"], s["voxel_size"],
                                    radius=0.8, mu0=0.20)
        q_soft = np.where(mu > 0, 1.0, 0.0)
        q_bone = np.zeros_like(mu)
    else:
        mu, q_soft, q_bone, coords = create_phantom(s["N_vox"],
                                                     s["voxel_size"])

    # ── 2. geometry ───────────────────────────────────────────────
    geo = make_geometry(s["D_SO"], s["D_SD"], s["n_angles"],
                        s["det_nu"], s["det_nv"], s["det_pitch"])

    # ── 3. forward model: primary counts ──────────────────────────
    if s["use_poly"]:
        energies = np.asarray(s["energies"], dtype=float)
        weights = np.asarray(s["weights"], dtype=float)
        weights = weights / weights.sum()
        if len(energies) != len(weights):
            raise ValueError("energies and weights must have equal length")
        mu_E = mu_at_energy(q_soft, q_bone, energies)
        primary, _ = forward_project_poly(mu_E, coords, geo, weights, s["N0"])
        # equivalent line integral for display
        proj_line = -np.log(np.clip(primary, 1e-9, None) / s["N0"])
    else:
        proj_line = forward_project(mu, coords, geo)
        primary = ideal_counts(proj_line, s["N0"])

    # ── 4. scatter ────────────────────────────────────────────────
    if s["use_scatter"]:
        scatter = scatter_estimate(primary, s["N0"], s["kappa"], s["sigma_px"])
    else:
        scatter = np.zeros_like(primary)

    expected = total_expected_counts(primary, scatter, s["dark"])

    # ── 5. noise ──────────────────────────────────────────────────
    if s["add_noise"]:
        rng = np.random.default_rng(int(s["seed"]))
        counts = simulate_noisy_counts(expected, rng)
    else:
        counts = expected.copy()

    # ── 6. log projection + FDK reconstruction ────────────────────
    logp = log_projection(counts, s["N0"], eps=1.0)
    recon, rcoords = fdk_reconstruct(logp, geo, s["recon_N"], s["recon_voxel"])

    # ── metrics ───────────────────────────────────────────────────
    spr = scatter.sum() / max(primary.sum(), 1e-9)   # scatter-to-primary
    metrics = dict(
        counts_min=float(counts.min()),
        counts_max=float(counts.max()),
        p_max=float(proj_line.max()),
        recon_min=float(recon.min()),
        recon_max=float(recon.max()),
        spr=float(spr),
    )
    return dict(mu=mu, coords=coords, geo=geo, primary=primary,
                scatter=scatter, counts=counts, proj_line=proj_line,
                recon=recon, rcoords=rcoords, metrics=metrics)


# ═══════════════════════════════════════════════════════════════════════
#  Figure + printed report
# ═══════════════════════════════════════════════════════════════════════

def show_result(res, s, run_id, baseline=None):
    m = res["metrics"]
    print("\n  ── signal & reconstruction summary ───────────────────")
    print(f"     received counts range : [{m['counts_min']:.0f}, "
          f"{m['counts_max']:.0f}]")
    print(f"     max line integral p   : {m['p_max']:.3f}")
    print(f"     reconstructed mu range: [{m['recon_min']:.3f}, "
          f"{m['recon_max']:.3f}] cm^-1")
    print(f"     scatter-to-primary    : {m['spr']*100:.1f} %")
    if baseline is not None:
        bm = baseline["metrics"]
        d_cmax = m["counts_max"] - bm["counts_max"]
        d_rmax = m["recon_max"] - bm["recon_max"]
        print(f"     vs baseline: dCountsMax={d_cmax:+.0f}  "
              f"dReconMax={d_rmax:+.3f}")

    mid = res["mu"].shape[2] // 2
    rmid = res["recon"].shape[2] // 2
    nv = res["primary"].shape[1]
    view = 0

    fig, ax = plt.subplots(2, 3, figsize=(14, 8))

    im = ax[0, 0].imshow(res["mu"][:, :, mid].T, cmap="gray", origin="lower")
    ax[0, 0].set_title("Object (central slice)")
    fig.colorbar(im, ax=ax[0, 0], shrink=0.7)

    im = ax[0, 1].imshow(res["primary"][view], cmap="gray_r")
    ax[0, 1].set_title("Primary counts (view 0)")
    fig.colorbar(im, ax=ax[0, 1], shrink=0.7)

    im = ax[0, 2].imshow(res["counts"][view], cmap="gray_r")
    ax[0, 2].set_title("Received counts: primary+scatter+noise")
    fig.colorbar(im, ax=ax[0, 2], shrink=0.7)

    sino = res["proj_line"][:, nv // 2, :]
    im = ax[1, 0].imshow(sino, aspect="auto", cmap="hot")
    ax[1, 0].set_title("Sinogram (central row)")
    fig.colorbar(im, ax=ax[1, 0], shrink=0.7)

    im = ax[1, 1].imshow(res["recon"][:, :, rmid].T, cmap="gray",
                         origin="lower")
    ax[1, 1].set_title("FDK reconstruction (central slice)")
    fig.colorbar(im, ax=ax[1, 1], shrink=0.7)

    # difference vs baseline recon, if shapes match
    if (baseline is not None and
            baseline["recon"].shape == res["recon"].shape):
        diff = res["recon"][:, :, rmid].T - baseline["recon"][:, :, rmid].T
        im = ax[1, 2].imshow(diff, cmap="seismic", origin="lower",
                             vmin=-abs(diff).max() or -1,
                             vmax=abs(diff).max() or 1)
        ax[1, 2].set_title("Recon − baseline (difference)")
        fig.colorbar(im, ax=ax[1, 2], shrink=0.7)
    else:
        # otherwise show a central reconstruction profile
        prof = res["recon"][:, rmid, rmid]
        ax[1, 2].plot(prof, "b-")
        ax[1, 2].set_title("Recon central profile")
        ax[1, 2].set_xlabel("voxel")
        ax[1, 2].grid(True, alpha=0.3)

    tag = (f"poly={s['use_poly']}  scatter={s['use_scatter']}  "
           f"noise={s['add_noise']}  N0={s['N0']:g}  "
           f"views={s['n_angles']}  M={s['D_SD']/s['D_SO']:.2f}")
    fig.suptitle(f"CBCT run #{run_id}   [{tag}]", fontsize=12)
    fig.tight_layout()

    sim_outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "simulator")
    os.makedirs(sim_outdir, exist_ok=True)
    out = os.path.join(sim_outdir, f"sim_run_{run_id:02d}.png")
    fig.savefig(out, dpi=140)
    print(f"\n     figure saved -> {out}")
    if SHOW:
        plt.show()
    else:
        plt.close(fig)
    return out


# ═══════════════════════════════════════════════════════════════════════
#  Main interactive loop
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("#" * 68)
    print("#  Interactive 3-D Cone-Beam CT Simulator".ljust(67) + "#")
    print("#  Change scanner settings and see how the signal and the".ljust(67) + "#")
    print("#  reconstructed image respond (hold-all-else-fixed study).".ljust(67) + "#")
    print("#" * 68)

    settings = dict(DEFAULTS)
    baseline = None
    run_id = 1

    while True:
        print_settings(settings)
        settings = edit_settings(settings)

        print(f"\nRunning simulation #{run_id} ...")
        try:
            res = run_simulation(settings)
        except Exception as e:
            print(f"  !! simulation failed: {e}")
            if not _is_yes(_ask("Try again? (y/n): ")):
                break
            continue

        show_result(res, settings, run_id, baseline)

        if baseline is None:
            baseline = res   # first run becomes the reference
            print("     (this run is now the BASELINE for difference images)")

        run_id += 1
        if not _is_yes(_ask("\nRun again with different settings? (y/n): ")):
            print("\nDone. Figures in simulator/: sim_run_01.png, sim_run_02.png, ...")
            break


if __name__ == "__main__":
    main()