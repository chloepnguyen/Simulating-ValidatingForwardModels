# Cone-Beam CT (CBCT) Simulation and Validation

A complete 3D cone-beam computed tomography simulation pipeline covering phantom creation, forward projection, physics modeling (polychromatic beam hardening and scatter), Poisson noise, and FDK reconstruction.

## Requirements

- Python 3.8+
- NumPy
- Matplotlib
- SciPy
- Pydicom

Install dependencies:
```bash
pip install numpy matplotlib scipy pydicom
```

## Project Structure

### Executable Scripts

| Script | Description | Output Folder |
|--------|-------------|---------------|
| `main.py` | Full end-to-end CBCT pipeline: phantom, projection, noise, beam hardening, reconstruction, visualization | `main/` |
| `CBCTSimulation.py` | Standalone compact CBCT simulation with CLI arguments | `CBCTSimulation/` |
| `reconstruction_walkthrough.py` | Teaching script: unfiltered vs FDK, view buildup, FDK vs MLEM comparison | `reconstruction_walkthrough/` |
| `simulator.py` | Interactive console for parameter studies | `simulator/` |
| `validation.py` | Runs 7 validation tests (console output) | _(console only)_ |
| `fan_beam_sim_gui.py` | 2D fan-beam CT GUI (separate from 3D CBCT assignment) | _(GUI window)_ |

### Library Modules

| Module | Purpose |
|--------|---------|
| `phantom.py` | 3D phantom creation with multi-material support |
| `forward_model.py` | Ray-driven cone-beam projector and backprojector |
| `physics.py` | Polychromatic beam hardening, scatter model, Poisson noise |
| `reconstruction.py` | FDK filtered backprojection and MLEM iterative reconstruction |
| `visualizations.py` | Plotting utilities for slices, geometry, projections, GIFs |

## How to Run

### 1. Full Pipeline
```bash
python main.py
```
Generates all figures (PNGs and GIFs) in the `main/` subfolder: orthogonal slices, beam hardening curve, geometry diagram, projection data, noise comparison, and animated scans.

### 2. Standalone CBCT Simulation
```bash
python CBCTSimulation.py
```
Runs a compact simulation with default parameters. Use `--help` for CLI options:
```bash
python CBCTSimulation.py --help
python CBCTSimulation.py --n-voxels 128 --n-views 120 --save-dir my_output/
```

### 3. Reconstruction Walkthrough
```bash
python reconstruction_walkthrough.py
```
Produces educational figures comparing unfiltered backprojection vs FDK, view buildup from 1 to 60 views, and FDK vs MLEM on noisy data.

### 4. Validation Tests
```bash
python validation.py
```
Runs 7 tests and prints PASS/FAIL to console:
1. Zero input (empty volume → zero projection)
2. Sphere chord length (analytical vs computed)
3. Linearity (scaling attenuation scales projections)
4. Beer-Lambert law (exponential relationship)
5. Geometric magnification (M = D_SD / D_SO)
6. Scatter properties (nonnegative, smooth, < primary)
7. Poisson statistics (variance/mean ≈ 1)

### 5. Interactive Simulator for 3D Cone-beam
```bash
python simulator.py
```
Console-based interactive mode for experimenting with scanner parameters.

### 6. 2D Fan-Beam GUI (Separate)
```bash
python fan_beam_sim_gui.py
```
Opens a tkinter GUI for 2D fan-beam CT simulation. This is separate from the 3D CBCT assignment.

**Setup:** Place the DICOM slice at `./data/2602` relative to the script. If the file is not found, the GUI falls back to the Shepp-Logan phantom.

**Phantom selector:** The GUI includes a dropdown to choose the input image:
- **Real CT (Chest 2602)** — actual patient DICOM slice
- **Shepp-Logan** — classic 10-ellipse CT test phantom
- **Circle** — uniform disk for validating uniformity / ring artefacts
- **Multi-Circle** — 5 inserts (bone, water, fat, soft tissue) for contrast validation

**Reconstruction methods:** Rebinned FBP, Direct Fan-Beam FBP, MLEM, OSEM

## Simulation Parameters (Defaults)

| Parameter | Value |
|-----------|-------|
| Volume size | 64 × 64 × 64 voxels |
| Field of view | 3.2 cm |
| Source-to-isocenter (D_SO) | 50 cm |
| Source-to-detector (D_SD) | 100 cm |
| Magnification | 2.0 |
| Detector size | 64 × 64 pixels |
| Detector pitch | 0.10 cm |
| Number of views | 60 (over 360°) |
| Photon count (N₀) | 100,000 |
| Energy bins | 5 (40–120 keV) |
| Materials | Soft tissue, bone |
