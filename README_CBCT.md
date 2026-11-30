# CBCT simulation

`CBCTSimulation.py` is a configurable educational cone-beam CT simulation. It
implements a circular source trajectory, flat-panel detector, tri-linear
ray-marched material projector, optional polychromatic spectrum, detector-domain
scatter, optional Poisson counts, unfiltered backprojection, and a central-slice
FDK-style filtered backprojection.

## Run

Activate the existing environment, then run:

```powershell
.\.venv\Scripts\python.exe .\CBCTSimulation.py --noise --save-dir cbct_results
```

The result folder contains:

- `cbct_reconstruction_summary.png` - initial phantom, central-row sinogram,
  unfiltered backprojection, and filtered backprojection.
- `cbct_detector_components.png` - primary, scatter-only, and total detector
  count images for the first view.
- `line_integrals.npy`, `reconstruction_unfiltered.npy`, and
  `reconstruction_fbp.npy` - numerical outputs for additional analysis.

## Useful settings

```powershell
# Analytic-style uniform sphere, ideal monoenergetic data
.\.venv\Scripts\python.exe .\CBCTSimulation.py --phantom sphere --monoenergetic --no-scatter --no-show

# Finer acquisition with counting noise
.\.venv\Scripts\python.exe .\CBCTSimulation.py --n-views 180 --volume-size 64 --noise --photons 100000

# Tune scatter and detector sampling
.\.venv\Scripts\python.exe .\CBCTSimulation.py --scatter-strength 0.20 --scatter-sigma-px 10 --detector-u 128 --detector-v 80
```

## Custom phantom input

Pass a nonnegative NumPy array with shape `(z, y, x)` and values in `1/cm`:

```powershell
.\.venv\Scripts\python.exe .\CBCTSimulation.py --phantom-file .\my_phantom.npy --fov-cm 20 --noise
```

The program uses a conservative attenuation-based soft-tissue/bone split for
the polychromatic experiment. Use `--monoenergetic` for a direct attenuation
volume experiment without that material approximation.

## Modeling notes

The log correction deliberately assumes a monoenergetic primary signal, so
beam hardening and scatter create visible bias in the reconstruction. The
reconstruction is a central axial slice and uses an FDK-style approximation;
its values should be interpreted as relative scale for the default artifact
simulation rather than clinical quantitative CT values.
