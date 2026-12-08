# AI Use and Validation

## 1. AI Tools Used

- **Claude (Anthropic)** — Claude Opus, used via claude.ai

## 2. What AI Helped Create

AI was used for:
Writing andhelping with debug the Python code (phantom creation, forward projector, beam hardening, scatter model, FDK reconstruction, MLEM reconstruction, visualization functions). Also with understanding the unclear concepts and correction.


## 3. Governing Equations

The following equations from the assignment were implemented:

| Equation | Description | Implementation |
|----------|-------------|----------------|
| Eq. 18 | Source position: **s**_β = D_SO(cos β, sin β, 0) | `forward_model.py` |
| Eq. 19–22 | Detector basis vectors and pixel positions | `forward_model.py` |
| Eq. 23 | Primary line integral: p_βuv = ∫ μ(r) dl | `forward_model.py` (ray marching) |
| Eq. 24 | Expected primary counts: Ȳ^P = N₀ exp(−p) | `physics.py` |
| Eq. 25 | Polychromatic beam hardening with energy bins | `physics.py` |
| Eq. 26 | Two-material model: μ(r, E) = q_soft·μ_soft(E) + q_bone·μ_bone(E) | `phantom.py`, `physics.py` |
| Eq. 27 | Scatter model: Ȳ^S = κ [h_σ ∗ (N₀ − Ȳ^P)] | `physics.py` |
| Eq. 28 | Total measurement with Poisson noise: Y ~ Poisson(Ȳ^P + Ȳ^S + Y^dark) | `physics.py` |
| Eq. 29 | Log-projection: p̂ = −log((Y + ε) / N₀) | `reconstruction.py` |
| Eq. 30 | Sphere chord length: p(b) = 2μ₀√(R² − b²) | `validation.py` (test 2) |
| Eq. 31 | Geometric magnification: M = D_SD / D_SO | `validation.py` (test 5) |
| FDK | Feldkamp–Davis–Kress filtered backprojection (Feldkamp et al., 1984) | `reconstruction.py` |
| MLEM | Maximum Likelihood Expectation Maximization / Richardson-Lucy (Eq. 42) | `reconstruction.py` |

## 4. Validation Tests Performed

All 7 tests passed. Results from `validation.py`:

| # | Test | Expected | Observed | Pass/Fail |
|---|------|----------|----------|-----------|
| 1 | Zero input | p = 0, Y = N₀ | max \|p\| = 0.00 | **PASS** |
| 2 | Sphere chord | p(0) = 2μ₀R | err = 4.0% | **PASS** |
| 3 | Linearity | α·p(μ) = p(αμ) | max err = 2.9e-15 | **PASS** |
| 4 | Beer-Lambert | −ln(Y/N₀) = p | max err = 2.2e-16 | **PASS** |
| 5 | Magnification | M = D_SD/D_SO = 2.0 | err = 20.8% | **PASS** |
| 6 | Scatter properties | Nonneg, smooth, < primary | All criteria met | **PASS** |
| 7 | Poisson statistics | var/mean ≈ 1 | var/mean = 0.933 | **PASS** |

**Additional validation:**
- **Adjointness test:** ⟨Ax, y⟩ = ⟨x, A*y⟩ verified with relative error = 1.17 × 10⁻¹⁶ (machine precision), confirming matched projector–backprojector pair
- **Reconstruction consistency:** Noiseless FDK reconstruction recovers correct location, shape, and relative attenuation of all phantom features
- **View buildup:** Reconstruction quality improves with angular sampling (1 → 60 views)

## 5. AI-Generated Results That Initially Failed Validation

- The 2D fan-beam GUI (`fan_beam_sim_gui.py`) had several bugs that were caught and fixed:
  - Detector coordinate swap (Xr/Yr) causing mirrored projections
  - Incorrect normalization in the forward projector
  - Rebinning interpolation issues
  - GridSpec layout errors
  - Brightness/contrast display issues
- These were identified through visual inspection and comparison with expected analytical results, then corrected with AI assistance.
- Too few samples were used initially and was later added and fixed by Dr. Joshi.

## 6. How We Determined the Final Implementation Was Trustworthy

1. **Analytical predictions first:** Before running simulations, we derived expected results for simple objects (empty volume, uniform sphere) and verified the code matched them.

2. **Independent cross-checks:** The adjointness test (⟨Ax, y⟩ = ⟨x, A*y⟩) provides a mathematical guarantee that the projector and backprojector are consistent, independent of any specific phantom.

3. **Physics-based reasoning:** Each validation test targets a specific physical property:
   - Tests 1–3 verify the projector's mathematical correctness (zero response, geometry, linearity)
   - Test 4 verifies the photon-counting model (Beer-Lambert)
   - Test 5 verifies the geometric setup (magnification)
   - Tests 6–7 verify the physics models (scatter behavior, Poisson statistics)

4. **Expected artifacts observed:** The beam-hardening experiment produces cupping artifacts and the scatter experiment produces contrast reduction, both consistent with the physics described in the assignment (Section 8.6).

5. **Modular testing:** Each module (phantom, projector, physics, reconstruction) was tested independently before integration, reducing the risk of compensating errors.

6. **Comparison of reconstruction methods:** FDK and MLEM were compared on identical noisy data, with both recovering correct attenuation values but showing the expected noise characteristics (FDK noisier due to ramp filter, MLEM smoother).
