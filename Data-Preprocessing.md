# Data Cleaning and Preprocessing
## Preprocessing Pipeline

The same preprocessing pipeline is applied to both SDSS and LAMOST. 
The goal is to bring both datasets onto a common footing with minimal 
survey-specific processing — only what is strictly necessary for the 
model to ingest both datasets.

Relevant scripts:
- `scripts/preprocess_sdss.py`
- `scripts/preprocess_lamost.py`

### Step 1 — Wavelength Masking

Each spectrum is trimmed to the wavelength range **4000–8500 Å**:
- Below 4000 Å: noisy blue edge, high calibration uncertainty
- Above 8500 Å: strong telluric absorption from atmospheric water vapour

Any spectrum with fewer than 3000 pixels remaining after masking is discarded.

### Step 2 — Spectral Resampling

Surviving spectra are resampled onto a uniform linear grid of 
**3800 pixels spanning 4000–8500 Å** using 
[SpectRes](https://spectres.readthedocs.io/en/latest/).

SpectRes computes the flux in each new pixel by integrating over the 
original spectrum weighted by the fractional overlap between old and new 
pixels — conserving flux rather than just interpolating between sample 
points. This is important at grid boundaries and in regions where the 
original pixel scale is coarser than the target grid.

### Step 3 — Flux Normalisation

Each resampled spectrum is divided by its flux value at a reference 
wavelength of **5550 Å** (green band, highest SNR for both surveys). 
This gives every spectrum a value of exactly 1.0 at the reference pixel.

Spectra where the flux at 5550 Å is zero or negative are discarded 
(fundamental calibration failure).

### Step 4 — Quality Filtering

Two quality cuts are applied after normalisation:

**Median flux filter** — any star whose median normalised flux exceeds 5.0 
is removed. A physically reasonable spectrum normalised at 5550 Å should 
have a median near 1.0.

**Pixel outlier filter** — any star containing even a single pixel outside 
the range **[-3.0, 10.0]** is removed. Extreme pixel values indicate cosmic 
ray hits or instrumental artifacts that survived the survey pipeline flagging.

### Step 5 — Label Normalisation

Atmospheric parameter labels are standardised to zero mean and unit variance 
using **SDSS training set statistics**:
$$y_{\text{norm}} = \frac{y - \mu_{\text{SDSS}}}{\sigma_{\text{SDSS}}}$$

The normalisation statistics are saved as `reg_mu.npy` and `reg_sigma.npy` 
and reused throughout all subsequent steps.

Crucially, **LAMOST labels are normalised using the same SDSS statistics** — 
not LAMOST-specific statistics. This places both surveys in the same label 
coordinate system so that predictions from the regression head are directly 
comparable across surveys.

---

## Output Files

After running the full preprocessing pipeline the following files are produced:

| File | Description |
|---|---|
| `data/sdss_final_ready.h5` | Raw parsed SDSS spectra |
| `data/lamost_combined.h5` | Raw parsed LAMOST spectra |
| `data/usable_data/sdss_resampled.h5` | Resampled and normalised SDSS spectra |
| `data/usable_data/lamost_resampled.h5` | Resampled and normalised LAMOST spectra |
| `src/models/reg_mu.npy` | SDSS label means (shape 3,) |
| `src/models/reg_sigma.npy` | SDSS label standard deviations (shape 3,) |

---

## Why Minimal Preprocessing?

Steps that would artificially reduce the difference between the two surveys 
— such as resolution matching, bad pixel masking, or continuum fitting — 
were deliberately avoided. If the model generalises to LAMOST despite 
minimal preprocessing, the result is more meaningful than if the two 
datasets had been extensively massaged to look similar before training. 
Whatever generalisation the model achieves is earned rather than engineered.