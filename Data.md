# Data

This page describes the two datasets used in this project, how they were 
collected, and the preprocessing pipeline applied to both before training.

---

## Datasets Overview

| Property | SDSS | LAMOST |
|---|---|---|
| Data Release | DR18 | DR11 v2.0 |
| Role | Training / Validation / Test | Zero-shot transfer target |
| Total Stars | 21,934 | 20,000 |
| Spectral Classes | O, B, A, F, G, K, M | A, F, G, K |
| Wavelength Range | 3745–9533 Å (mean) | 3700–9090 Å (mean) |
| Spectral Resolution | R ~ 2000 | R ~ 1800 |
| Label Source | SSPP (elodie) | LASP |
| Train / Val / Test | 12,971 / 5,404 / 3,242 | — |

---

## SDSS DR18

### Querying the Data

Stellar spectra were retrieved from SDSS DR18 using https://skyserver.sdss.org/dr19/SearchTools/sql SQL interface 

A separate query was run for each MK spectral class. The query filters applied:
- `class = 'STAR'` — confirmed stellar objects only
- `zWarning = 0` — no spectroscopic warnings
- Mean SNR across all five photometric bands > 10
- Non-null `elodieTeff`, `elodieLogG`, `elodieFeH` labels

Example query for A-type stars:

```sql
SELECT TOP 4000
    specobjid, ra, dec, plate, mjd, fiberid,
    subclass, z, elodieTeff, elodieLogG, elodieFeH
FROM SpecObj
WHERE class = 'STAR' AND zWarning = 0
AND subclass LIKE 'A%'
AND (snMedian_u + snMedian_g + snMedian_r
    + snMedian_i + snMedian_z)/5.0 > 10
AND elodieTeff IS NOT NULL
AND elodieLogG IS NOT NULL
AND elodieFeH IS NOT NULL
```

### Downloading FITS Files

The plate, MJD, and fibre ID from each metadata CSV were used to construct 
download URLs pointing to FITS files on the SDSS Science Archive Server. 
Files were downloaded using wget with retry flags:

```bash
wget -c --no-check-certificate --timeout=30 --tries=5 -i SDSS_A_chunk_0.txt
```

### Parsing

Each FITS file was parsed using `astropy.io.fits`. From each file:
- Flux array extracted from the COADD binary table
- Wavelength grid converted from log10 scale to Angstroms
- Inverse variance used to compute per-pixel SNR
- Atmospheric parameters matched from metadata CSV via plate–MJD–fibre key

All parsed spectra were stored in a single HDF5 file 
(`data/sdss_final_ready.h5`) with each star as a named group.

### Class Distribution

| Class | Count |
|---|---|
| O | 998 |
| B | 1,000 |
| A | 4,000 |
| F | 4,000 |
| G | 4,000 |
| K | 4,000 |
| M | 4,000 |
| **Total** | **21,934** |

---

## LAMOST DR11 v2.0

### Querying the Data

LAMOST spectra were retrieved from the official LAMOST data portal at 
http://www.lamost.org/dr11/ using the LRS Stellar Parameter Catalogue 
query interface.

Filtering criteria applied:
- Redshift window: `-0.003 < z < 0.003`
- Non-null atmospheric parameters: `Teff > 0`, `log g > 0`, `[Fe/H] > -10`
- SNR cuts across four bands: `SNRg > 10`, `SNRr > 10`, `SNRi > 10`, `SNRz > 10`

O, B, and M type stars were excluded because the LASP pipeline does not 
produce reliable atmospheric parameter estimates for these classes.

### Downloading

LAMOST provides a bulk download option on the query results page. 
All matched spectra for each class were downloaded as a single compressed 
tar archive and extracted locally.

### Parsing

Each FITS file was parsed using `astropy.io.fits`. Unlike SDSS, LAMOST 
stores wavelengths directly in Angstroms — no log-scale conversion needed. 
Atmospheric parameters and SNR values were matched from the metadata CSV 
by OBSID. All parsed spectra were stored in 
`data/lamost_combined.h5`.

Relevant script: `scripts/preprocess_lamost_consolidation.py`

### Class Distribution

| Class | Count |
|---|---|
| A | 1,066 |
| F | 5,213 |
| G | 9,044 |
| K | 4,677 |
| **Total** | **20,000** |

---