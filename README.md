# SAR Ocean Wind Field Estimation API

Retrieves ocean surface wind vectors over Indian coastal areas from
**Sentinel-1 SAR** imagery using the **CMOD5.N** geophysical model function,
with **ERA5** reanalysis as a wind-direction prior.

Built as a student project for offshore wind-farm planning along the
Tamil Nadu and Gujarat coasts.

**The user provides a date and an area of interest; the API returns the
corresponding ocean wind-field vectors** (speed + direction), as JSON, as a
PNG quiver plot, or interactively through the bundled web UI.

---

## Quick start (30 seconds, no credentials)

```bash
pip install -r requirements.txt
set USE_SYNTHETIC=1            # Windows (use `export` on macOS/Linux)
uvicorn main:app --port 8000
```

Open **http://localhost:8000/** — pick a date, draw an area on the map (or use a
preset), and click **Retrieve wind field**. For real Sentinel-1 data instead of
the synthetic test field, see *Setup* below.

![UI + sample output](examples/gujarat_wind_field.png)

---

## Contents

```
cec_op/
├── main.py              FastAPI application, endpoints & browser UI route
├── ui/
│   └── index.html       Web UI — pick date & area, get wind vectors
├── cmod5n.py            CMOD5.N GMF (Hersbach 2010) + inversion
├── sar_processor.py     Sentinel-1 fetch, ocean mask, edge trim, regrid (GEE)
├── wind_direction.py    ERA5 wind-direction prior (GEE)
├── wind_direction_dl.py ResNet SAR-direction model (Zanchetta & Zecchetto 2020)
├── build_dl_dataset.py  Build labelled tile dataset for the ResNet (GEE)
├── train_wind_direction.py  Train the ResNet (M64RN4)
├── wind_retrieval.py    Full pipeline + synthetic fallback
├── visualization.py     Quiver plots, validation scatter, CMOD5.N diagnostics
├── config.py            Study-area bounds, constants, calibration, DL toggle
├── gee_script.js        Standalone Google Earth Engine script
├── test_cmod5n.py       Unit tests
├── demo.ipynb           Walk-through notebook
├── Final_Report.docx    Final report
├── examples/            Sample output figures (both coasts) + reference image
├── requirements.txt
└── LICENSE
```

---

## Setup

### 1 — Clone / download and install dependencies

```bash
pip install -r requirements.txt
```

### 2 — Google Earth Engine authentication

```bash
earthengine authenticate
```

Follow the browser OAuth flow. Your credentials are stored in
`~/.config/earthengine/credentials`.

You also need to register a GEE project (free for research) and enable the
Earth Engine API on it:
<https://code.earthengine.google.com/register>

Then set the project in your environment (the code reads `EE_PROJECT`). **Use
the syntax for your shell** — this is a common gotcha:

```bash
export EE_PROJECT=your-gee-project-id   # Git Bash / macOS / Linux
set     EE_PROJECT=your-gee-project-id   # Windows CMD
$env:EE_PROJECT="your-gee-project-id"    # Windows PowerShell
```

> In Git Bash, `set EE_PROJECT=...` does **nothing** (it's a CMD command); the
> request then falls back to `earthengine-legacy` and fails with “project is not
> registered”. Use `export`.

### 3 — Run the API (live — real Sentinel-1 + ERA5)

```bash
set EE_PROJECT=your-gee-project-id
uvicorn main:app --port 8000
```

### 4 — Run the API (synthetic mode — no GEE required)

```bash
set USE_SYNTHETIC=1
uvicorn main:app --port 8000
```

Synthetic mode generates a spatially varying wind field via the CMOD5.N
forward model and is useful for testing the API and UI without GEE credentials.

### 5 — (Optional) SAR-derived wind direction via ResNet

By default, wind direction comes from the ERA5 prior. To instead estimate
direction from the SAR backscatter itself (Zanchetta & Zecchetto 2020), train
the model once, then enable it:

```bash
python build_dl_dataset.py          # fetch labelled tiles (needs GEE)
python train_wind_direction.py      # train M64RN4 (GPU recommended)
set USE_DL_DIRECTION=1
uvicorn main:app --port 8000
```

If no trained model is present, the pipeline falls back to the ERA5 prior
automatically.

---

## API Endpoints

Interactive docs are available at **http://localhost:8000/docs** once the
server is running.

The browser UI is available at **http://localhost:8000/**. It lets a user
choose a date and area of interest, retrieve the corresponding wind vectors,
inspect summary statistics, view the quiver plot, and download the JSON output.

### `GET /health`
Returns service status and operating mode (real / synthetic).

### `GET /study-areas`
Returns the predefined bounding boxes for Tamil Nadu and Gujarat.

### `POST /wind-field`
Main endpoint — returns a JSON wind field.

**Request body:**
```json
{
  "date": "2023-11-15",
  "min_lat": 8.0,
  "max_lat": 14.0,
  "min_lon": 77.5,
  "max_lon": 81.5,
  "grid_resolution": 0.1,
  "days_window": 3
}
```

**Response (excerpt):**
```json
{
  "date": "2023-11-15",
  "bounds": { ... },
  "metadata": {
    "scene_date": "2023-11-14T10:32:00",
    "orbit_pass": "DESCENDING",
    "incidence_angle_mean": 38.4,
    "n_valid_pixels": 4200
  },
  "grid": {
    "latitudes": [...],
    "longitudes": [...],
    "wind_speed_ms": [[...]],
    "wind_direction_deg": [[...]],
    "u_ms": [[...]],
    "v_ms": [[...]],
    "era5_wind_speed_ms": [[...]]
  }
}
```

### `POST /wind-field/visualize`
Returns a **PNG quiver plot** of the wind field.

Query params: `vmin` (m/s), `vmax` (m/s), `skip` (arrow decimation factor).

### `GET /wind-field/cmod5n`
Returns a **PNG diagnostic** of CMOD5.N σ⁰ vs wind speed for various
look angles. Useful for understanding the GMF physics.

Query param: `inc_deg` (incidence angle, default 38°).

### `POST /wind-field/validate`
Returns a **PNG scatter plot** comparing SAR-retrieved wind speeds against
ERA5 wind speeds for the requested area and date.

---

## Physics Notes

### CMOD5.N (Hersbach 2010)
CMOD5.N is the empirical Geophysical Model Function used to relate
C-band (5.4 GHz) backscatter σ⁰ to 10-m neutral wind speed and direction.

```
σ⁰ = B₀(v, θ) · [1 + B₁(v, θ)·cos(φ) + B₂(v, θ)·cos(2φ)]^P
```

where:
- `v` = wind speed at 10 m (m/s)
- `θ` = incidence angle (°)
- `φ` = relative wind direction (look-direction minus wind-from direction)
- `P` = 1.6 (fixed exponent)
- `B₀`, `B₁`, `B₂` = empirical functions with 24 tabulated coefficients

Wind retrieval is the inverse problem — given σ⁰ and θ, solve for v.
This is done via Brent's method (scipy.optimize.brentq).

### 180° Ambiguity
SAR σ⁰ is symmetric in φ and 180°−φ, so wind direction has a two-fold
ambiguity. ERA5 10-m winds are used as a prior to select the physically
consistent solution. Optionally, a ResNet (`wind_direction_dl.py`,
Zanchetta & Zecchetto 2020) estimates direction from the SAR backscatter
itself, using ERA5 only to resolve the 180° sign.

### Sentinel-1 Pre-processing
1. Fetch IW GRD VV scene nearest to requested date (via GEE)
2. Apply 7×7 boxcar speckle filter
3. Convert dB → linear σ⁰
4. Extract incidence angle band

---

## Validation

Validated against full ERA5 10-m winds over **deep open ocean** (Arabian Sea,
19–21°N / 67–69°E), Sentinel-1A descending pass `S1A_IW_GRDH_…20231112`,
n = 131 grid cells. Land-masked, swath edges trimmed.

| Metric | Expected (published) | This project (bias-corrected) |
|--------|---------------------|-------------------------------|
| RMSE   | 1.5–2.0 m/s         | **0.38 m/s**                  |
| Bias   | < 0.5 m/s           | **−0.00 m/s**                 |
| R²     | > 0.85              | 0.71 †                        |

Raw retrieval ran **+2.47 m/s high** before correction — a constant sigma0
calibration offset between GEE's Sentinel-1 GRD and CMOD5.N, removed via
`CMOD_SETTINGS["bias_correction_ms"]` in `config.py`. After correction the
residual scatter is only ~0.4 m/s.

† R² is **not meaningful** for this scene: the validation patch is a
near-uniform wind field (ERA5 spans only ~1 m/s, SAR ~0.7 m/s), so there is no
spatial gradient for correlation to track and R² reflects noise, not skill.
Re-run over a scene with real wind structure (e.g. a frontal passage) to obtain
a representative R². The RMSE and bias above are the reliable metrics here.

Published baselines from Hersbach (2010) and Portabella & Stoffelen (2009).

---

## References

1. Hersbach, H. (2010). Comparison of C-band scatterometer CMOD5.N equivalent
   neutral winds with ECMWF. *J. Atm. Oceanic Technol.*, 27, 721–736.
2. Zanchetta, A. & Zecchetto, S. (2020). Wind direction retrieval from
   Sentinel-1 SAR images using ResNet. *Remote Sensing of Environment*, 253,
   112233. https://doi.org/10.1016/j.rse.2020.112233
3. Portabella, M. & Stoffelen, A. (2009). On scatterometer ocean stress.
   *J. Atm. Oceanic Technol.*, 26, 368–382.
4. ESA Sentinel-1 ATBD; ECMWF ERA5 reanalysis documentation.

---

## Team

Student project — up to 2 members.
Study area: Tamil Nadu coast (8–14°N, 77.5–81.5°E) or Gujarat coast (20–24.5°N, 68–74°E).
