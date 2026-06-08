"""
SAR Wind Field Estimation API
==============================
Ocean wind field retrieval from Sentinel-1 SAR imagery over Indian coastal
areas for offshore wind farm planning.

Endpoints
---------
GET  /health                – Health check
GET  /study-areas           – List predefined Tamil Nadu & Gujarat bounds
POST /wind-field            – Main retrieval (returns JSON wind vectors)
POST /wind-field/visualize  – Same retrieval + returns a PNG quiver plot
GET  /wind-field/cmod5n     – CMOD5.N model sensitivity diagnostic plot
GET  /wind-field/validate   – Scatter-plot validation against ERA5

Quick start (local demo without GEE)
--------------------------------------
    export USE_SYNTHETIC=1
    uvicorn main:app --reload --port 8000
"""

import io
import os
import time
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, validator

# ── Route synthetic vs real retriever via env flag ────────────────────────
USE_SYNTHETIC = os.environ.get("USE_SYNTHETIC", "0") == "1"

if USE_SYNTHETIC:
    from wind_retrieval import SyntheticWindFieldRetriever as WindFieldRetriever
    _mode = "SYNTHETIC (GEE not required)"
else:
    from wind_retrieval import WindFieldRetriever
    _mode = "LIVE (Sentinel-1 + ERA5 via GEE)"

from visualization import (
    plot_wind_field,
    plot_validation_scatter,
    plot_cmod5n_sensitivity,
)
from config import STUDY_AREAS
import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s")
logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent

# ──────────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="SAR Wind Field Estimation API",
    description=f"""
## Ocean Wind Field Estimation using Sentinel-1 SAR

Retrieves ocean surface wind speed and direction vectors over Indian coastal
areas, using the **CMOD5.N** Geophysical Model Function inverted against
Sentinel-1 GRD VV-polarisation imagery from Google Earth Engine.

**Study Areas:** Tamil Nadu Coast (Bay of Bengal) & Gujarat Coast (Arabian Sea)

**Data Pipeline:**
1. Sentinel-1 IW GRD VV → σ⁰  (Google Earth Engine)
2. ERA5 10-m winds → wind direction prior  (ECMWF via GEE)
3. CMOD5.N GMF inversion → wind speed  (Hersbach 2010)

**Mode:** `{_mode}`

> Set environment variable `USE_SYNTHETIC=1` to run without GEE credentials.
""",
    version="1.0.0",
    contact={"name": "SAR Wind Field Team"},
    license_info={"name": "MIT"},
)


# ──────────────────────────────────────────────────────────────────────────
# Pydantic Request / Response models
# ──────────────────────────────────────────────────────────────────────────
class WindFieldRequest(BaseModel):
    date: str = Field(
        ...,
        description="Date of interest (YYYY-MM-DD). Sentinel-1 scene closest to "
                    "this date within ±days_window will be used.",
        example="2024-01-15",
    )
    min_lat: float = Field(..., ge=-90, le=90,  description="South boundary [°N]", example=8.0)
    max_lat: float = Field(..., ge=-90, le=90,  description="North boundary [°N]", example=11.0)
    min_lon: float = Field(..., ge=-180, le=180, description="West boundary [°E]", example=78.0)
    max_lon: float = Field(..., ge=-180, le=180, description="East boundary [°E]", example=81.0)
    grid_resolution: float = Field(
        default=0.1, ge=0.01, le=1.0,
        description="Output grid spacing [°]. Default = 0.1° ≈ 11 km.",
        example=0.1,
    )
    days_window: int = Field(
        default=3, ge=1, le=10,
        description="Search window: ±N days around the requested date.",
        example=3,
    )
    use_dl_direction: Optional[bool] = Field(
        default=None,
        description="Wind-direction source. None = server default "
                    "(USE_DL_DIRECTION env). True = ResNet SAR-derived direction "
                    "(slower, needs a trained model & live mode). False = ERA5 prior.",
        example=False,
    )

    @validator("date")
    def _validate_date(cls, v):
        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError:
            raise ValueError("date must be in YYYY-MM-DD format")
        return v

    @validator("max_lat")
    def _lat_range(cls, v, values):
        if "min_lat" in values and v <= values["min_lat"]:
            raise ValueError("max_lat must be greater than min_lat")
        return v

    @validator("max_lon")
    def _lon_range(cls, v, values):
        if "min_lon" in values and v <= values["min_lon"]:
            raise ValueError("max_lon must be greater than min_lon")
        return v


# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────
def _run_retrieval(req: WindFieldRequest) -> dict:
    retriever = WindFieldRetriever()
    return retriever.get_wind_field(
        date=req.date,
        bounds=(req.min_lat, req.max_lat, req.min_lon, req.max_lon),
        resolution=req.grid_resolution,
        days_window=req.days_window,
        use_dl_direction=req.use_dl_direction,
    )


# ──────────────────────────────────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
def wind_field_ui():
    """Serve the browser UI for requesting and inspecting wind vectors."""
    return FileResponse(BASE_DIR / "ui" / "index.html")


@app.get("/health", tags=["System"])
def health_check():
    """Returns service status and retrieval mode."""
    return {
        "status": "healthy",
        "service": "SAR Wind Field Estimation API",
        "version": "1.0.0",
        "mode": _mode,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }


@app.get("/study-areas", tags=["Reference"])
def get_study_areas():
    """
    Return predefined bounding boxes for Tamil Nadu and Gujarat coasts.
    Use these coordinates in your /wind-field requests.
    """
    return {"study_areas": STUDY_AREAS}


@app.post(
    "/wind-field",
    tags=["Wind Retrieval"],
    summary="Retrieve wind field vectors",
    response_description="JSON containing wind speed, direction, U/V components at each grid point",
)
async def get_wind_field(request: WindFieldRequest):
    """
    **Main endpoint** – Retrieve ocean wind field over a coastal region.

    ### Response structure
    ```json
    {
      "metadata": {
        "sentinel1_scene": "S1A_IW_GRDH_...",
        "acquisition_date": "2024-01-15",
        "orbit_pass": "DESCENDING",
        "wind_speed_method": "CMOD5.N GMF inversion (VV polarisation)",
        "statistics": { "mean_wind_speed_ms": 7.2, ... }
      },
      "grid": {
        "lats": [8.0, 8.1, ...],
        "lons": [78.0, 78.1, ...],
        "wind_speed_ms":      [[...], ...],   // m/s
        "wind_direction_deg": [[...], ...],   // meteorological direction
        "u_ms":               [[...], ...],   // eastward component
        "v_ms":               [[...], ...]    // northward component
      }
    }
    ```
    """
    t0 = time.perf_counter()
    try:
        result = _run_retrieval(request)
        result["metadata"]["processing_time_s"] = round(time.perf_counter() - t0, 2)
        return JSONResponse(content=result)

    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("Retrieval error")
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {exc}")


@app.post(
    "/wind-field/visualize",
    tags=["Wind Retrieval"],
    summary="Retrieve wind field and return a PNG quiver plot",
    response_class=StreamingResponse,
)
async def visualize_wind_field(
    request: WindFieldRequest,
    vmin: float = Query(2,  description="Colour-bar minimum wind speed [m/s]"),
    vmax: float = Query(14, description="Colour-bar maximum wind speed [m/s]"),
    skip: int   = Query(2,  description="Arrow sub-sampling factor (1 = all arrows)"),
):
    """
    Same retrieval as `/wind-field` but returns a **PNG image** showing
    wind vectors (coloured arrows) overlaid on a speed map — similar to
    the reference ESA ocean wind product image.
    """
    try:
        result   = _run_retrieval(request)
        img_bytes = plot_wind_field(result, vmin=vmin, vmax=vmax, skip=skip)
        return StreamingResponse(
            io.BytesIO(img_bytes),
            media_type="image/png",
            headers={"Content-Disposition": "attachment; filename=wind_field.png"},
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("Visualisation error")
        raise HTTPException(status_code=500, detail=str(exc))


@app.get(
    "/wind-field/cmod5n",
    tags=["Diagnostics"],
    summary="CMOD5.N model sensitivity plot",
    response_class=StreamingResponse,
)
async def cmod5n_sensitivity(
    inc: float = Query(35.0, ge=17, le=50,
                       description="Incidence angle for the sensitivity plot [°]")
):
    """
    Returns a PNG diagnostic plot of σ⁰ vs wind speed for multiple azimuth
    angles at the specified incidence angle.  Useful for model validation.
    """
    img_bytes = plot_cmod5n_sensitivity(inc_deg=inc)
    return StreamingResponse(
        io.BytesIO(img_bytes),
        media_type="image/png",
        headers={"Content-Disposition": "attachment; filename=cmod5n_sensitivity.png"},
    )


@app.post(
    "/wind-field/validate",
    tags=["Diagnostics"],
    summary="SAR vs ERA5 validation scatter plot",
    response_class=StreamingResponse,
)
async def validate_wind_field(request: WindFieldRequest):
    """
    Retrieves the wind field and returns a **scatter plot** comparing
    SAR-CMOD5.N wind speeds against the ERA5 reference — essential for
    the validation table in the final report.
    """
    try:
        result = _run_retrieval(request)
        grid   = result["grid"]

        sar_speed  = np.array(grid["wind_speed_ms"],      dtype=float)
        era5_speed = np.array(grid["era5_wind_speed_ms"], dtype=float)

        img_bytes = plot_validation_scatter(
            sar_speed, era5_speed,
            title=f"SAR vs ERA5  |  {result['metadata']['acquisition_date']}",
        )
        return StreamingResponse(
            io.BytesIO(img_bytes),
            media_type="image/png",
            headers={"Content-Disposition": "attachment; filename=validation.png"},
        )
    except Exception as exc:
        logger.exception("Validation error")
        raise HTTPException(status_code=500, detail=str(exc))


# ──────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
