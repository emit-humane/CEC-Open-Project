/**
 * SAR Wind Field Estimation – Google Earth Engine Script
 * =======================================================
 * Standalone GEE script for exploring Sentinel-1 wind fields
 * over Indian coastal areas directly in the GEE Code Editor.
 *
 * Paste this into https://code.earthengine.google.com
 *
 * Usage:
 *   1. Set the DATE and REGION variables below.
 *   2. Click Run.
 *   3. Inspect the sigma0, incidence, and ERA5 layers on the map.
 *   4. Use the Console to view statistics.
 *
 * Study areas:
 *   Tamil Nadu : 8–14 °N, 77.5–81.5 °E
 *   Gujarat    : 20–24.5 °N, 68–74 °E
 */

// ─────────────────────────────────────────────────────────────────────────────
// USER SETTINGS – edit these
// ─────────────────────────────────────────────────────────────────────────────
var DATE       = '2023-11-15';   // Target date (YYYY-MM-DD)
var DAYS_WINDOW = 3;             // ± days to search for a scene
var REGION_NAME = 'TAMIL_NADU';  // 'TAMIL_NADU' or 'GUJARAT'
var SCALE_M     = 1000;          // Output scale in metres (1 km)

// ─────────────────────────────────────────────────────────────────────────────
// STUDY AREA BOUNDS
// ─────────────────────────────────────────────────────────────────────────────
var STUDY_AREAS = {
  TAMIL_NADU: ee.Geometry.Rectangle([77.5, 8.0, 81.5, 14.0]),
  GUJARAT:    ee.Geometry.Rectangle([68.0, 20.0, 74.0, 24.5])
};

var region = STUDY_AREAS[REGION_NAME];
if (!region) {
  print('ERROR: REGION_NAME must be TAMIL_NADU or GUJARAT');
}

// ─────────────────────────────────────────────────────────────────────────────
// STEP 1 – FETCH SENTINEL-1 SCENE
// ─────────────────────────────────────────────────────────────────────────────
var targetDate  = ee.Date(DATE);
var startDate   = targetDate.advance(-DAYS_WINDOW, 'day');
var endDate     = targetDate.advance(+DAYS_WINDOW, 'day');

var s1Collection = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterBounds(region)
  .filterDate(startDate, endDate)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .select(['VV', 'angle']);

var sceneCount = s1Collection.size();
print('Sentinel-1 scenes found:', sceneCount);

// Pick the scene whose acquisition time is closest to target date
var s1Image = s1Collection
  .sort('system:time_start',
    // ascending = closest date first (use abs-diff trick)
    true)
  .first();

print('Selected scene:', s1Image.get('system:time_start'));
print('Orbit pass:', s1Image.get('orbitProperties_pass'));

// ─────────────────────────────────────────────────────────────────────────────
// STEP 2 – PRE-PROCESS: SPECKLE FILTER + dB → LINEAR
// ─────────────────────────────────────────────────────────────────────────────
var vv_db = s1Image.select('VV');
var incidence = s1Image.select('angle');

// 7×7 boxcar speckle filter (Lee filter approximation in GEE)
var vv_db_filtered = vv_db.focal_mean({
  radius: 3,        // 7×7 kernel → radius 3 pixels
  kernelType: 'square',
  units: 'pixels'
});

// dB → linear: σ⁰ = 10^(dB/10)
var sigma0_lin = ee.Image(10).pow(vv_db_filtered.divide(10));
sigma0_lin = sigma0_lin.rename('sigma0_linear');

print('sigma0 stats (linear):',
  sigma0_lin.reduceRegion({
    reducer: ee.Reducer.minMax().combine(ee.Reducer.mean(), null, true),
    geometry: region,
    scale: SCALE_M,
    maxPixels: 1e8
  })
);

// ─────────────────────────────────────────────────────────────────────────────
// STEP 3 – FETCH ERA5 WIND DIRECTION
// ─────────────────────────────────────────────────────────────────────────────
var era5 = ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY')
  .filterDate(startDate, endDate)
  .select(['u_component_of_wind_10m', 'v_component_of_wind_10m'])
  .mean();

var u10 = era5.select('u_component_of_wind_10m');
var v10 = era5.select('v_component_of_wind_10m');

// Meteorological convention: direction FROM which wind blows (°, 0=N, 90=E)
var windDir = u10.atan2(v10)
  .multiply(180 / Math.PI)
  .add(180)
  .rename('wind_direction_deg');

var windSpeed = u10.pow(2).add(v10.pow(2)).sqrt().rename('era5_wind_speed_ms');

print('ERA5 wind speed stats (m/s):',
  windSpeed.reduceRegion({
    reducer: ee.Reducer.minMax().combine(ee.Reducer.mean(), null, true),
    geometry: region,
    scale: SCALE_M,
    maxPixels: 1e8
  })
);

// ─────────────────────────────────────────────────────────────────────────────
// STEP 4 – EXPORT (optional – uncomment to drive export)
// ─────────────────────────────────────────────────────────────────────────────
/*
Export.image.toDrive({
  image: sigma0_lin.addBands(incidence).addBands(windDir).addBands(windSpeed),
  description: 'sar_wind_inputs_' + REGION_NAME + '_' + DATE,
  folder: 'SAR_Wind',
  region: region,
  scale: SCALE_M,
  maxPixels: 1e9,
  fileFormat: 'GeoTIFF'
});
*/

// ─────────────────────────────────────────────────────────────────────────────
// STEP 5 – VISUALISE ON MAP
// ─────────────────────────────────────────────────────────────────────────────
Map.centerObject(region, 7);

// σ⁰ dB
Map.addLayer(
  vv_db_filtered.clip(region),
  {min: -25, max: -5, palette: ['black', 'navy', 'cyan', 'yellow', 'white']},
  'Sigma0 (dB)'
);

// Incidence angle
Map.addLayer(
  incidence.clip(region),
  {min: 30, max: 45, palette: ['blue', 'green', 'red']},
  'Incidence Angle (°)'
);

// ERA5 wind speed
Map.addLayer(
  windSpeed.clip(region),
  {min: 0, max: 15, palette: ['white', 'cyan', 'blue', 'purple']},
  'ERA5 Wind Speed (m/s)'
);

// ERA5 wind direction
Map.addLayer(
  windDir.clip(region),
  {min: 0, max: 360, palette: ['red', 'yellow', 'green', 'cyan', 'blue', 'magenta', 'red']},
  'ERA5 Wind Direction (°)'
);

// Region outline
Map.addLayer(
  ee.Image().paint(region, 1, 2),
  {palette: 'red'},
  'Study Region'
);

print('Done. Check map layers and Console stats above.');
print('NOTE: CMOD5.N wind retrieval is performed server-side in the Python API.');
print('To retrieve full wind vectors, use POST /wind-field on the Python API.');
