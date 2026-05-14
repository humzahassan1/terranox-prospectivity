# Data Acquisition Guide — Uranium Prospectivity Mapping

## Study Area Bounding Box

All downloads should be clipped/filtered to the **Colorado Plateau**:

| Parameter | Value |
|-----------|-------|
| West Longitude | -112.0° |
| East Longitude | -106.0° |
| South Latitude | 34.0° |
| North Latitude | 40.0° |

States covered: Utah, Arizona, Colorado, New Mexico (partial)

---

## Dataset 1: MRDS Uranium Occurrences (REQUIRED — Labels)

These are your positive training labels — locations where uranium has been found.

**Step 1:** Go to https://mrdata.usgs.gov/mrds/

**Step 2:** Click "Map" or use the search/filter interface:
- Set **Commodity** = `Uranium`
- Set the bounding box to the coordinates above
- Alternatively, use the direct API query:

```
https://mrdata.usgs.gov/mrds/select.php?commodity=Uranium&west=-112&east=-106&south=34&north=40&format=csv
```

**Step 3:** Download as **CSV**

**Step 4:** Save as `data/raw/mrds_uranium.csv`

**Expected columns you'll need:** `latitude`, `longitude`, `dep_id`, `site_name`, `dev_stat` (development status — mine, prospect, occurrence, etc.)

**Expected volume:** ~2,000–4,000+ records in this region

---

## Dataset 2: NURE Stream Sediment Geochemistry (REQUIRED — Features)

Geochemical concentrations from stream sediment samples — the bread and butter of geochemical exploration.

**Step 1:** Go to https://mrdata.usgs.gov/nure/sediment/

**Step 2:** Use the map interface or direct query:

```
https://mrdata.usgs.gov/nure/sediment/select.php?west=-112&east=-106&south=34&north=40&format=csv
```

**Step 3:** Download as **CSV**

**Step 4:** Save as `data/raw/nure_sediment.csv`

**Key columns:** `latitude`, `longitude`, `U` (uranium), `TH` (thorium), `K` (potassium), plus trace elements: `CU`, `ZN`, `AS`, `PB`, `FE`, `CE`, `HF`, `NA`, `TI`

**Note:** Element names and units vary across NURE quadrangles. Some use ppm, some use %. Check the metadata. Missing values are common — that's expected.

---

## Dataset 3: Airborne Radiometric Grids (REQUIRED — Features)

Gridded measurements of natural radioactivity from aircraft surveys.

**Step 1:** Go to https://mrdata.usgs.gov/radiometric/

**Step 2:** Download the **national-scale composite grids**. You need three files:
- **Potassium (K%)** — `narad_k.tif` or similar
- **Equivalent Uranium (eU ppm)** — `narad_eu.tif`
- **Equivalent Thorium (eTh ppm)** — `narad_eth.tif`

Look for the "Gridded Data" or "Downloads" section. The national compilation is typically available as GeoTIFF.

**Alternative direct links** (these may change — check the page):
```
https://mrdata.usgs.gov/radiometric/data/
```

**Step 3:** Save all three GeoTIFFs to `data/raw/radiometric/`

**Resolution:** ~1 km grid cells nationally

**Note:** You do NOT need to clip these manually — the Python pipeline will handle clipping to the study area.

---

## Dataset 4: Aeromagnetic Anomaly Grid (REQUIRED — Features)

Magnetic field variations revealing subsurface geological structure.

**Step 1:** Go to https://mrdata.usgs.gov/magnetic/

**Step 2:** Download the **North American Magnetic Anomaly Map** grid or the US composite. Look for:
- `namag.tif` or `us_mag.tif` or similar GeoTIFF

The page should have a "Data Downloads" section with the gridded data.

**Step 3:** Save as `data/raw/magnetic/namag.tif`

**Resolution:** ~1 km nationally

---

## Dataset 5: State Geologic Map Compilation (OPTIONAL — Enhancement)

Rock type (lithology) data — powerful feature but adds complexity.

**Step 1:** Go to https://mrdata.usgs.gov/geology/state/

**Step 2:** Download the **SGMC geodatabase** or shapefiles for UT, AZ, CO, NM

**Step 3:** Save to `data/raw/geology/`

**We'll add this in v2 if time allows.** Skip for now unless you're ahead of schedule.

---

## Dataset 6: Elevation / DEM (OPTIONAL — Enhancement)

**Source:** USGS 3DEP via https://apps.nationalmap.gov/downloader/

Download a 1-arc-second (~30m) DEM for the bounding box. Save to `data/raw/dem/`. Also v2 — skip for now.

---

## After Downloading

Your `data/raw/` directory should look like this at minimum:

```
data/raw/
├── mrds_uranium.csv              # Uranium occurrence points
├── nure_sediment.csv             # Stream sediment geochemistry
├── radiometric/
│   ├── narad_k.tif               # Potassium grid
│   ├── narad_eu.tif              # Equivalent uranium grid
│   └── narad_eth.tif             # Equivalent thorium grid
└── magnetic/
    └── namag.tif                  # Magnetic anomaly grid
```

**File names may differ slightly** — the Python scripts will be flexible about naming. Just make sure each file ends up in the right folder.

Once you have the files, upload them here or drop them in the project directory and we'll run the pipeline.

---

## Troubleshooting

- **MRDS download gives an HTML page instead of CSV:** Try adding `&format=csv` to the URL, or use the "Download" button on the map interface after filtering.
- **Radiometric/magnetic grids are huge (>1GB):** That's normal for national grids. The pipeline clips to the study area immediately, so disk space is only needed temporarily.
- **NURE data has weird column names:** Column naming varies by lab and quadrangle. The pipeline handles common variations — we'll clean up edge cases as they appear.
- **Can't find the exact download link:** USGS reorganizes their site periodically. If a link is dead, search for the dataset name on https://www.sciencebase.gov/ — it's their data archive.
