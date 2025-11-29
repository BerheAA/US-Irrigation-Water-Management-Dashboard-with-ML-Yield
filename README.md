# U.S. Irrigation Water Management Dashboard (Large Map + ML Yield Prediction)

This is a Streamlit-based prototype dashboard for **ET-based irrigation scheduling** and water planning across the **entire United States**, with:

- A **large U.S. map** at the top for clear visualization of the selected state / field location.
- A built-in **demo machine-learning (ML) yield prediction model** that estimates absolute yield (t/ha) from the simulated seasonal water balance.

It extends your Kansas and New Mexico dashboards to a **50-state (+ D.C.) national version**, using state centroids and user-defined coordinates, and keeps all the same irrigation engine features.

## Key Features

- **State selector** covering all 50 U.S. states + District of Columbia.
- For each state:
  - A default latitude/longitude (state centroid) is provided.
  - You can adjust the coordinates to any **field-specific GPS point**.
- **Large map layout**:
  - Top section uses a wide map column and a compact 2-column summary panel on the right.
  - Descriptive text is placed below the map to maximize map visibility.
- **Crops** (generic U.S. irrigated and rainfed set):
  - Corn (grain and silage)
  - Grain sorghum
  - Soybean
  - Winter wheat
  - Alfalfa
  - Cotton
  - Rice
  - Potato
  - Vegetables / Specialty crops
  - Pasture / Grass
- **Climate / ET₀ options:**
  - Open-Meteo ERA5 archive + forecast (automatic ET₀ and rainfall; `timezone=auto`).
  - Simple synthetic ET₀ pattern (demo mode for teaching, with sliders for ET₀ and rainfall).
  - Uploaded daily climate CSV (`date`, `precip_mm`, `et0_mm`, `tmax_c`, `tmin_c`).
- **Irrigation systems:** Center pivot, sprinkler (solid set/line), surface/furrow, drip (each with typical application efficiency, adjustable).
- **Irrigation strategies:** Full irrigation, moderate deficit, severe deficit.
- Soil types (Sandy loam, Loam, Silt loam, Clay loam) with total available water (TAW) estimates.
- Optional **SSURGO soil lookup (beta)** by GPS using NRCS Soil Data Access — valid anywhere SSURGO data exist (U.S. coverage).

## Demo ML Yield Model

The dashboard includes a **RandomForestRegressor** model from scikit-learn that is trained on **synthetic data** (not real experiments). It uses the following inputs:

- Seasonal ETc (mm)
- Cumulative ET deficit (mm)
- Total irrigation applied (mm)
- Total available water in root zone (TAW, mm)
- Crop potential yield (kg/ha)

The model predicts:

- **ML-predicted yield (t/ha)**
- **ML-predicted yield (% of potential)**

These predictions are meant for **teaching, exploration, and Extension demos** — not for operational decision-making. For production use, you would retrain this component with real experimental or field data from your region and crops.

## Installation

1. Create and activate a Python environment (optional but recommended).

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the dashboard:

```bash
streamlit run app.py
```

The app will open in your browser (typically at `http://localhost:8501`).

## Climate CSV Format

If you choose **"Upload daily climate CSV"**, your file must contain at least these columns:

- `date` – parsable by pandas (e.g., `YYYY-MM-DD`)
- `precip_mm` – daily rainfall (mm)
- `et0_mm` – daily reference ET₀ (mm)
- `tmax_c` – daily maximum temperature (°C)
- `tmin_c` – daily minimum temperature (°C)

The app will filter the CSV to match your selected planting date and crop season length.

## SSURGO Soil Lookup (beta)

- Enable the checkbox **"Try SSURGO soil lookup from GPS (beta)"** in the sidebar.
- Click **"Lookup SSURGO soil at this point"**.
- If successful, the app reports the dominant soil component name and taxonomic order.
- Use this information to refine your manual soil texture selection.

> **Note:** SSURGO lookup requires internet access to the NRCS SDA service. If it fails, you can still use the manual soil types.

## Notes

- This is a **prototype for research and Extension demos**. For operational use, the irrigation engine parameters (Kc, rooting depth, TAW, yield response, etc.) and the ML model should be calibrated with local field data for each state/region.
- The simple ET₀ pattern mode is ideal for presentations when live web APIs are not reliable.
- For more state-specific work, you can still use the **Kansas** and **New Mexico** dashboards you already have, which include more localized context.
