# Code for Marine Heatwave Vertical Classification and Heat Budget Analysis

This repository contains the core analysis scripts for STL detrending, K-Means clustering of vertical Marine Heatwave (MHW) structures, Reynolds decomposition of lateral ocean heat flux, and depth-resolved ocean heat budget analysis.

All scripts use relative paths resolved from the repository root (`Path(__file__).resolve().parent`) and support command-line arguments (`--help`) so that external users can run them on their own datasets without modifying source paths.

## Repository Structure

```text
.
├── 01_stl_detrending_oisst.py                 # STL detrending for NOAA OISST v2.1 SST
├── 02_stl_detrending_glorys.py                # STL detrending for 3-D GLORYS variables (thetao, uo, vo, so)
├── 03_kmeans_clustering.py                    # K-Means clustering of MHW vertical temperature anomaly profiles
├── 04_reynolds_decomposition_lateral_flux.py  # Reynolds decomposition of lateral ocean heat flux convergence
├── 05_heat_budget_calculation.py              # Full, climatological, and anomalous ocean heat budget closure
├── requirements.txt                           # Python dependencies
└── README.md
```

## Installation

Python 3.10+ is recommended. Install the required packages via:

```bash
pip install -r requirements.txt
```

## Expected Data Layout

By default, the scripts expect input datasets under `data/` relative to the repository root (custom paths can be passed via CLI flags):

```text
data/
├── oceans/
│   ├── oisst_seatemp_full.nc
│   ├── oisst_seatemp_anom.nc
│   ├── glorys_3d_230m_full.nc
│   ├── glorys_3d_230m_clim.nc
│   ├── glorys_3d_230m_anom_detr_stl.nc
│   ├── glorys_3d_230m_full_detr_stl.nc
│   └── glorys_mld_3d.nc
└── outputs/
    ├── mhws_detr_128_131.5_36_38.5.csv
    ├── heat_flux_full_era5.nc
    └── composite_anom_by_depth_nifs.csv   # optional observational overlay
```

### Public Data Sources
- **NOAA OISST v2.1**: https://www.ncei.noaa.gov/products/optimum-interpolation-sst
- **CMEMS GLORYS12V1**: https://data.marine.copernicus.eu/
- **ECMWF ERA5**: https://cds.climate.copernicus.eu/

## Workflow & Usage

### 1. STL Detrending
Remove the long-term nonlinear trend using Seasonal-Trend decomposition using LOESS (STL; `period=365`, `seasonal=365`, `trend=11*365`):

```bash
python 01_stl_detrending_oisst.py \
    --input data/oceans/oisst_seatemp_full.nc \
    --output data/oceans/oisst_seatemp_full_detr_stl.nc \
    --n-workers 4

python 02_stl_detrending_glorys.py \
    --input data/oceans/glorys_3d_230m_full.nc \
    --output data/oceans/glorys_3d_230m_full_detr_stl.nc \
    --n-workers 4
```

### 2. K-Means Clustering of Vertical MHW Profiles
Classify warm-season (May–September) MHWs into vertical structure clusters over ±30 days around each peak date and evaluate $k = 2\text{--}10$ (Elbow inertia & Silhouette score):

```bash
python 03_kmeans_clustering.py \
    --mhw-csv data/outputs/mhws_detr_128_131.5_36_38.5.csv \
    --theta-nc data/oceans/glorys_3d_230m_anom_detr_stl.nc \
    --output-dir fig \
    --k 4
```

### 3. Reynolds Decomposition of Lateral Heat Flux
Compute depth-resolved lateral heat flux convergence across the four lateral walls of the study box and decompose it into `mean`, `dynamic`, `thermo`, and `nonlinear` (`nonlinear_anom`) components:

```bash
python 04_reynolds_decomposition_lateral_flux.py \
    --clim data/oceans/glorys_3d_230m_clim.nc \
    --anom data/oceans/glorys_3d_230m_anom_detr_stl.nc \
    --full data/oceans/glorys_3d_230m_full_detr_stl.nc \
    --output data/outputs/lateral_heat_flux_glorys.nc
```

### 4. Depth-Resolved Ocean Heat Budget Calculation
Combine lateral heat flux components, ERA5 surface net heat flux, GLORYS mixed layer depth (MLD), and GLORYS 3-D potential temperature to produce `heat_budget_full.nc`, `heat_budget_clim.nc`, and `heat_budget_anom.nc`:

```bash
python 05_heat_budget_calculation.py \
    --lateral data/outputs/lateral_heat_flux_glorys.nc \
    --era5 data/outputs/heat_flux_full_era5.nc \
    --temp data/oceans/glorys_3d_230m_full_detr_stl.nc \
    --mld data/oceans/glorys_mld_3d.nc \
    --output-dir data/outputs
```

Pass `--no-penetrative-sw` to compute the surface heating term without subtracting penetrative shortwave loss below the mixed layer.

## Citation

If you use this code, please cite the associated manuscript and the archived Zenodo DOI (to be added upon publication).
