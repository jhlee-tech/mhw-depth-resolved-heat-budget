"""
Depth-Resolved Ocean Heat Budget Calculation (Full, Climatological, and Anomalous).

Combines GLORYS lateral heat flux convergence, ERA5 surface net heat flux,
GLORYS mixed layer depth (MLD), and GLORYS 3-D potential temperature to close
the depth-resolved heat budget:
    d(theta)/dt  = L + Q_sfc + R
    d(theta')/dt = F_dyn + F_thermo + F_eddy + Q'_sfc + R'

Usage:
    python 05_heat_budget_calculation.py \
        --lateral data/outputs/lateral_heat_flux_glorys.nc \
        --era5 data/outputs/heat_flux_full_era5.nc \
        --temp data/oceans/glorys_3d_230m_full_detr_stl.nc \
        --mld data/oceans/glorys_mld_3d.nc \
        --output-dir data/outputs
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
SECONDS_PER_DAY = 86400.0
R_EARTH = 6371000.0
RHO0 = 1025.0
CP0 = 4000.0
ALBEDO = 0.055  # Fairall et al. (2008)
KD_EFOLD = 20.0  # Shortwave e-folding penetration depth (m)


def cell_area_weights(lat: xr.DataArray, lon: xr.DataArray) -> xr.DataArray:
    """
    Compute spherical grid-cell surface area weights (m^2).

    Parameters
    ----------
    lat : xr.DataArray
        1-D latitude coordinate (degrees north).
    lon : xr.DataArray
        1-D longitude coordinate (degrees east).

    Returns
    -------
    xr.DataArray
        2-D area weight array with dims (lat, lon).
    """
    dlon = lon.diff("lon")
    dlon = xr.concat([dlon, dlon.isel(lon=-1)], dim="lon").assign_coords(lon=lon)
    dlat = lat.diff("lat")
    dlat = xr.concat([dlat, dlat.isel(lat=-1)], dim="lat").assign_coords(lat=lat)
    return (R_EARTH * np.cos(np.deg2rad(lat)) * np.deg2rad(dlon)) * (R_EARTH * np.deg2rad(dlat))


def area_weighted_mean(da: xr.DataArray, weights: xr.DataArray) -> xr.DataArray:
    """
    Compute horizontal area-weighted mean over (`lat`, `lon`), ignoring NaNs.

    Parameters
    ----------
    da : xr.DataArray
        Input array containing `lat` and `lon` dimensions.
    weights : xr.DataArray
        2-D grid-cell area weights.

    Returns
    -------
    xr.DataArray
        Area-weighted spatial mean.
    """
    numer = (da * weights).sum(dim=["lat", "lon"])
    denom = weights.where(da.notnull()).sum(dim=["lat", "lon"])
    return numer / denom


def local_surface_heating(q_flux: xr.DataArray, mld: xr.DataArray) -> xr.DataArray:
    """
    Convert surface heat flux (W/m^2) into mixed-layer heating rate (degC/day).

    Parameters
    ----------
    q_flux : xr.DataArray
        Effective surface heat flux (W/m^2).
    mld : xr.DataArray
        Mixed layer depth (m).

    Returns
    -------
    xr.DataArray
        Local mixed-layer heating rate (degC/day).
    """
    return (q_flux / (RHO0 * CP0 * mld)) * SECONDS_PER_DAY


def mask_and_average(
    q_local: xr.DataArray,
    mld: xr.DataArray,
    depth: xr.DataArray,
    weights: xr.DataArray,
    time_dim: str = "time",
) -> xr.DataArray:
    """
    Distribute mixed-layer heating over depths z < MLD and average horizontally.

    Parameters
    ----------
    q_local : xr.DataArray
        Local mixed-layer heating rate (degC/day).
    mld : xr.DataArray
        Mixed layer depth (m).
    depth : xr.DataArray
        1-D vertical depth coordinate (m).
    weights : xr.DataArray
        2-D grid-cell area weights.
    time_dim : str, optional
        Name of the temporal dimension (default: "time").

    Returns
    -------
    xr.DataArray
        Area-weighted depth-resolved surface heating tendency (degC/day).
    """
    masked = xr.where(depth < mld, q_local, 0.0)
    return area_weighted_mean(masked, weights).transpose(time_dim, "depth")


def compute_climatology(da: xr.DataArray, start: str, end: str) -> xr.DataArray:
    """
    Compute daily (day-of-year) climatology over [start, end].

    Parameters
    ----------
    da : xr.DataArray
        Daily time series array.
    start : str
        Baseline start date (YYYY-MM-DD).
    end : str
        Baseline end date (YYYY-MM-DD).

    Returns
    -------
    xr.DataArray
        Day-of-year climatology array.
    """
    return da.sel(time=slice(start, end)).groupby("time.dayofyear").mean("time")


def remove_climatology(da: xr.DataArray, clim: xr.DataArray) -> xr.DataArray:
    """
    Subtract day-of-year climatology from a daily time series.

    Parameters
    ----------
    da : xr.DataArray
        Daily time series array.
    clim : xr.DataArray
        Day-of-year climatology array.

    Returns
    -------
    xr.DataArray
        Daily anomaly array.
    """
    return da.groupby("time.dayofyear") - clim


def cyclic_derivative(da: xr.DataArray) -> xr.DataArray:
    """
    Compute periodic central time derivative along `dayofyear` (degC/day).

    Parameters
    ----------
    da : xr.DataArray
        Day-of-year climatology array.

    Returns
    -------
    xr.DataArray
        Cyclic daily derivative aligned with `dayofyear`.
    """
    doy = da["dayofyear"]
    padded = xr.concat([da.isel(dayofyear=-1), da, da.isel(dayofyear=0)], dim="dayofyear")
    padded = padded.assign_coords(dayofyear=np.arange(len(doy) + 2))
    ddt = padded.differentiate("dayofyear")
    return ddt.isel(dayofyear=slice(1, -1)).assign_coords(dayofyear=doy)


def run_heat_budget(
    lateral_path: Path,
    era5_path: Path,
    temp_path: Path,
    mld_path: Path,
    output_dir: Path,
    penetrative_sw: bool = True,
    clim_start: str = "1993-01-01",
    clim_end: str = "2020-12-31",
) -> None:
    """
    Calculate full, climatological, and anomalous ocean heat budgets and save to NetCDF.

    Parameters
    ----------
    lateral_path : Path
        Path to Reynolds-decomposed lateral heat flux NetCDF.
    era5_path : Path
        Path to ERA5 surface heat flux NetCDF (`net_heat`, `ssrd`).
    temp_path : Path
        Path to detrended GLORYS 3-D temperature NetCDF (`thetao`).
    mld_path : Path
        Path to GLORYS MLD NetCDF (`mlotst`).
    output_dir : Path
        Directory where output NetCDF files will be saved.
    penetrative_sw : bool, optional
        If True, subtract shortwave radiation penetrating below MLD (default: True).
    clim_start : str, optional
        Climatology baseline start date (default: "1993-01-01").
    clim_end : str, optional
        Climatology baseline end date (default: "2020-12-31").
    """
    with (
        xr.open_dataset(lateral_path) as fl,
        xr.open_dataset(era5_path) as raw_fa,
        xr.open_dataset(temp_path) as raw_ds,
        xr.open_dataset(mld_path) as raw_ml,
    ):
        fa = raw_fa.rename({"valid_time": "time", "latitude": "lat", "longitude": "lon"})
        fa = fa.sortby(["lat", "lon"]).interp(lat=raw_ml["lat"], lon=raw_ml["lon"], method="linear")
        fa = fa.reindex(time=fl["time"])
        ds = raw_ds.reindex(time=fl["time"]).sel(depth=fl["depth"], method="nearest")
        ml = raw_ml.reindex(time=fl["time"])

        weights = cell_area_weights(ml["lat"], ml["lon"])
        h = ml["mlotst"]
        theta_box_full = area_weighted_mean(ds["thetao"], weights)

        # Effective surface heat flux
        q_eff = fa["net_heat"]
        if penetrative_sw:
            sw_net = fa["ssrd"] * (1.0 - ALBEDO)
            q_bml = sw_net * np.exp(-h / KD_EFOLD)
            q_eff = q_eff - q_bml

        q_local_full = local_surface_heating(q_eff, h)

        # 1. Full heat budget
        l_full = fl["tendency_total_Cday"]
        q_full = mask_and_average(q_local_full, h, fl["depth"], weights)
        dt_dt_full = theta_box_full.differentiate("time", datetime_unit="D")
        r_full = dt_dt_full - (l_full + q_full)

        full_out = xr.Dataset({
            "total_heat": dt_dt_full,
            "L": l_full,
            "Q_net": q_full,
            "residual": r_full,
        })

        # 2. Climatology and anomalies
        q_clim_local = compute_climatology(q_local_full, clim_start, clim_end)
        q_anom_local = remove_climatology(q_local_full, q_clim_local)

        theta_clim = compute_climatology(theta_box_full, clim_start, clim_end)
        theta_anom = remove_climatology(theta_box_full, theta_clim)
        h_clim = compute_climatology(h, clim_start, clim_end)

        # 3. Climatological heat budget
        f_mean = fl["tendency_mean_Cday"].groupby("time.dayofyear").mean("time")
        f_eddy_clim = fl["tendency_nonlinear_clim_Cday"]
        q_clim = mask_and_average(q_clim_local, h_clim, fl["depth"], weights, time_dim="dayofyear")
        dt_dt_clim = cyclic_derivative(theta_clim)
        r_clim = dt_dt_clim - (f_mean + f_eddy_clim + q_clim)

        clim_out = xr.Dataset({
            "total_heat": dt_dt_clim,
            "F_mean": f_mean,
            "F_eddy": f_eddy_clim,
            "Q_net": q_clim,
            "residual": r_clim,
        })

        # 4. Anomalous heat budget
        f_dyn = fl["tendency_dynamic_Cday"]
        f_thermo = fl["tendency_thermo_Cday"]
        f_eddy = fl["tendency_nonlinear_anom_Cday"]
        q_anom = mask_and_average(q_anom_local, h, fl["depth"], weights)
        dt_dt_anom = theta_anom.differentiate("time", datetime_unit="D")
        r_anom = dt_dt_anom - (f_dyn + f_thermo + f_eddy + q_anom)

        anom_out = xr.Dataset({
            "total_heat": dt_dt_anom,
            "F_dyn": f_dyn,
            "F_thermo": f_thermo,
            "F_eddy": f_eddy,
            "Q_net": q_anom,
            "residual": r_anom,
        })

        output_dir.mkdir(parents=True, exist_ok=True)
        full_out.to_netcdf(output_dir / "heat_budget_full.nc")
        clim_out.to_netcdf(output_dir / "heat_budget_clim.nc")
        anom_out.to_netcdf(output_dir / "heat_budget_anom.nc")
        print(f"[INFO] Saved heat budget outputs to: {output_dir}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Depth-resolved ocean heat budget calculation.")
    parser.add_argument(
        "--lateral",
        type=Path,
        default=BASE_DIR / "data/outputs/lateral_heat_flux_glorys.nc",
        help="Path to Reynolds-decomposed lateral heat flux NetCDF.",
    )
    parser.add_argument(
        "--era5",
        type=Path,
        default=BASE_DIR / "data/outputs/heat_flux_full_era5.nc",
        help="Path to ERA5 surface heat flux NetCDF.",
    )
    parser.add_argument(
        "--temp",
        type=Path,
        default=BASE_DIR / "data/oceans/glorys_3d_230m_full_detr_stl.nc",
        help="Path to detrended GLORYS 3-D potential temperature NetCDF.",
    )
    parser.add_argument(
        "--mld",
        type=Path,
        default=BASE_DIR / "data/oceans/glorys_mld_3d.nc",
        help="Path to GLORYS MLD NetCDF.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "data/outputs",
        help="Output directory for heat budget NetCDF files.",
    )
    parser.add_argument(
        "--no-penetrative-sw",
        action="store_true",
        help="Disable shortwave radiation penetration loss below MLD.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    t0 = time.time()
    args = parse_args()
    run_heat_budget(
        lateral_path=args.lateral,
        era5_path=args.era5,
        temp_path=args.temp,
        mld_path=args.mld,
        output_dir=args.output_dir,
        penetrative_sw=not args.no_penetrative_sw,
    )
    print(f"[INFO] Elapsed time: {(time.time() - t0) / 60:.1f} min")
