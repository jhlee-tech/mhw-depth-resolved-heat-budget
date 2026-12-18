"""
Reynolds Decomposition of Lateral Ocean Heat Flux (GLORYS).

Computes depth-resolved lateral heat flux convergence across the four lateral
boundaries of the study box via line integration and decomposes the total flux
into four Reynolds components:
    - mean      : climatological velocity x climatological temperature
    - dynamic   : anomalous velocity x climatological temperature
    - thermo    : climatological velocity x anomalous temperature
    - nonlinear : anomalous velocity x anomalous temperature (and its anomaly)

Also optionally verifies net lateral volume transport conservation (Sv).

Usage:
    python 04_reynolds_decomposition_lateral_flux.py \
        --clim data/oceans/glorys_3d_230m_clim.nc \
        --anom data/oceans/glorys_3d_230m_anom_detr_stl.nc \
        --output data/outputs/lateral_heat_flux_glorys.nc
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
R_EARTH = 6371000.0
SECONDS_PER_DAY = 86400.0


def layer_thickness(depth: xr.DataArray) -> xr.DataArray:
    """
    Compute vertical layer thickness (m); the deepest layer reuses the adjacent spacing.

    Parameters
    ----------
    depth : xr.DataArray
        1-D depth coordinate array (m).

    Returns
    -------
    xr.DataArray
        Layer thickness array aligned with `depth`.
    """
    dz = depth.diff("depth")
    return xr.concat([dz, dz.isel(depth=-1)], dim="depth").assign_coords(depth=depth)


def wet_area_by_depth(theta: xr.DataArray, lat: xr.DataArray, lon: xr.DataArray) -> xr.DataArray:
    """
    Compute horizontal wet ocean area (m^2) at each depth level.

    Parameters
    ----------
    theta : xr.DataArray
        3-D or 4-D potential temperature array with dims (time, depth, lat, lon).
    lat : xr.DataArray
        1-D latitude coordinate (degrees north).
    lon : xr.DataArray
        1-D longitude coordinate (degrees east).

    Returns
    -------
    xr.DataArray
        1-D wet area profile along `depth` (m^2).
    """
    dlon = lon.diff("lon")
    dlon = xr.concat([dlon, dlon.isel(lon=-1)], dim="lon").assign_coords(lon=lon)
    dlat = lat.diff("lat")
    dlat = xr.concat([dlat, dlat.isel(lat=-1)], dim="lat").assign_coords(lat=lat)

    cell_area = (R_EARTH * np.cos(np.deg2rad(lat)) * np.deg2rad(dlon)) * (R_EARTH * np.deg2rad(dlat))
    wet_mask = theta.isel(time=0).notnull()
    return (cell_area * wet_mask).sum(dim=["lat", "lon"])


def meridional_wall_integral(
    theta_wall: xr.DataArray,
    v_wall: xr.DataArray,
    lon: xr.DataArray,
    sign: float,
) -> xr.DataArray:
    """
    Integrate lateral heat flux across a southern (+1) or northern (-1) wall.

    Parameters
    ----------
    theta_wall : xr.DataArray
        Temperature along the zonal boundary (degC).
    v_wall : xr.DataArray
        Meridional velocity along the zonal boundary (m/s).
    lon : xr.DataArray
        1-D longitude coordinate (degrees east).
    sign : float
        +1 for southern boundary (inflow for v > 0), -1 for northern boundary.

    Returns
    -------
    xr.DataArray
        Line-integrated heat flux with dims (time, depth) in degC * m^2 / s.
    """
    dlon = lon.diff("lon")
    dlon_full = xr.concat([dlon, dlon.isel(lon=-1)], dim="lon").assign_coords(lon=lon)
    dx = R_EARTH * np.cos(np.deg2rad(float(v_wall.lat))) * np.deg2rad(dlon_full)
    return (sign * theta_wall * v_wall * dx).sum(dim="lon", skipna=True)


def zonal_wall_integral(
    theta_wall: xr.DataArray,
    u_wall: xr.DataArray,
    lat: xr.DataArray,
    sign: float,
) -> xr.DataArray:
    """
    Integrate lateral heat flux across a western (+1) or eastern (-1) wall.

    Parameters
    ----------
    theta_wall : xr.DataArray
        Temperature along the meridional boundary (degC).
    u_wall : xr.DataArray
        Zonal velocity along the meridional boundary (m/s).
    lat : xr.DataArray
        1-D latitude coordinate (degrees north).
    sign : float
        +1 for western boundary (inflow for u > 0), -1 for eastern boundary.

    Returns
    -------
    xr.DataArray
        Line-integrated heat flux with dims (time, depth) in degC * m^2 / s.
    """
    dlat = lat.diff("lat")
    dlat_full = xr.concat([dlat, dlat.isel(lat=-1)], dim="lat").assign_coords(lat=lat)
    dy = R_EARTH * np.deg2rad(dlat_full)
    return (sign * theta_wall * u_wall * dy).sum(dim="lat", skipna=True)


def lateral_flux_line_integral(
    theta: xr.DataArray,
    u: xr.DataArray,
    v: xr.DataArray,
    lat: xr.DataArray,
    lon: xr.DataArray,
) -> xr.DataArray:
    """
    Sum lateral heat flux line integrals across all four box boundaries.

    Parameters
    ----------
    theta : xr.DataArray
        Temperature field (degC).
    u : xr.DataArray
        Zonal velocity field (m/s).
    v : xr.DataArray
        Meridional velocity field (m/s).
    lat : xr.DataArray
        1-D latitude coordinate.
    lon : xr.DataArray
        1-D longitude coordinate.

    Returns
    -------
    xr.DataArray
        Net lateral heat flux convergence with dims (time, depth) in degC * m^2 / s.
    """
    south = meridional_wall_integral(theta.isel(lat=0), v.isel(lat=0), lon, sign=+1.0)
    north = meridional_wall_integral(theta.isel(lat=-1), v.isel(lat=-1), lon, sign=-1.0)
    west = zonal_wall_integral(theta.isel(lon=0), u.isel(lon=0), lat, sign=+1.0)
    east = zonal_wall_integral(theta.isel(lon=-1), u.isel(lon=-1), lat, sign=-1.0)
    return south + north + west + east


def calculate_net_volume_transport(
    u: xr.DataArray,
    v: xr.DataArray,
    lat: xr.DataArray,
    lon: xr.DataArray,
    depth: xr.DataArray,
) -> xr.DataArray:
    """
    Compute depth-integrated net lateral volume transport (m^3/s) into the box.

    Parameters
    ----------
    u : xr.DataArray
        Zonal velocity (m/s).
    v : xr.DataArray
        Meridional velocity (m/s).
    lat : xr.DataArray
        1-D latitude coordinate.
    lon : xr.DataArray
        1-D longitude coordinate.
    depth : xr.DataArray
        1-D depth coordinate (m).

    Returns
    -------
    xr.DataArray
        Time series of net lateral volume transport (m^3/s).
    """
    dz = layer_thickness(depth)
    dlon = xr.concat([lon.diff("lon"), lon.diff("lon").isel(lon=-1)], dim="lon").assign_coords(lon=lon)
    dlat = xr.concat([lat.diff("lat"), lat.diff("lat").isel(lat=-1)], dim="lat").assign_coords(lat=lat)

    dx_s = R_EARTH * np.cos(np.deg2rad(float(lat.isel(lat=0)))) * np.deg2rad(dlon)
    dx_n = R_EARTH * np.cos(np.deg2rad(float(lat.isel(lat=-1)))) * np.deg2rad(dlon)
    dy = R_EARTH * np.deg2rad(dlat)

    vol_s = (v.isel(lat=0) * dx_s * dz).sum(dim=["lon", "depth"], skipna=True)
    vol_n = (-v.isel(lat=-1) * dx_n * dz).sum(dim=["lon", "depth"], skipna=True)
    vol_w = (u.isel(lon=0) * dy * dz).sum(dim=["lat", "depth"], skipna=True)
    vol_e = (-u.isel(lon=-1) * dy * dz).sum(dim=["lat", "depth"], skipna=True)
    return vol_s + vol_n + vol_w + vol_e


def run_reynolds_decomposition(
    clim_path: Path,
    anom_path: Path,
    output_path: Path,
    full_path: Path | None = None,
    clim_start: str = "1993-01-01",
    clim_end: str = "2020-12-31",
) -> None:
    """
    Decompose lateral heat flux into Reynolds components and save to NetCDF.

    Parameters
    ----------
    clim_path : Path
        Path to daily climatology NetCDF (`thetao`, `uo`, `vo` indexed by `dayofyear`).
    anom_path : Path
        Path to detrended anomaly NetCDF (`thetao`, `uo`, `vo`).
    output_path : Path
        Output NetCDF path.
    full_path : Path | None, optional
        Optional full velocity NetCDF path for net volume transport diagnostics.
    clim_start : str, optional
        Start date of climatological baseline for nonlinear term (default: "1993-01-01").
    clim_end : str, optional
        End date of climatological baseline for nonlinear term (default: "2020-12-31").
    """
    with xr.open_dataset(clim_path) as raw_clim, xr.open_dataset(anom_path) as raw_anom:
        clim = raw_clim.sel(depth=slice(0, 230))
        anom = raw_anom.sel(depth=slice(0, 230))
        doy = anom.time.dt.dayofyear
        clim_matched = clim.sel(dayofyear=doy).drop_vars("dayofyear").assign_coords(time=anom.time)

        wet_area = wet_area_by_depth(anom.thetao, anom.lat, anom.lon)

        combos = {
            "mean": (clim_matched.thetao, clim_matched.uo, clim_matched.vo),
            "dynamic": (clim_matched.thetao, anom.uo, anom.vo),
            "thermo": (anom.thetao, clim_matched.uo, clim_matched.vo),
            "nonlinear": (anom.thetao, anom.uo, anom.vo),
        }
        line_integrals = {
            name: lateral_flux_line_integral(th, u, v, anom.lat, anom.lon)
            for name, (th, u, v) in combos.items()
        }
        line_integrals["total"] = (
            line_integrals["mean"]
            + line_integrals["dynamic"]
            + line_integrals["thermo"]
            + line_integrals["nonlinear"]
        )

        # Climatology and anomaly of the nonlinear eddy heat flux
        nonlin_ref = line_integrals["nonlinear"].sel(time=slice(clim_start, clim_end))
        nonlin_clim = nonlin_ref.groupby("time.dayofyear").mean(dim="time")
        line_integrals["nonlinear_anom"] = line_integrals["nonlinear"].groupby("time.dayofyear") - nonlin_clim

        li = xr.Dataset(line_integrals)
        tendency = (li / wet_area) * SECONDS_PER_DAY

        out = xr.Dataset({
            **{f"lineintegral_{k}_Cm2s": v for k, v in li.data_vars.items()},
            **{f"tendency_{k}_Cday": v for k, v in tendency.data_vars.items()},
            "lineintegral_nonlinear_clim_Cm2s": nonlin_clim,
            "tendency_nonlinear_clim_Cday": (nonlin_clim / wet_area) * SECONDS_PER_DAY,
        })

        output_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_netcdf(output_path, engine="h5netcdf")
        print(f"[INFO] Saved lateral heat flux decomposition: {output_path}")

        # Closure check
        recalc = (
            out.lineintegral_mean_Cm2s
            + out.lineintegral_dynamic_Cm2s
            + out.lineintegral_thermo_Cm2s
            + out.lineintegral_nonlinear_Cm2s
        )
        max_err = float(np.abs(recalc - out.lineintegral_total_Cm2s).max())
        print(f"[INFO] Reynolds closure max absolute error: {max_err:.3e} degC m^2/s")

    if full_path is not None and full_path.exists():
        with xr.open_dataset(full_path) as full:
            net_vol = calculate_net_volume_transport(full.uo, full.vo, full.lat, full.lon, full.depth) / 1e6
            print(
                f"[INFO] Net lateral volume transport (mean +/- std): "
                f"{net_vol.mean().item():.3e} +/- {net_vol.std().item():.3e} Sv"
            )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Reynolds decomposition of lateral ocean heat flux.")
    parser.add_argument(
        "--clim",
        type=Path,
        default=BASE_DIR / "data/oceans/glorys_3d_230m_clim.nc",
        help="Path to GLORYS climatology NetCDF.",
    )
    parser.add_argument(
        "--anom",
        type=Path,
        default=BASE_DIR / "data/oceans/glorys_3d_230m_anom_detr_stl.nc",
        help="Path to GLORYS detrended anomaly NetCDF.",
    )
    parser.add_argument(
        "--full",
        type=Path,
        default=BASE_DIR / "data/oceans/glorys_3d_230m_full_detr_stl.nc",
        help="Optional path to GLORYS full field NetCDF for volume transport check.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "data/outputs/lateral_heat_flux_glorys.nc",
        help="Output NetCDF path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    t0 = time.time()
    args = parse_args()
    run_reynolds_decomposition(
        clim_path=args.clim,
        anom_path=args.anom,
        output_path=args.output,
        full_path=args.full,
    )
    print(f"[INFO] Elapsed time: {(time.time() - t0) / 60:.1f} min")
