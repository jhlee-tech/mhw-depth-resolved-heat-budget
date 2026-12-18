"""
STL Detrending for 3-D GLORYS Ocean Reanalysis Variables.

Removes the long-term nonlinear trend from daily 3-D ocean variables
(potential temperature `thetao`, zonal velocity `uo`, meridional velocity `vo`,
and salinity `so`) using Seasonal-Trend decomposition using LOESS (STL).

Usage:
    python 02_stl_detrending_glorys.py \
        --input data/oceans/glorys_3d_230m_full.nc \
        --output data/oceans/glorys_3d_230m_full_detr_stl.nc \
        --n-workers 4
"""

import argparse
import os
import time
import warnings
from pathlib import Path

import numpy as np
import xarray as xr
from dask.distributed import Client
from statsmodels.tsa.seasonal import STL

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent
TARGET_VARS = ["thetao", "uo", "vo", "so"]


def compute_stl_trend(series: np.ndarray) -> np.ndarray:
    """
    Estimate the long-term STL trend component for a 1-D daily time series.

    Parameters
    ----------
    series : np.ndarray
        1-D daily time series array.

    Returns
    -------
    np.ndarray
        Estimated STL trend array (NaN-filled if input contains any NaN).
    """
    if np.isnan(series).any():
        return np.full_like(series, np.nan, dtype=np.float64)

    stl = STL(
        series.astype(np.float64),
        period=365,
        seasonal=365,
        trend=11 * 365,
        trend_jump=400,
        seasonal_jump=30,
    )
    return stl.fit().trend.astype(np.float64)


def detrend_glorys(
    input_path: Path,
    output_path: Path,
    n_workers: int = 4,
    threads_per_worker: int = 2,
) -> None:
    """
    Apply grid-wise STL detrending to 3-D GLORYS ocean reanalysis data.

    Parameters
    ----------
    input_path : Path
        Path to the input NetCDF file containing `thetao`, `uo`, `vo`, `so`.
    output_path : Path
        Path where the detrended NetCDF file will be saved.
    n_workers : int, optional
        Number of Dask worker processes (default: 4).
    threads_per_worker : int, optional
        Number of threads per Dask worker (default: 2).
    """
    with xr.open_dataset(input_path, engine="h5netcdf") as raw_ds:
        avail_vars = [v for v in TARGET_VARS if v in raw_ds.data_vars]
        ds = raw_ds[avail_vars].chunk({"time": -1})
        print(f"[INFO] Loaded dataset: {input_path} (variables: {avail_vars})")

        trend = xr.apply_ufunc(
            compute_stl_trend,
            ds,
            input_core_dims=[["time"]],
            output_core_dims=[["time"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.float64],
        )

        print(f"[INFO] Running STL decomposition with {n_workers} worker(s)...")
        with Client(n_workers=n_workers, threads_per_worker=threads_per_worker):
            trend = trend.compute()

        trend = trend.transpose(*ds.dims)
        detrended = (ds - trend).astype(np.float32).chunk({"time": 30})

        output_path.parent.mkdir(parents=True, exist_ok=True)
        detrended.to_netcdf(output_path, engine="h5netcdf")
        print(f"[INFO] Saved detrended dataset: {output_path}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="STL detrending for 3-D GLORYS data.")
    parser.add_argument(
        "--input",
        type=Path,
        default=BASE_DIR / "data/oceans/glorys_3d_230m_full.nc",
        help="Input GLORYS NetCDF path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "data/oceans/glorys_3d_230m_full_detr_stl.nc",
        help="Output detrended NetCDF path.",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=4,
        help="Number of Dask workers (default: 4).",
    )
    parser.add_argument(
        "--threads-per-worker",
        type=int,
        default=2,
        help="Threads per Dask worker (default: 2).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    t0 = time.time()
    args = parse_args()
    detrend_glorys(
        args.input,
        args.output,
        n_workers=args.n_workers,
        threads_per_worker=args.threads_per_worker,
    )
    print(f"[INFO] Elapsed time: {(time.time() - t0) / 60:.1f} min")
