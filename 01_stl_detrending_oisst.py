"""
STL Detrending for NOAA OISST v2.1 Sea Surface Temperature (SST).

Removes the long-term nonlinear trend from daily SST time series at each grid
cell using Seasonal-Trend decomposition using LOESS (STL) while preserving the
time-mean reference level.

Usage:
    python 01_stl_detrending_oisst.py \
        --input data/oceans/oisst_seatemp_full.nc \
        --output data/oceans/oisst_seatemp_full_detr_stl.nc \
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
        trend_jump=30,
        seasonal_jump=30,
        robust=False,
    )
    return stl.fit().trend.astype(np.float64)


def detrend_oisst(input_path: Path, output_path: Path, n_workers: int = 4) -> None:
    """
    Apply grid-wise STL detrending to an OISST NetCDF dataset.

    Parameters
    ----------
    input_path : Path
        Path to the input NetCDF file containing variable `sst`.
    output_path : Path
        Path where the detrended NetCDF file will be saved.
    n_workers : int, optional
        Number of Dask worker processes (default: 4).
    """
    with xr.open_dataset(input_path, engine="h5netcdf") as ds:
        sst = ds["sst"].chunk({"lat": 4, "lon": 4, "time": -1})
        print(f"[INFO] Loaded dataset: {input_path}")

        trend = xr.apply_ufunc(
            compute_stl_trend,
            sst,
            input_core_dims=[["time"]],
            output_core_dims=[["time"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[np.float64],
        )

        print(f"[INFO] Running STL decomposition with {n_workers} worker(s)...")
        with Client(n_workers=n_workers):
            trend = trend.compute()

        ref = trend.mean("time")
        detrended = (sst - trend + ref).astype(np.float32)
        detrended.name = "sst"
        detrended = detrended.chunk({"time": 30, "lat": 20, "lon": 20})

        output_path.parent.mkdir(parents=True, exist_ok=True)
        detrended.to_netcdf(output_path, engine="h5netcdf")
        print(f"[INFO] Saved detrended dataset: {output_path}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="STL detrending for OISST SST data.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Input NetCDF path (if omitted, processes default full and anomaly files).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output NetCDF path (required when --input is provided).",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=4,
        help="Number of Dask workers (default: 4).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    t0 = time.time()
    args = parse_args()

    if args.input is not None:
        out = args.output or args.input.with_name(f"{args.input.stem}_detr_stl.nc")
        detrend_oisst(args.input, out, n_workers=args.n_workers)
    else:
        default_pairs = [
            (
                BASE_DIR / "data/oceans/oisst_seatemp_full.nc",
                BASE_DIR / "data/oceans/oisst_seatemp_full_detr_stl.nc",
            ),
            (
                BASE_DIR / "data/oceans/oisst_seatemp_anom.nc",
                BASE_DIR / "data/oceans/oisst_seatemp_anom_detr_stl.nc",
            ),
        ]
        for in_file, out_file in default_pairs:
            detrend_oisst(in_file, out_file, n_workers=args.n_workers)

    print(f"[INFO] Elapsed time: {(time.time() - t0) / 60:.1f} min")
