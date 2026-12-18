"""
K-Means Clustering of Marine Heatwave (MHW) Vertical Temperature Profiles.

Classifies warm-season (May-September, 1993-2025) MHW events into vertical
structure types using K-Means clustering on domain-averaged GLORYS potential
temperature anomalies over +/-30 days around each MHW peak date. Also evaluates
optimal cluster numbers (k = 2..10) via inertia and silhouette score, and
generates composite vertical profiles and depth-time evolution diagrams.

Usage:
    python 03_kmeans_clustering.py \
        --mhw-csv data/outputs/mhws_detr_128_131.5_36_38.5.csv \
        --theta-nc data/oceans/glorys_3d_230m_anom_detr_stl.nc \
        --output-dir fig \
        --k 4
"""

import argparse
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.gridspec import GridSpec
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent


def extract_event_windows(
    da: xr.DataArray,
    mhws: pd.DataFrame,
    max_day: int = 30,
) -> list[np.ndarray]:
    """
    Extract +/-`max_day` depth-time temperature anomaly windows around MHW peaks.

    Parameters
    ----------
    da : xr.DataArray
        2-D domain-mean temperature anomaly array with dims (time, depth).
    mhws : pd.DataFrame
        MHW catalog containing a `peak_date` column.
    max_day : int, optional
        Half-window length in days around each peak date (default: 30).

    Returns
    -------
    list[np.ndarray]
        List of 2-D arrays with shape (depth, 2 * max_day + 1).
    """
    peak_dates = pd.to_datetime(mhws["peak_date"])
    starts = (peak_dates - pd.Timedelta(days=max_day)).dt.strftime("%Y-%m-%d")
    ends = (peak_dates + pd.Timedelta(days=max_day)).dt.strftime("%Y-%m-%d")
    return [da.sel(time=slice(s, e)).values.T for s, e in zip(starts, ends)]


def bootstrap_ci(
    data: np.ndarray,
    n_boot: int = 1000,
    ci: float = 95.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute percentile bootstrap confidence intervals across events.

    Parameters
    ----------
    data : np.ndarray
        2-D array of shape (n_events, n_depth).
    n_boot : int, optional
        Number of bootstrap resamples (default: 1000).
    ci : float, optional
        Confidence level in percent (default: 95.0).
    seed : int, optional
        Random seed for reproducibility (default: 42).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Lower and upper confidence bound arrays of shape (n_depth,).
    """
    n_events = len(data)
    if n_events == 0:
        zeros = np.zeros(data.shape[1])
        return zeros, zeros
    if n_events == 1:
        return data[0], data[0]

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_events, size=(n_boot, n_events))
    boot_means = np.nanmean(data[idx], axis=1)
    lower = np.nanpercentile(boot_means, (100.0 - ci) / 2.0, axis=0)
    upper = np.nanpercentile(boot_means, 100.0 - (100.0 - ci) / 2.0, axis=0)
    return lower, upper


def run_clustering(
    mhw_csv: Path,
    theta_nc: Path,
    output_dir: Path,
    nifs_csv: Path | None = None,
    k: int = 4,
    max_day: int = 30,
) -> None:
    """
    Perform K-Means clustering on MHW vertical temperature profiles and plot results.

    Parameters
    ----------
    mhw_csv : Path
        Path to the MHW event catalog CSV file.
    theta_nc : Path
        Path to the detrended GLORYS 3-D temperature anomaly NetCDF file.
    output_dir : Path
        Directory where output figures will be saved.
    nifs_csv : Path | None, optional
        Optional path to NIFS observational composite CSV for validation overlay.
    k : int, optional
        Number of clusters (default: 4).
    max_day : int, optional
        Half-window length in days around each peak date (default: 30).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(mhw_csv)
    df["peak_date"] = pd.to_datetime(df["peak_date"])
    df = df[df["peak_date"].dt.month.isin([5, 6, 7, 8, 9])]
    df = df[df["peak_date"].dt.year.isin(range(1993, 2026))].reset_index(drop=True)

    with xr.open_dataset(theta_nc) as theta:
        anom = theta["thetao"].mean(dim=["lat", "lon"]).load()
        z = theta["depth"].values

    nifs = None
    if nifs_csv is not None and nifs_csv.exists():
        nifs = pd.read_csv(nifs_csv)
        nifs = nifs[nifs["depth"] <= 200]

    # Build feature matrix: (n_events, n_depth * n_time)
    arr = np.array(extract_event_windows(anom, df, max_day=max_day))
    n_samples, n_depth, n_time = arr.shape
    x_flat = arr.reshape(n_samples, -1)

    # Evaluate k = 2..10
    k_range = range(2, 11)
    inertias, sil_scores = [], []
    for k_val in k_range:
        km_eval = KMeans(n_clusters=k_val, init="k-means++", n_init=10, random_state=42)
        eval_labels = km_eval.fit_predict(x_flat)
        inertias.append(km_eval.inertia_)
        sil_scores.append(silhouette_score(x_flat, eval_labels))

    # Final K-Means clustering and deterministic ordering by mean anomaly (descending)
    km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
    raw_labels = km.fit_predict(x_flat)
    cluster_means = [x_flat[raw_labels == i].mean() for i in range(k)]
    sorted_idx = np.argsort(cluster_means)[::-1]
    mapping = {int(sorted_idx[i]): i for i in range(k)}
    labels = np.array([mapping[int(lbl)] for lbl in raw_labels])

    t = np.arange(-max_day, max_day + 1)
    centers_2d = [
        x_flat[labels == i].mean(axis=0).reshape(n_depth, n_time)
        for i in range(k)
    ]

    df["cluster"] = labels
    print("\n=== Peak Dates per Cluster ===")
    for i in range(k):
        dates_i = df.loc[df["cluster"] == i, "peak_date"].dt.strftime("%Y-%m-%d").tolist()
        print(f"[Cluster {i + 1}] (n={len(dates_i)}): {', '.join(dates_i)}")

    counts = df["cluster"].value_counts().sort_index()
    default_names = {
        4: [
            f"Subsurface-\nintensified (n={counts.get(0, 0)})",
            f"Deep (n={counts.get(1, 0)})",
            f"Shallow (n={counts.get(2, 0)})",
            f"Subsurface-\nreversed (n={counts.get(3, 0)})",
        ],
        3: [
            f"Deep (n={counts.get(0, 0)})",
            f"Shallow (n={counts.get(1, 0)})",
            f"Subsurface-\nreversed (n={counts.get(2, 0)})",
        ],
    }
    titles = default_names.get(k, [f"Cluster {i + 1} (n={counts.get(i, 0)})" for i in range(k)])
    cluster_colors = ["firebrick", "darkorange", "seagreen", "royalblue"][:k]
    cluster_to_type = {0: "inte", 1: "deep", 2: "shal", 3: "reve"}

    # (1) Composite vertical profiles (+/-30-day mean)
    fig_prof, axes_prof = plt.subplots(1, k, figsize=(5 * k, 8), sharey=True)
    axes_prof = np.atleast_1d(axes_prof)

    for i in range(k):
        ax = axes_prof[i]
        cluster_mean_time = np.nanmean(arr[labels == i], axis=2)
        if len(cluster_mean_time) > 0:
            prof_mean = np.nanmean(cluster_mean_time, axis=0)
            prof_lo, prof_hi = bootstrap_ci(cluster_mean_time, n_boot=1000, ci=95.0)
            ax.plot(prof_mean, z, color=cluster_colors[i % len(cluster_colors)], lw=3, label="GLORYS")
            ax.fill_betweenx(z, prof_lo, prof_hi, color=cluster_colors[i % len(cluster_colors)], alpha=0.3)

        if nifs is not None and k == 4:
            nifs_sub = nifs[nifs["mhw_type"] == cluster_to_type[i]]
            if not nifs_sub.empty:
                xerr = [
                    nifs_sub["temp_anom"] - nifs_sub["ci_lower"],
                    nifs_sub["ci_upper"] - nifs_sub["temp_anom"],
                ]
                ax.errorbar(
                    nifs_sub["temp_anom"], nifs_sub["depth"], xerr=xerr,
                    fmt="o", color="gray", ecolor="gray", capsize=8, ms=10,
                    mec="k", mew=2, elinewidth=3, capthick=3, clip_on=False,
                    zorder=4, label="NIFS",
                )

        ax.axvline(0, color="k", ls="--", lw=2)
        ax.axhline(0, color="k", ls="--", lw=2)
        ax.set_ylim(205, -5)
        ax.set_xlim(-3.5, 3.5)
        ax.set_xticks([-2, 0, 2])
        ax.set_xlabel(r"$\overline{\theta^\prime}$ [$^\circ$C]", fontsize=24)
        ax.set_title(f"({chr(97 + i)}) {titles[i]}", fontsize=22, loc="left")
        ax.spines[:].set_linewidth(2)
        ax.tick_params(length=10, width=2, labelsize=20)
        ax.grid(True, linestyle="--", alpha=0.6)

    axes_prof[0].set_ylabel("Depth [m]", fontsize=24)
    axes_prof[0].legend(fontsize=18, loc="lower left", frameon=False)
    fig_prof.tight_layout()
    fig_prof.savefig(output_dir / "kmeans_composite_profiles.jpg", dpi=300, bbox_inches="tight")
    plt.close(fig_prof)

    # (2) Optimal k evaluation (Inertia & Silhouette Score)
    fig_eval, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()
    l1 = ax1.plot(k_range, inertias, "bo-", label="Inertia (Elbow)")
    l2 = ax2.plot(k_range, sil_scores, "ro-", label="Silhouette Score")
    ax1.set_xlabel("Number of clusters (k)", fontsize=14)
    ax1.set_ylabel("Inertia", color="b", fontsize=14)
    ax2.set_ylabel("Silhouette Score", color="r", fontsize=14)
    lines = l1 + l2
    ax1.legend(lines, [ln.get_label() for ln in lines], fontsize=14, loc="upper right")
    ax1.grid(ls="--")
    ax1.set_title("K-Means: Optimal k Evaluation")
    fig_eval.tight_layout()
    fig_eval.savefig(output_dir / "kmeans_optimal_k.jpg", dpi=300, bbox_inches="tight")
    plt.close(fig_eval)

    # (3) Composite depth-time evolution
    levels = np.arange(-1.5, 1.55, 0.1)
    nrows, ncols = (2, 2) if k == 4 else (1, k)
    fig_cont = plt.figure(figsize=(8 * ncols, 6 * nrows))
    gs = GridSpec(nrows, ncols, wspace=0.12, hspace=0.3)

    axes_cont = []
    for i in range(k):
        row, col = divmod(i, ncols)
        ax = fig_cont.add_subplot(gs[row, col])
        im = ax.contourf(t, z, centers_2d[i], cmap="RdBu_r", levels=levels, vmin=-1.5, vmax=1.5, extend="both")
        ax.set_ylim(200, 0)
        ax.axvline(0, c="k", ls="--", lw=2)
        ax.set_title(f"({chr(97 + i)}) {titles[i]}", fontsize=22, loc="left")
        if col == 0:
            ax.set_ylabel("Depth [m]", fontsize=22)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
        if row == nrows - 1:
            ax.set_xlabel("Days from MHW peak", fontsize=22)
        ax.spines[:].set_linewidth(2)
        ax.tick_params(length=10, width=2, labelsize=18)
        ax.xaxis.set_major_locator(plt.MultipleLocator(10))
        axes_cont.append(ax)

    fig_cont.subplots_adjust(right=0.88)
    cbar_ax = fig_cont.add_axes([0.90, 0.15, 0.02, 0.7])
    cbar = fig_cont.colorbar(im, cax=cbar_ax, orientation="vertical")
    cbar.set_label(r"Mean $\theta^\prime$ [$^\circ$C]", fontsize=24)
    cbar.ax.tick_params(labelsize=18)
    cbar.ax.set_yticks(np.arange(-1.5, 1.55, 0.5))
    fig_cont.savefig(output_dir / "kmeans_depth_time_evolution.jpg", dpi=300, bbox_inches="tight")
    plt.close(fig_cont)

    print(f"[INFO] Saved clustering figures to: {output_dir}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="K-Means clustering of MHW vertical profiles.")
    parser.add_argument(
        "--mhw-csv",
        type=Path,
        default=BASE_DIR / "data/outputs/mhws_detr_128_131.5_36_38.5.csv",
        help="Path to MHW event catalog CSV.",
    )
    parser.add_argument(
        "--theta-nc",
        type=Path,
        default=BASE_DIR / "data/oceans/glorys_3d_230m_anom_detr_stl.nc",
        help="Path to detrended GLORYS 3-D temperature anomaly NetCDF.",
    )
    parser.add_argument(
        "--nifs-csv",
        type=Path,
        default=BASE_DIR / "data/outputs/composite_anom_by_depth_nifs.csv",
        help="Optional path to NIFS composite observation CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BASE_DIR / "fig",
        help="Output directory for figures.",
    )
    parser.add_argument("--k", type=int, default=4, help="Number of clusters (default: 4).")
    parser.add_argument("--max-day", type=int, default=30, help="Half-window in days (default: 30).")
    return parser.parse_args()


if __name__ == "__main__":
    t0 = time.time()
    args = parse_args()
    run_clustering(
        mhw_csv=args.mhw_csv,
        theta_nc=args.theta_nc,
        output_dir=args.output_dir,
        nifs_csv=args.nifs_csv,
        k=args.k,
        max_day=args.max_day,
    )
    print(f"[INFO] Elapsed time: {time.time() - t0:.2f} s")
