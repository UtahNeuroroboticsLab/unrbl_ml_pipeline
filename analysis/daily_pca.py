"""Fit a covariance PCA per KDF recording date and visualize aligned movement prompts.

Run with the project's Python environment. Each YYMMDD/pca.npz contains
components (PC by feature), feature_mean, explained_variance and
explained_variance_ratio for the full fit. scores contains the first three
PCs (or fewer if unavailable). Its rows align with kinematics and nip_time.
For recording i, file_offsets[i]:file_offsets[i+1] indexes its original rows.
Browse the daily plots in filename order under summary/YYYY-MM-DD.png.
PC3 views have suffixes _PC1-PC3 and _PC2-PC3.
"""

import argparse
import shutil
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from sklearn.decomposition import PCA

from unrbl_ml_pipeline.training.preprocessing.load_kdf import read_kdf_cob, recording_date

ROOT = Path(__file__).resolve().parents[1]
# MATLAB gem blues and warm colors, with a neutral midpoint for zero prompt.
PROMPT_CMAP = LinearSegmentedColormap.from_list(
    "signed_gem", ["#1171BE", "#2FBEEF", "#C7C7C7", "#EDB120", "#DD5400"], N=257
)


def kdfs_by_date(data_dir):
    """Group KDF paths by their embedded save date, then order by save time."""
    groups = defaultdict(list)
    for path in data_dir.rglob("*"):
        if path.suffix.lower() == ".kdf" and path.is_file():
            day = recording_date(path)
            if day is None:
                raise ValueError(f"Missing or invalid recording timestamp in {path}")
            groups[day].append(path)
    if not groups:
        raise FileNotFoundError(f"No KDFs found in {data_dir}")
    return OrderedDict(
        (day, sorted(groups[day], key=lambda p: (p.stem[-15:], p)))
        for day in sorted(groups)
    )


def plot_prompts(path, day, scores, prompts, variance, pair=(0, 1)):
    x_pc, y_pc = pair
    fig = Figure(figsize=(11, 7), layout="constrained")
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    scale = max(1, np.max(np.abs(prompts)))
    for col, ax in enumerate(axes.flat):
        # Draw nonzero prompts last so rest samples do not obscure movement.
        order = np.argsort(np.abs(prompts[:, col]), kind="stable")
        points = ax.scatter(scores[order, x_pc], scores[order, y_pc], c=prompts[order, col],
                            cmap=PROMPT_CMAP, vmin=-scale, vmax=scale, s=3, linewidths=0)
        ax.set_title(f"DOF {col}")
    fig.colorbar(points, ax=axes.ravel().tolist(), label="Signed prompt value")
    fig.supxlabel(f"PC{x_pc + 1} score ({variance[x_pc]:.1%} of daily variance)")
    fig.supylabel(f"PC{y_pc + 1} score ({variance[y_pc]:.1%} of daily variance)")
    fig.suptitle(f"iEMG scores by movement prompt | {day.isoformat()}")
    fig.savefig(path, dpi=150)


def copy_summary_plot(plot_path, day, output_dir, suffix=""):
    summary_dir = output_dir / "summary"
    summary_dir.mkdir(exist_ok=True)
    shutil.copyfile(plot_path, summary_dir / f"{day.isoformat()}{suffix}.png")


def save_daily_plots(day, scores, prompts, variance, output_dir):
    folder = output_dir / day.strftime("%y%m%d")
    for pair, suffix in [((0, 1), ""), ((0, 2), "_PC1-PC3"), ((1, 2), "_PC2-PC3")]:
        if pair[1] < scores.shape[1]:
            path = folder / f"prompts{suffix}.png"
            plot_prompts(path, day, scores, prompts, variance, pair)
            copy_summary_plot(path, day, output_dir, suffix)


def analyze_day(day, paths, data_dir, output_dir):
    recordings = []
    for path in paths:
        features, targets, times = read_kdf_cob(path)
        if features.shape[1] != 496 or targets.shape[1] != 7:
            raise ValueError(f"{path}: expected 496 iEMG features and 7 kinematic columns")
        if not len(times) or not all(np.isfinite(a).all() for a in (features, targets, times)):
            raise ValueError(f"{path}: empty recording or non-finite data")
        recordings.append((features, targets, times))
    features, targets, times = (np.concatenate(parts) for parts in zip(*recordings))
    if len(features) < 2 or not np.any(features != features[0]):
        raise ValueError(f"{day}: PCA requires at least two samples with nonzero variance")
    model = PCA(svd_solver="full").fit(features.astype(np.float64))
    count = min(3, len(model.components_))
    scores = (features - model.mean_) @ model.components_[:count].T

    folder = output_dir / day.strftime("%y%m%d")
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "pca.npz", scores=scores, components=model.components_,
             feature_mean=model.mean_, explained_variance=model.explained_variance_,
             explained_variance_ratio=model.explained_variance_ratio_,
             kinematics=targets, nip_time=times,
             files=[str(p.relative_to(data_dir)) for p in paths],
             file_offsets=np.cumsum([0] + [len(rec[0]) for rec in recordings]))
    save_daily_plots(day, scores, targets[:, :6], model.explained_variance_ratio_, output_dir)
    print(f"{day}: {len(paths)} KDFs, {len(scores)} samples --> {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/training_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/analysis/PCA")
    args = parser.parse_args()
    for day, paths in kdfs_by_date(args.data_dir).items():
        analyze_day(day, paths, args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
