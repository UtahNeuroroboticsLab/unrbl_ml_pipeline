"""Fit a covariance PCA per KDF recording date and visualize aligned movement prompts.

Each recording contains a sequence of time samples. Each sample has 496 iEMG
features and a simultaneous movement prompt. Principal component analysis
(PCA) finds combinations of features that vary together. We learn those
combinations from the iEMG alone, then color each sample by its prompt.
Because each day has its own fit, PC1 can represent a different combination
of features on different days.

Run with the project's Python environment. Each YYMMDD/pca.npz contains
components (PC by feature), feature_mean, explained_variance and
explained_variance_ratio for the full fit. scores contains the first three
PCs (or fewer if unavailable). Its rows align with kinematics and nip_time.
For recording i, file_offsets[i]:file_offsets[i+1] indexes its original rows.
Browse the daily plots in filename order under summary/YYYY-MM-DD.png.
PC3 views have suffixes _PC1-PC3 and _PC2-PC3.
With at least four dates, summary/first_two_vs_last_two.png compares the
four endpoint days in a shared coordinate system. The companion CSV reports
angles between the PC axes learned independently on each early and late day.
"""

import argparse
import csv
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
    """Search data_dir recursively and return an OrderedDict of date to KDF paths.

    Keys are recording dates from the filenames. Each value lists that day's
    paths in save-time order. A copied file keeps its original recording date
    even if its filesystem timestamp changes. An unreadable date raises
    ValueError. A directory containing no KDF files raises FileNotFoundError.
    """
    groups = defaultdict(list)
    for path in data_dir.rglob("*"):
        if path.suffix.lower() == ".kdf" and path.is_file():
            day = recording_date(path)
            if day is None:
                raise ValueError(f"Missing or invalid recording timestamp in {path}")
            groups[day].append(path)
    if not groups:
        raise FileNotFoundError(f"No KDFs found in {data_dir}")
    # The last 15 characters of a valid stem are YYYYMMDD-HHMMSS. Sorting
    # that fixed-width text orders recordings by time even across subfolders.
    return OrderedDict(
        (day, sorted(groups[day], key=lambda p: (p.stem[-15:], p)))
        for day in sorted(groups)
    )


def scatter_prompt(ax, scores, pair, prompt, scale):
    """Plot one DOF's signed prompt at the selected PC coordinates for each sample."""
    # Draw larger prompts last so zero-prompt samples do not hide them.
    # Use the same row order for position and color to preserve alignment.
    order = np.argsort(np.abs(prompt), kind="stable")
    x_pc, y_pc = pair
    return ax.scatter(scores[order, x_pc], scores[order, y_pc], c=prompt[order],
                      cmap=PROMPT_CMAP, vmin=-scale, vmax=scale, s=3, linewidths=0)


def plot_prompts(path, day, scores, prompts, variance, pair=(0, 1)):
    """Write one six-panel scatter plot for the recording date day to path.

    scores has one row per sample and one column per saved PC. prompts has
    the same rows and six columns, one per movement degree of freedom (DOF).
    variance holds the fraction of daily iEMG variance captured by each PC.
    pair gives the zero-based score columns for the horizontal and vertical
    axes. For example, (0, 2) plots PC1 against PC3.
    """
    # basically x_pc, y_pc lets us choose and compare different PCs
    x_pc, y_pc = pair
    fig = Figure(figsize=(11, 7.9), layout="constrained")
    panels, footer = fig.subfigures(2, 1, height_ratios=[7, 0.9])
    axes = panels.subplots(2, 3, sharex=True, sharey=True)
    # All six panels use the same coordinates and symmetric color limits.
    # Gray means zero for the displayed DOF. Another DOF may still be active.
    scale = max(1, np.max(np.abs(prompts)))
    for col, ax in enumerate(axes.flat):
        points = scatter_prompt(ax, scores, pair, prompts[:, col], scale)
        ax.set_title(f"DOF {col}")
    panels.supxlabel(f"PC{x_pc + 1} score ({variance[x_pc]:.1%} of daily variance)")
    panels.supylabel(f"PC{y_pc + 1} score ({variance[y_pc]:.1%} of daily variance)")
    panels.suptitle(f"iEMG scores by movement prompt | {day.isoformat()}")
    add_prompt_key(footer, points, scale)
    fig.savefig(path, dpi=150)


def add_prompt_key(footer, points, scale):
    """Label the signed prompt scale below the figure's horizontal axis label."""
    # Use the scatter's color mapping so intermediate shades keep their values.
    key_axis = footer.add_axes([0.18, 0.52, 0.64, 0.18])
    key = footer.colorbar(points, cax=key_axis, orientation="horizontal")
    key.set_ticks([-scale, 0, scale], labels=[
        f"Negative prompt ({-scale:g})", "Zero prompt (0)", f"Positive prompt (+{scale:g})"
    ])
    key.set_label("Movement prompt for the DOF named in each panel")


def copy_summary_plot(plot_path, day, output_dir, suffix=""):
    """Copy a finished plot to output_dir/summary for browsing across dates.

    The ISO date sorts chronologically by filename. The optional suffix
    identifies the PC pair when the same day has several plots.
    """
    summary_dir = output_dir / "summary"
    summary_dir.mkdir(exist_ok=True)
    shutil.copyfile(plot_path, summary_dir / f"{day.isoformat()}{suffix}.png")


def save_daily_plots(day, scores, prompts, variance, output_dir):
    """Write the available PC pairs to the day's folder and the summary folder.

    Each view uses the same daily scores, six prompt columns and explained
    variance fractions. Only the choice of horizontal and vertical PC changes.
    """
    folder = output_dir / day.strftime("%y%m%d")
    for pair, suffix in [((0, 1), ""), ((0, 2), "_PC1-PC3"), ((1, 2), "_PC2-PC3")]:
        # A fit with only two samples has only two score columns. The larger
        # index in each pair tells us whether both columns are available.
        if pair[1] < scores.shape[1]:
            path = folder / f"prompts{suffix}.png"
            plot_prompts(path, day, scores, prompts, variance, pair)
            copy_summary_plot(path, day, output_dir, suffix)


def analyze_day(day, paths, data_dir, output_dir):
    """Pool one day's ordered KDF files, fit PCA, and save the results and plots.

    paths contains that day's files under data_dir. Each file contributes
    one observation per recorded sample, so longer recordings contribute
    more observations. output_dir/YYMMDD/pca.npz stores the fit and the
    information needed to trace every score back to a sample in a source file.
    """
    recordings = []
    for path in paths:
        # For T samples the reader returns shapes (T, 496), (T, 7), and (T,).
        # Row i in each array describes the same instant in this recording.
        features, targets, times = read_kdf_cob(path)
        if features.shape[1] != 496 or targets.shape[1] != 7:
            raise ValueError(f"{path}: expected 496 iEMG features and 7 kinematic columns")
        if not len(times) or not all(np.isfinite(a).all() for a in (features, targets, times)):
            raise ValueError(f"{path}: empty recording or non-finite data")
        recordings.append((features, targets, times))
    # zip groups like arrays across recordings. Concatenate stacks their rows
    # in file order, so the targets and timestamps still line up with the iEMG.
    features, targets, times = (np.concatenate(parts) for parts in zip(*recordings))
    if len(features) < 2 or not np.any(features != features[0]):
        raise ValueError(f"{day}: PCA requires at least two samples with nonzero variance")
    # PCA subtracts each feature's daily mean and retains its original scale.
    # The full singular value decomposition (SVD) finds perpendicular feature
    # directions, ranked by the sample variance along each direction.
    model = PCA(svd_solver="full").fit(features.astype(np.float64))
    count = min(3, len(model.components_))
    # Each component is a row of 496 weights. The transpose (.T) places one
    # component in each column. Matrix multiplication (@) then takes the
    # weighted sum of a sample's centered features for each PC. These sums
    # are its coordinates (scores) in the plots. If the input features all
    # use the same physical unit, the scores retain it. The PCA cannot tell
    # us whether the acquisition software stored those values in microvolts.
    scores = (features - model.mean_) @ model.components_[:count].T

    folder = output_dir / day.strftime("%y%m%d")
    folder.mkdir(parents=True, exist_ok=True)
    # Save all fitted directions and variances, plus scores for up to three
    # PCs. explained_variance is in squared feature units. Dividing each PC's
    # variance by total feature variance gives the unitless ratio on the axes.
    # file_offsets marks the row boundaries. For files of 100 and 80 samples,
    # offsets [0, 100, 180] give slices [0:100] and [100:180], respectively.
    np.savez(folder / "pca.npz", scores=scores, components=model.components_,
             feature_mean=model.mean_, explained_variance=model.explained_variance_,
             explained_variance_ratio=model.explained_variance_ratio_,
             kinematics=targets, nip_time=times,
             files=[str(p.relative_to(data_dir)) for p in paths],
             file_offsets=np.cumsum([0] + [len(rec[0]) for rec in recordings]))
    # Columns 0 through 5 hold the movement DOFs. The archive also preserves
    # the seventh, reserved column for anyone inspecting the original targets.
    save_daily_plots(day, scores, targets[:, :6], model.explained_variance_ratio_, output_dir)
    print(f"{day}: {len(paths)} KDFs, {len(scores)} samples --> {folder}", flush=True)


def compare_endpoint_days(groups, output_dir):
    """Compare the two earliest and two latest distinct dates in sorted groups.

    The PNG shows one point per sample using a single PCA fitted to all four
    days. The CSV answers a different question: how closely do the daily PC1
    and PC2 directions align across dates? It uses the daily fits already
    saved by analyze_day. Both comparisons assume identical feature ordering.
    """
    dates = list(groups)
    if len(dates) < 4:
        print("The first-two vs last-two comparison requires four distinct recording dates.")
        return
    selected = dates[:2] + dates[-2:]
    summary_dir = output_dir / "summary"
    daily_axes = {}
    feature_blocks = []
    prompt_blocks = []
    for day in selected:
        # The saved daily scores use day-specific means and weights. Go back
        # to the 496 features so that every day can use the same projection.
        # Read features and prompts together so row i of each block always
        # refers to the same instant, even when a day spans several KDFs.
        recordings = [read_kdf_cob(p) for p in groups[day]]
        feature_blocks.append(np.concatenate([features for features, _, _ in recordings]))
        prompt_blocks.append(np.concatenate([targets[:, :6] for _, targets, _ in recordings]))
        with np.load(output_dir / day.strftime("%y%m%d") / "pca.npz") as archive:
            daily_axes[day] = archive["components"][:2]

    # Stack in date order. One sample gets one vote, so longer days have more
    # influence. Centering once across the four days preserves differences in
    # their mean feature levels as well as variation within each day.
    pooled = np.concatenate(feature_blocks).astype(np.float64)
    shared = PCA(n_components=2, svd_solver="full").fit(pooled)
    fig = Figure(figsize=(16, 10.9), layout="constrained")
    # Reserve the bottom row for the legend. The shared PC1 label belongs to
    # the upper row so the two elements get separate space in the saved PNG.
    panels, footer = fig.subfigures(2, 1, height_ratios=[10, 0.9])
    axes = panels.subplots(4, 6, sharex=True, sharey=True)
    scale = max(1, max(np.max(np.abs(block)) for block in prompt_blocks))
    for i, (day, features, prompts) in enumerate(zip(selected, feature_blocks, prompt_blocks)):
        # Repeat each day's shared scores across its row. Each column colors
        # those same samples by a different DOF, preserving simultaneous cues.
        scores = shared.transform(features)
        period = "Early" if i < 2 else "Late"
        axes[i, 0].set_ylabel(f"{period} | {day.isoformat()}\n{len(scores):,} samples")
        for col, ax in enumerate(axes[i]):
            points = scatter_prompt(ax, scores, (0, 1), prompts[:, col], scale)
            if i == 0:
                ax.set_title(f"DOF {col}")
    pc1, pc2 = shared.explained_variance_ratio_
    panels.supxlabel(f"Shared PC1 score ({pc1:.1%} of pooled variance)")
    panels.supylabel(f"Shared PC2 score ({pc2:.1%} of pooled variance)")
    panels.suptitle("First two and last two recording days")
    add_prompt_key(footer, points, scale)
    fig.savefig(summary_dir / "first_two_vs_last_two.png", dpi=150)

    with (summary_dir / "first_two_vs_last_two.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["early_date", "late_date", "PC1_angle_degrees", "PC2_angle_degrees"])
        for early in selected[:2]:
            for late in selected[2:]:
                # Corresponding rows are unit vectors. Their dot product is
                # the cosine of their angle. A PC and its negative define the
                # same axis, so take the absolute value before converting to
                # degrees. Zero means aligned and 90 means perpendicular.
                cosines = np.sum(daily_axes[early] * daily_axes[late], axis=1)
                angles = np.degrees(np.arccos(np.clip(np.abs(cosines), 0, 1)))
                writer.writerow([early, late, *angles])


def main():
    """Read command-line paths and run an independent PCA for each recording day.

    From the repository root, run `.venv/bin/python analysis/daily_pca.py`.
    Use --data-dir and --output-dir to override the default locations.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/training_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/analysis/PCA")
    args = parser.parse_args()
    groups = kdfs_by_date(args.data_dir)
    for day, paths in groups.items():
        analyze_day(day, paths, args.data_dir, args.output_dir)
    compare_endpoint_days(groups, args.output_dir)


if __name__ == "__main__":
    main()
