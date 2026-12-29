#!/usr/bin/env python3
"""
thesis_eval_tools.py

Helper script for thesis experiments:
  1) OBB detector error characterization against GT-projected OBBs
  2) synthetic OBB datasets generated from GT projection
  3) batch-running offline EKF models
  4) plotting several run CSVs in the same figures

Run after sourcing your ROS2 workspace:
  source install/setup.bash
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt


def import_auv_modules():
    try:
        from auv_state_estimation.measurement_model import MeasurementModel
        from auv_state_estimation.geometry_utils import wrap
        return MeasurementModel, wrap
    except Exception as e:
        print(
            "\nCould not import auv_state_estimation modules.\n"
            "Make sure you have built and sourced the workspace, e.g.\n\n"
            "  colcon build --symlink-install --packages-select auv_state_estimation\n"
            "  source install/setup.bash\n\n"
            f"Original import error: {e}\n",
            file=sys.stderr,
        )
        raise


def expand(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def load_camera_info(path: str | Path):
    with open(expand(path), "r") as f:
        calib = yaml.safe_load(f)
    width = int(calib["image_width"])
    height = int(calib["image_height"])
    K = np.array(calib["camera_matrix"]["data"], dtype=float).reshape(3, 3)
    D = np.array(calib["distortion_coefficients"]["data"], dtype=float)
    return width, height, K, D


def row_to_obb_norm(row: pd.Series) -> np.ndarray:
    return np.array(
        [[row[f"obb_p{i}_x"], row[f"obb_p{i}_y"]] for i in range(4)],
        dtype=float,
    )


def row_to_cam_pose(row: pd.Series):
    cam_pos = np.array([row["cam_x"], row["cam_y"], row["cam_z"]], dtype=float)
    # dataset_logger_node stores cam_R after the camera x-axis adjustment.
    R_map_cam = np.array(
        [
            [row["cam_R00"], row["cam_R01"], row["cam_R02"]],
            [row["cam_R10"], row["cam_R11"], row["cam_R12"]],
            [row["cam_R20"], row["cam_R21"], row["cam_R22"]],
        ],
        dtype=float,
    )
    return cam_pos, R_map_cam


def pixels_to_norm(box_px: np.ndarray, width: int, height: int) -> np.ndarray:
    box_px = np.asarray(box_px, dtype=float).reshape(4, 2)
    x = 2.0 * box_px[:, 0] / float(width) - 1.0
    y = 2.0 * box_px[:, 1] / float(height) - 1.0
    return np.column_stack([x, y])


def make_state_from_gt(row: pd.Series, model: str) -> np.ndarray:
    gt_x = float(row["gt_x"])
    gt_y = float(row["gt_y"])
    gt_z = float(row["gt_z"])
    gt_yaw = float(row["gt_yaw"])
    gt_pitch = float(row.get("gt_pitch", 0.0))

    if model == "surface":
        return np.array([[gt_x], [gt_y], [gt_yaw], [0.0], [0.0]], dtype=float)

    if model in ["depth", "oscillator"]:
        return np.array([[gt_x], [gt_y], [gt_z], [gt_yaw], [0.0], [0.0], [0.0]], dtype=float)

    if model == "pitch":
        return np.array(
            [[gt_x], [gt_y], [gt_z], [gt_yaw], [gt_pitch], [0.0], [0.0], [0.0], [0.0]],
            dtype=float,
        )

    if model == "double_oscillator":
        X = np.zeros((10, 1), dtype=float)
        X[0, 0] = gt_x
        X[1, 0] = gt_y
        X[2, 0] = gt_z  # hx uses X[2] + X[7]; keep X[7]=0
        X[3, 0] = gt_yaw
        return X

    raise ValueError(f"Unsupported model for GT projection: {model}")


def create_measurement_model(camera_info: str | Path, model: str, obb_length_m: float, obb_width_m: float, z_water: float):
    MeasurementModel, _wrap = import_auv_modules()
    width, height, K, D = load_camera_info(camera_info)

    if model == "surface":
        state_dim, meas_dim = 5, 3
        eps = np.array([1e-2] * 5, dtype=float)
    elif model in ["depth", "oscillator"]:
        state_dim, meas_dim = 7, 5
        eps = np.array([1e-2] * 7, dtype=float)
        eps[2] = 5e-2
    elif model == "pitch":
        state_dim, meas_dim = 9, 5
        eps = np.array([1e-2] * 9, dtype=float)
        eps[2] = 5e-2
        eps[4] = 5e-2
    elif model == "double_oscillator":
        state_dim, meas_dim = 10, 5
        eps = np.array([1e-2] * 10, dtype=float)
        eps[2] = 5e-2
        eps[7] = 5e-2
    else:
        raise ValueError(f"Unsupported model: {model}")

    mm = MeasurementModel(
        width=width,
        height=height,
        meas_dim=meas_dim,
        state_dim=state_dim,
        eps=eps,
        eps_pose_pos=1e-3,
        eps_pose_ang=1e-3,
        K=K,
        D=D,
        z_water=z_water,
        obb_length_m=obb_length_m,
        obb_width_m=obb_width_m,
        motion_model_type=model,
        logger=None,
    )
    return mm, width, height


def add_feature_noise_to_box(box_px, measurement_model, rng, center_noise_px=0.0, alpha_noise_rad=0.0, len_noise_px=0.0, wid_noise_px=0.0):
    box_px = np.asarray(box_px, dtype=float).reshape(4, 2)
    center, alpha, length, width = measurement_model.get_obb_features(box_px)

    center = center + rng.normal(0.0, center_noise_px, size=2)
    alpha = alpha + rng.normal(0.0, alpha_noise_rad)
    length = max(1.0, length + rng.normal(0.0, len_noise_px))
    width = max(1.0, width + rng.normal(0.0, wid_noise_px))

    major = np.array([np.cos(alpha), np.sin(alpha)], dtype=float)
    minor = np.array([-np.sin(alpha), np.cos(alpha)], dtype=float)
    c = center
    return np.array(
        [
            c - 0.5 * length * major - 0.5 * width * minor,
            c + 0.5 * length * major - 0.5 * width * minor,
            c + 0.5 * length * major + 0.5 * width * minor,
            c - 0.5 * length * major + 0.5 * width * minor,
        ],
        dtype=float,
    )


def yaw_residual_mod_pi(meas: float, pred: float) -> float:
    _MeasurementModel, wrap = import_auv_modules()
    d0 = wrap(meas - pred)
    d1 = wrap((meas + np.pi) - pred)
    return d0 if abs(d0) < abs(d1) else d1


def cmd_make_synthetic(args):
    mm, width, height = create_measurement_model(args.camera_info, args.model, args.obb_length_m, args.obb_width_m, args.z_water)
    df = pd.read_csv(expand(args.dataset)).sort_values("t").reset_index(drop=True)
    out_path = expand(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    alpha_noise_rad = np.deg2rad(args.noise_alpha_deg)

    n_ok, n_fail = 0, 0
    rows = []
    for _, row in df.iterrows():
        new_row = row.copy()
        try:
            cam_pos, R_map_cam = row_to_cam_pose(row)
            X_gt = make_state_from_gt(row, args.model)
            _z_gt, box_px = mm.hx(X_gt, cam_pos_map=cam_pos, R_map_cam=R_map_cam, min_valid_points=args.min_valid_points)
        except Exception:
            box_px = None

        if box_px is None:
            n_fail += 1
            if args.drop_failed:
                continue
            rows.append(new_row)
            continue

        box_px = add_feature_noise_to_box(
            box_px,
            mm,
            rng,
            center_noise_px=args.noise_center_px,
            alpha_noise_rad=alpha_noise_rad,
            len_noise_px=args.noise_len_px,
            wid_noise_px=args.noise_wid_px,
        )
        box_norm = pixels_to_norm(box_px, width, height)
        for i in range(4):
            new_row[f"obb_p{i}_x"] = float(box_norm[i, 0])
            new_row[f"obb_p{i}_y"] = float(box_norm[i, 1])
        rows.append(new_row)
        n_ok += 1

    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_path, index=False)
    meta_path = out_path.parent / "synthetic_metadata.yaml"
    with open(meta_path, "w") as f:
        yaml.safe_dump(
            {
                "source_dataset": str(expand(args.dataset)),
                "output": str(out_path),
                "camera_info": str(expand(args.camera_info)),
                "model": args.model,
                "obb_length_m": args.obb_length_m,
                "obb_width_m": args.obb_width_m,
                "z_water": args.z_water,
                "noise_center_px": args.noise_center_px,
                "noise_alpha_deg": args.noise_alpha_deg,
                "noise_len_px": args.noise_len_px,
                "noise_wid_px": args.noise_wid_px,
                "seed": args.seed,
                "rows_written": int(len(out_df)),
                "rows_projected": int(n_ok),
                "rows_failed_projection": int(n_fail),
            },
            f,
            sort_keys=False,
        )
    print(f"Wrote synthetic dataset: {out_path}")
    print(f"Wrote metadata:          {meta_path}")
    print(f"Projected rows: {n_ok}, failed projections: {n_fail}, output rows: {len(out_df)}")


def cmd_obb_stats(args):
    mm, _width, _height = create_measurement_model(args.camera_info, args.model, args.obb_length_m, args.obb_width_m, args.z_water)
    df = pd.read_csv(expand(args.dataset)).sort_values("t").reset_index(drop=True)
    out_dir = expand(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for _, row in df.iterrows():
        try:
            pts_det_norm = row_to_obb_norm(row)
            det_center, det_alpha, det_len, det_wid, _det_pts_px = mm.extract_features(pts_det_norm)
            cam_pos, R_map_cam = row_to_cam_pose(row)
            X_gt = make_state_from_gt(row, args.model)
            _z_gt, box_gt_px = mm.hx(X_gt, cam_pos_map=cam_pos, R_map_cam=R_map_cam, min_valid_points=args.min_valid_points)
            if box_gt_px is None:
                continue
            gt_center, gt_alpha, gt_len, gt_wid = mm.get_obb_features(box_gt_px)
            du = det_center[0] - gt_center[0]
            dv = det_center[1] - gt_center[1]
            dalpha = yaw_residual_mod_pi(det_alpha, gt_alpha)
            rows.append(
                {
                    "t": float(row["t"]),
                    "du_px": float(du),
                    "dv_px": float(dv),
                    "center_err_px": float(np.hypot(du, dv)),
                    "dalpha_rad": float(dalpha),
                    "dalpha_deg": float(np.rad2deg(dalpha)),
                    "dlen_px": float(det_len - gt_len),
                    "dwid_px": float(det_wid - gt_wid),
                    "det_len_px": float(det_len),
                    "det_wid_px": float(det_wid),
                    "gt_len_px": float(gt_len),
                    "gt_wid_px": float(gt_wid),
                    "gt_z": float(row.get("gt_z", np.nan)),
                    "gt_pitch": float(row.get("gt_pitch", np.nan)),
                }
            )
        except Exception as e:
            if args.verbose:
                print(f"Skipping row at t={row.get('t', np.nan)}: {e}")

    stats = pd.DataFrame(rows)
    if stats.empty:
        raise RuntimeError("No valid rows for OBB statistics. Check camera calibration/model/GT columns.")

    stats_path = out_dir / "obb_feature_errors.csv"
    stats.to_csv(stats_path, index=False)

    summary_rows = []
    for col in ["du_px", "dv_px", "center_err_px", "dalpha_deg", "dlen_px", "dwid_px"]:
        x = stats[col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        summary_rows.append(
            {
                "quantity": col,
                "n": int(len(x)),
                "mean": float(np.mean(x)),
                "std": float(np.std(x)),
                "median": float(np.median(x)),
                "p90_abs": float(np.percentile(np.abs(x), 90)),
                "p95_abs": float(np.percentile(np.abs(x), 95)),
                "rmse": float(np.sqrt(np.mean(x * x))),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary_path = out_dir / "obb_feature_error_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("\nOBB feature error summary")
    print(summary.to_string(index=False))
    print(f"\nWrote per-frame errors: {stats_path}")
    print(f"Wrote summary:          {summary_path}")

    """t = stats["t"].to_numpy() - stats["t"].iloc[0]
    fig, axs = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
    axs[0].plot(t, stats["center_err_px"].to_numpy())
    axs[0].set_ylabel("center err [px]")
    axs[1].plot(t, stats["dalpha_deg"].to_numpy())
    axs[1].set_ylabel("alpha err [deg]")
    axs[2].plot(t, stats["dlen_px"].to_numpy(), label="length")
    axs[2].plot(t, stats["dwid_px"].to_numpy(), label="width")
    axs[2].set_ylabel("size err [px]")
    axs[2].legend()
    axs[3].plot(t, stats["gt_z"].to_numpy())
    axs[3].set_ylabel("GT z [m]")
    axs[3].set_xlabel("time [s]")
    for ax in axs:
        ax.grid(True)
    fig.tight_layout()
    fig_path = out_dir / "obb_feature_errors_time.png"
    fig.savefig(fig_path, dpi=250, bbox_inches="tight")
    if not args.show:
        plt.close(fig)"""

    t = stats["t"].to_numpy() - stats["t"].iloc[0]

    fig, axs = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)

    axs[0].plot(t, stats["center_err_px"].to_numpy())
    axs[0].set_ylabel("center err [px]")

    axs[1].plot(t, stats["dalpha_deg"].to_numpy())
    axs[1].set_ylabel("alpha err [deg]")

    axs[2].plot(t, stats["dlen_px"].to_numpy(), label="length")
    axs[2].plot(t, stats["dwid_px"].to_numpy(), label="width")
    axs[2].set_ylabel("size err [px]")
    axs[2].set_xlabel("time [s]")
    axs[2].legend()

    for ax in axs:
        ax.grid(True)

    fig.tight_layout()
    fig_path = out_dir / "obb_feature_errors_time.png"
    fig.savefig(fig_path, dpi=250, bbox_inches="tight")
    if not args.show:
        plt.close(fig)

    fig, axs = plt.subplots(2, 2, figsize=(9, 6))
    for ax, c, title in zip(axs.ravel(), ["center_err_px", "dalpha_deg", "dlen_px", "dwid_px"], ["center error [px]", "alpha error [deg]", "length error [px]", "width error [px]"]):
        ax.hist(stats[c].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(), bins=40)
        ax.set_title(title)
        ax.grid(True)
    fig.tight_layout()
    hist_path = out_dir / "obb_feature_errors_hist.png"
    fig.savefig(hist_path, dpi=250, bbox_inches="tight")
    if not args.show:
        plt.close(fig)
    print(f"Wrote plots: {fig_path}, {hist_path}")
    if args.show:
        plt.show()


def cmd_run_models(args):
    out_dir = expand(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        output = out_dir / f"{model}.csv"
        cmd = [
            "ros2",
            "run",
            args.package,
            args.runner,
            "--",
            "--dataset",
            str(expand(args.dataset)),
            "--camera-info",
            str(expand(args.camera_info)),
            "--model",
            model,
            "--output",
            str(output),
        ]
        if args.params:
            cmd += ["--params", str(expand(args.params))]
        print("\nRunning:")
        print(" ".join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, check=True)
    print(f"\nDone. Outputs in: {out_dir}")


def parse_run_arg(item: str):
    if "=" not in item:
        raise ValueError("--run must be Label=/path/to/file.csv")
    label, path = item.split("=", 1)
    return label, expand(path)


def load_run(label: str, path: Path):
    df = pd.read_csv(path).sort_values("t").reset_index(drop=True)
    df["t_rel"] = df["t"].to_numpy() - df["t"].iloc[0]
    return {"label": label, "path": path, "df": df}


def valid(df: pd.DataFrame, cols: Iterable[str]) -> np.ndarray:
    mask = np.ones(len(df), dtype=bool)
    for c in cols:
        if c not in df.columns:
            return np.zeros(len(df), dtype=bool)
        mask &= np.isfinite(df[c].to_numpy())
    return mask


def add_warmup(ax, warmup: float):
    if warmup and warmup > 0:
        ax.axvspan(0.0, warmup, color="0.9", alpha=0.45, label="warm-up")
        ax.axvline(warmup, linestyle="--", linewidth=1.0, color="0.3")


def save_fig(fig, out_dir: Path, name: str, show: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=250, bbox_inches="tight")
    print(f"Saved {path}")
    if not show:
        plt.close(fig)


def compute_metrics(df: pd.DataFrame, warmup: float):
    mask = df["t_rel"].to_numpy() >= warmup
    out = {"n_eval": int(mask.sum())}

    def rmse(col):
        if col not in df.columns:
            return np.nan
        x = df.loc[mask, col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        return float(np.sqrt(np.mean(x * x))) if len(x) else np.nan

    def mean(col):
        if col not in df.columns:
            return np.nan
        x = df.loc[mask, col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        return float(np.mean(x)) if len(x) else np.nan

    out["mean_err_xy"] = mean("err_xy")
    out["rmse_err_xy"] = rmse("err_xy")
    out["rmse_err_z"] = rmse("err_z")
    out["mean_abs_err_z"] = mean("abs_err_z")
    out["mean_nis"] = mean("nis")
    if "status" in df.columns and mask.any():
        s = df.loc[mask, "status"].astype(str)
        out["updated_frac"] = float(np.mean(s == "updated"))
        out["outlier_frac"] = float(np.mean(s == "outlier"))
    else:
        out["updated_frac"] = np.nan
        out["outlier_frac"] = np.nan
    return out


def cmd_plot_runs(args):
    out_dir = expand(args.out_dir)
    runs = [load_run(*parse_run_arg(item)) for item in args.run]
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_rows = []
    for r in runs:
        m = compute_metrics(r["df"], args.warmup)
        m["label"] = r["label"]
        m["path"] = str(r["path"])
        metrics_rows.append(m)
    metrics = pd.DataFrame(metrics_rows)
    metrics_path = out_dir / "summary_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    print("\nMetrics after warm-up")
    print(metrics[["label", "n_eval", "mean_err_xy", "rmse_err_xy", "mean_abs_err_z", "rmse_err_z", "mean_nis", "outlier_frac"]].to_string(index=False))
    print(f"\nSaved metrics: {metrics_path}")

    # z plot
    if any("est_z" in r["df"].columns for r in runs):
        fig, ax = plt.subplots(1, 1, figsize=(8.5, 4.7))
        gt_plotted = False
        for r in runs:
            df = r["df"]
            t = df["t_rel"].to_numpy()
            if not gt_plotted and "gt_z" in df.columns:
                ax.plot(t, df["gt_z"].to_numpy(), "--", color="black", linewidth=2.0, label="Ground truth")
                gt_plotted = True
            if "est_z" in df.columns:
                ax.plot(t, df["est_z"].to_numpy(), linewidth=1.6, label=r["label"])
        add_warmup(ax, args.warmup)
        ax.set_xlabel("time [s]")
        ax.set_ylabel("z [m]")
        ax.set_title("Vertical position")
        ax.grid(True)
        ax.legend()
        save_fig(fig, out_dir, "z_estimates", args.show)

    # position errors
    fig, axs = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True)
    plotted0 = plotted1 = False
    for r in runs:
        df = r["df"]
        t = df["t_rel"].to_numpy()
        if "err_xy" in df.columns:
            axs[0].plot(t, df["err_xy"].to_numpy(), linewidth=1.5, label=r["label"])
            plotted0 = True
        if "err_z" in df.columns:
            axs[1].plot(t, df["err_z"].to_numpy(), linewidth=1.5, label=r["label"])
            plotted1 = True
    if plotted0 or plotted1:
        add_warmup(axs[0], args.warmup)
        add_warmup(axs[1], args.warmup)
        axs[0].set_ylabel("2D error [m]")
        axs[0].grid(True)
        axs[0].legend()
        axs[1].axhline(0, linestyle="--", linewidth=1.0, color="black")
        axs[1].set_ylabel("z error [m]")
        axs[1].set_xlabel("time [s]")
        axs[1].grid(True)
        axs[1].legend()
        save_fig(fig, out_dir, "position_errors", args.show)
    else:
        plt.close(fig)

    # NIS
    if any("nis" in r["df"].columns for r in runs):
        fig, ax = plt.subplots(1, 1, figsize=(8.5, 4.5))
        threshold_plotted = False
        for r in runs:
            df = r["df"]
            t = df["t_rel"].to_numpy()
            if "nis" in df.columns:
                ax.plot(t, df["nis"].to_numpy(), linewidth=1.4, label=r["label"])
            if not threshold_plotted and "gating_threshold" in df.columns:
                thr = df["gating_threshold"].dropna()
                if len(thr) > 0:
                    ax.axhline(float(thr.iloc[0]), linestyle="--", color="black", linewidth=1.1, label="gating threshold")
                    threshold_plotted = True
        add_warmup(ax, args.warmup)
        ax.set_xlabel("time [s]")
        ax.set_ylabel("NIS")
        ax.set_title("Normalized Innovation Squared")
        ax.grid(True)
        ax.legend()
        save_fig(fig, out_dir, "nis", args.show)

    # XY trajectory
    if any(all(c in r["df"].columns for c in ["est_x", "est_y"]) for r in runs):
        fig, ax = plt.subplots(1, 1, figsize=(6.2, 6.0))
        gt_plotted = False
        for r in runs:
            df = r["df"]
            if not gt_plotted and all(c in df.columns for c in ["gt_x", "gt_y"]):
                ax.plot(df["gt_x"].to_numpy(), df["gt_y"].to_numpy(), "--", color="black", linewidth=2.0, label="Ground truth")
                gt_plotted = True
            if all(c in df.columns for c in ["est_x", "est_y"]):
                m = valid(df, ["est_x", "est_y"])
                if m.any():
                    ax.plot(df.loc[m, "est_x"].to_numpy(), df.loc[m, "est_y"].to_numpy(), linewidth=1.6, label=r["label"])
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title("XY trajectory")
        ax.axis("equal")
        ax.grid(True)
        ax.legend()
        save_fig(fig, out_dir, "xy_trajectory", args.show)

    if args.show:
        plt.show()


def build_parser():
    parser = argparse.ArgumentParser(description="Thesis EKF evaluation helper tools")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("make-synthetic", help="Replace OBB detections with GT-projected synthetic OBBs")
    p.add_argument("--dataset", required=True)
    p.add_argument("--camera-info", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="depth", choices=["surface", "depth", "oscillator", "double_oscillator", "pitch"])
    p.add_argument("--obb-length-m", type=float, default=1.3)
    p.add_argument("--obb-width-m", type=float, default=0.2)
    p.add_argument("--z-water", type=float, default=0.0)
    p.add_argument("--noise-center-px", type=float, default=0.0)
    p.add_argument("--noise-alpha-deg", type=float, default=0.0)
    p.add_argument("--noise-len-px", type=float, default=0.0)
    p.add_argument("--noise-wid-px", type=float, default=0.0)
    p.add_argument("--min-valid-points", type=int, default=1)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--drop-failed", action="store_true")
    p.set_defaults(func=cmd_make_synthetic)

    p = sub.add_parser("obb-stats", help="Compare YOLO OBB features against GT-projected OBB features")
    p.add_argument("--dataset", required=True)
    p.add_argument("--camera-info", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="depth", choices=["surface", "depth", "oscillator", "double_oscillator", "pitch"])
    p.add_argument("--obb-length-m", type=float, default=1.3)
    p.add_argument("--obb-width-m", type=float, default=0.2)
    p.add_argument("--z-water", type=float, default=0.0)
    p.add_argument("--min-valid-points", type=int, default=1)
    p.add_argument("--show", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_obb_stats)

    p = sub.add_parser("run-models", help="Batch-run offline EKF models with ros2 run")
    p.add_argument("--dataset", required=True)
    p.add_argument("--camera-info", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--models", nargs="+", default=["depth", "oscillator", "double_oscillator"])
    p.add_argument("--params", default="")
    p.add_argument("--package", default="auv_state_estimation")
    p.add_argument("--runner", default="offline_ekf_runner")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_run_models)

    p = sub.add_parser("plot-runs", help="Plot several run CSVs together")
    p.add_argument("--run", action="append", required=True, help="Label=/path/to/run.csv. Repeat for multiple runs.")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--warmup", type=float, default=5.0)
    p.add_argument("--show", action="store_true")
    p.set_defaults(func=cmd_plot_runs)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
