#!/usr/bin/env python3
"""Interactive debug GUI for DVIO trajectories, biases, and images."""

from __future__ import annotations

import argparse
import glob
import os
from dataclasses import dataclass
from typing import Optional

import cv2
import h5py
import matplotlib.pyplot as plt
import numpy as np
from evo.core import sync
from evo.core.metrics import PoseRelation
from evo.core.units import Unit
from evo.core.trajectory import PoseTrajectory3D
import evo.main_ape as main_ape
import evo.main_rpe as main_rpe
from evo.tools import file_interface
from matplotlib.widgets import Button, Slider, RadioButtons, CheckButtons
from scipy.spatial.transform import Rotation as R

TARTAN_IMG_FREQ = 10.0


@dataclass
class ApeResult:
    rmse: Optional[float]
    stats: Optional[dict]


@dataclass
class RpeResult:
    times: Optional[np.ndarray]
    errors: Optional[np.ndarray]
    stats: Optional[dict]


def _safe_diff(values: np.ndarray) -> np.ndarray:
    diffs = np.diff(values)
    diffs[diffs == 0] = 1e-6
    return diffs


def compute_linear_speed(positions: np.ndarray, timestamps: np.ndarray) -> Optional[np.ndarray]:
    if positions.shape[0] < 2 or timestamps.shape[0] < 2:
        return None
    speeds = np.zeros(len(positions), dtype=float)
    dt = _safe_diff(timestamps)
    velocities = np.zeros_like(positions)
    center_dt = timestamps[2:] - timestamps[:-2]
    center_dt = np.where(center_dt == 0, 1e-6, center_dt)
    velocities[1:-1] = (positions[2:] - positions[:-2]) / center_dt[:, None]
    velocities[0] = (positions[1] - positions[0]) / dt[0]
    velocities[-1] = (positions[-1] - positions[-2]) / dt[-1]
    speeds[:] = np.linalg.norm(velocities, axis=1)
    return speeds


def compute_angular_speed(quaternions_wxyz: np.ndarray, timestamps: np.ndarray) -> Optional[np.ndarray]:
    if quaternions_wxyz is None or len(quaternions_wxyz) < 2:
        return None
    if timestamps.shape[0] < 2:
        return None
    quats_xyzw = np.column_stack((quaternions_wxyz[:, 1:], quaternions_wxyz[:, 0]))
    rotations = R.from_quat(quats_xyzw)
    speeds = np.zeros(len(quaternions_wxyz), dtype=float)
    for i in range(len(quaternions_wxyz) - 1):
        dt = timestamps[i + 1] - timestamps[i]
        if dt <= 0:
            continue
        delta = rotations[i].inv() * rotations[i + 1]
        angle = delta.magnitude()
        speeds[i + 1] = angle / dt
    if len(speeds) > 1:
        speeds[0] = speeds[1]
    return speeds


def load_factor_error_csv(csv_path: str) -> Optional[dict]:
    """Load factor error CSV produced by DEIO factor logger.

    Robust to occasional malformed lines (skips rows with wrong column count).
    """
    if not csv_path:
        return None
    if not os.path.exists(csv_path):
        print(f"Factor error CSV not found: {csv_path}")
        return None

    base_cols = [
        "timestamp",
        "t0",
        "t1",
        "factor_idx",
        "factor_type",
        "error_before",
        "error_after",
        "total_before",
        "total_after",
        "step_norm_max",
    ]
    optional_cols = ["h_symmetry_norm", "hg_symmetry_norm", "iter_idx"]
    accum: dict[str, list] = {c: [] for c in base_cols + optional_cols}
    bad_rows = 0

    import csv

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # skip rows missing required columns
            if not all(c in row for c in base_cols):
                bad_rows += 1
                continue
            try:
                accum["timestamp"].append(float(row["timestamp"]))
                accum["t0"].append(int(float(row["t0"])))
                accum["t1"].append(int(float(row["t1"])))
                accum["factor_idx"].append(int(float(row["factor_idx"])))
                accum["factor_type"].append(str(row["factor_type"]))
                accum["error_before"].append(float(row["error_before"]))
                accum["error_after"].append(float(row["error_after"]))
                accum["total_before"].append(float(row["total_before"]))
                accum["total_after"].append(float(row["total_after"]))
                accum["step_norm_max"].append(float(row["step_norm_max"]))
                if "h_symmetry_norm" in row and row["h_symmetry_norm"] not in (None, ""):
                    accum["h_symmetry_norm"].append(float(row["h_symmetry_norm"]))
                else:
                    accum["h_symmetry_norm"].append(np.nan)
                if "hg_symmetry_norm" in row and row["hg_symmetry_norm"] not in (None, ""):
                    accum["hg_symmetry_norm"].append(float(row["hg_symmetry_norm"]))
                else:
                    accum["hg_symmetry_norm"].append(np.nan)
                if "iter_idx" in row and row["iter_idx"] not in (None, ""):
                    accum["iter_idx"].append(int(float(row["iter_idx"])))
                else:
                    accum["iter_idx"].append(np.nan)
            except Exception:
                bad_rows += 1
                continue

    if len(accum["timestamp"]) == 0:
        print(f"Factor error CSV is empty or malformed: {csv_path}")
        return None
    if bad_rows:
        print(f"Skipped {bad_rows} malformed factor-error rows in {csv_path}")
    return {k: np.asarray(v) for k, v in accum.items()}


def _best_fit_transform(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns R, t that best aligns src to dst using a rigid (no scale) Kabsch fit."""
    if src.shape[0] == 0:
        return np.eye(3), np.zeros(3)
    if src.shape[0] == 1:
        return np.eye(3), dst[0] - src[0]
    src_center = src.mean(axis=0)
    dst_center = dst.mean(axis=0)
    src_centered = src - src_center
    dst_centered = dst - dst_center
    H = src_centered.T @ dst_centered
    U, _, Vt = np.linalg.svd(H)
    R_mat = Vt.T @ U.T
    if np.linalg.det(R_mat) < 0:
        Vt[-1, :] *= -1
        R_mat = Vt.T @ U.T
    t_vec = dst_center - R_mat @ src_center
    return R_mat, t_vec


def _compute_incremental_alignment(
    est_xyz: np.ndarray, gt_xyz: Optional[np.ndarray]
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """
    Computes per-prefix alignment of est to gt using only past samples.
    Returns (aligned_points, ate_series, transforms_per_idx).
    """
    if gt_xyz is None or est_xyz is None or len(est_xyz) == 0:
        return None, None, []
    length = min(len(est_xyz), len(gt_xyz))
    aligned_points = np.zeros((length, 3), dtype=float)
    ate_series = np.zeros(length, dtype=float)
    transforms: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(length):
        R_mat, t_vec = _best_fit_transform(est_xyz[: i + 1], gt_xyz[: i + 1])
        transforms.append((R_mat, t_vec))
        aligned_point = R_mat @ est_xyz[i] + t_vec
        aligned_points[i] = aligned_point
        ate_series[i] = np.linalg.norm(aligned_point - gt_xyz[i])
    return aligned_points, ate_series, transforms


def _parent_group(h5_path: str) -> str:
    """Returns the parent group path for an HDF5 dataset."""
    parts = [p for p in h5_path.split("/")[:-1] if p]
    if not parts:
        return "/"
    return "/" + "/".join(parts)


class BiasLog:
    def __init__(self, csv_path: str):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(csv_path)
        data = np.genfromtxt(csv_path, delimiter=",", names=True)
        if data.ndim == 0:
            data = np.array([data])
        self.timestamps = np.asarray(data["timestamp"], dtype=float)
        self.gyro = np.vstack((data["bg_x"], data["bg_y"], data["bg_z"])).T
        self.accel = np.vstack((data["ba_x"], data["ba_y"], data["ba_z"])).T

    def sample(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        gyro = np.array([
            np.interp(t, self.timestamps, self.gyro[:, i], left=self.gyro[0, i], right=self.gyro[-1, i])
            for i in range(3)
        ])
        accel = np.array([
            np.interp(t, self.timestamps, self.accel[:, i], left=self.accel[0, i], right=self.accel[-1, i])
            for i in range(3)
        ])
        return gyro, accel


class ImageSequence:
    def __init__(
        self,
        h5_path: str,
        camera: str,
        scale: float = 1.0,
        clahe: bool = False,
        stride: int = 1,
    ):
        if not os.path.exists(h5_path):
            raise FileNotFoundError(h5_path)
        self.file = h5py.File(h5_path, "r")
        camera_path = camera if camera.startswith("/") else f"/{camera}"
        if camera_path not in self.file:
            raise KeyError(f"Camera group {camera} not found in {h5_path}")
        self.camera = camera_path
        self.data = self.file[f"{self.camera}/data"]
        self.scale = scale
        self._clahe = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(8, 8)) if clahe else None

        resolution = self.file[f"{self.camera}/calib/resolution"][()] * scale
        intrinsics = self.file[f"{self.camera}/calib/intrinsics"][()] * scale
        distortion = self.file[f"{self.camera}/calib/distortion_coeffs"][()]

        self.width = int(resolution[0])
        self.height = int(resolution[1])

        K = np.array(
            [
                [intrinsics[0], 0.0, intrinsics[2]],
                [0.0, intrinsics[1], intrinsics[3]],
                [0.0, 0.0, 1.0],
            ]
        )
        self.new_K, _ = cv2.getOptimalNewCameraMatrix(K, distortion, (self.width, self.height), 0)
        self.mapx, self.mapy = cv2.initUndistortRectifyMap(
            K, distortion, None, self.new_K, (self.width, self.height), cv2.CV_32FC1
        )

        ts_group = _parent_group(self.camera)
        ts_ds = self.file[f"{ts_group}/ts"]
        ts_full = ts_ds[()] / 1e6
        stride = max(1, stride)
        self.frame_indices = np.arange(0, len(ts_full), stride, dtype=int)
        self.timestamps = ts_full[self.frame_indices]

    def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        enhanced = self._clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    def get_image(self, timestamp: float) -> np.ndarray:
        if len(self.timestamps) == 0:
            raise RuntimeError("No timestamps available in camera stream")
        idx = int(np.searchsorted(self.timestamps, timestamp))
        idx = np.clip(idx, 0, len(self.timestamps) - 1)
        frame_idx = self.frame_indices[idx]
        image = np.array(self.data[frame_idx])
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if (image.shape[1], image.shape[0]) != (self.width, self.height):
            image = cv2.resize(image, (self.width, self.height))
        image = cv2.remap(image, self.mapx, self.mapy, cv2.INTER_LINEAR)
        if self._clahe is not None:
            image = self._apply_clahe(image)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class TartanImageSequence:
    """Image loader for TartanAir folder structures using fixed 10 Hz timestamps."""

    def __init__(
        self,
        scene_path: str,
        side: str = "left",
        scale: float = 1.0,
        clahe: bool = False,
        stride: int = 1,
    ):
        camera_dirs = {
            "left": "image_lcam_front",
            "right": "image_rcam_front",
        }
        if side not in camera_dirs:
            raise ValueError(f"Unsupported Tartan side '{side}'")
        image_dir = os.path.join(scene_path, camera_dirs[side])
        files = sorted(glob.glob(os.path.join(image_dir, "*.png")))
        if not files:
            files = sorted(glob.glob(os.path.join(image_dir, "*.jpg")))
        stride = max(1, int(stride))
        if stride > 1:
            files = files[::stride]
        if not files:
            raise FileNotFoundError(f"No images found in {image_dir}")

        sample = cv2.imread(files[0])
        if sample is None:
            raise RuntimeError(f"Failed to load Tartan image {files[0]}")
        if scale != 1.0:
            target_size = (int(sample.shape[1] * scale), int(sample.shape[0] * scale))
            sample = cv2.resize(sample, target_size)
        self.width = sample.shape[1]
        self.height = sample.shape[0]

        self.files = files
        original_indices = np.arange(len(files), dtype=float) * stride
        self.timestamps = original_indices / TARTAN_IMG_FREQ
        self.scale = scale
        self._clahe = cv2.createCLAHE(clipLimit=10.0, tileGridSize=(8, 8)) if clahe else None

    def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        enhanced = self._clahe.apply(gray)
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

    def get_image(self, timestamp: float) -> np.ndarray:
        if len(self.timestamps) == 0:
            raise RuntimeError("No Tartan frames available")
        idx = int(np.searchsorted(self.timestamps, timestamp))
        idx = np.clip(idx, 0, len(self.files) - 1)
        image = cv2.imread(self.files[idx])
        if image is None:
            raise RuntimeError(f"Failed to read Tartan image {self.files[idx]}")
        if (image.shape[1], image.shape[0]) != (self.width, self.height):
            image = cv2.resize(image, (self.width, self.height))
        if self._clahe is not None:
            image = self._apply_clahe(image)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class TrajectoryGUI:
    def __init__(
        self,
        traj_est: PoseTrajectory3D,
        traj_gt: Optional[PoseTrajectory3D],
        ape_result: ApeResult,
        rpe_result: RpeResult,
        traj_est_vis: Optional[PoseTrajectory3D] = None,
        bias_log: Optional[BiasLog] = None,
        image_seq: Optional[ImageSequence] = None,
        ape_result_vis: Optional[ApeResult] = None,
        factor_errors: Optional[dict] = None,
        fps: float = 10.0,
    ):
        self.traj_gt = traj_gt
        self.bias_log = bias_log
        self.image_seq = image_seq
        self.ape_result = ape_result
        self.ape_result_vis = ape_result_vis
        self.rpe_result = rpe_result

        self.gt_xyz = np.asarray(traj_gt.positions_xyz) if traj_gt is not None else None
        self.gt_timestamps = np.asarray(traj_gt.timestamps) if traj_gt is not None else None

        self.estimates: dict[str, dict] = {}
        self.est_order: list[str] = []
        self._add_estimate("vi", traj_est, "Visual-Inertial", color="#0072B2")
        if traj_est_vis is not None:
            self._add_estimate("vis", traj_est_vis, "Visual Only", color="#D55E00")
        if not self.est_order:
            raise ValueError("No estimated trajectories provided")

        self.timestamps = np.asarray(self.estimates[self.est_order[0]]["timestamps"])
        if self.timestamps.size == 0:
            raise ValueError("Estimated trajectory has no timestamps")

        self.idx = 0
        self.playing = False
        self.fps = max(1e-3, fps)
        self.slider_internal = False
        self.est_visibility = {k: True for k in self.est_order}
        self.label_to_key = {self.estimates[k]["label"]: k for k in self.est_order}
        self.metric_mode = "both"

        self.rpe_times = rpe_result.times
        self.rpe_errors = rpe_result.errors

        self.view_modes = {"XY": (0, 1), "XZ": (0, 2), "YZ": (1, 2)}
        self.view_mode = "XY"
        self.view_axes = self.view_modes[self.view_mode]

        self.factor_errors = factor_errors

        self._setup_figure()
        self._update_plot(0)
        if self.factor_errors is not None:
            self._init_factor_error_window()

    def _add_estimate(self, key: str, traj: PoseTrajectory3D, label: str, color: str) -> None:
        xyz_raw = np.asarray(traj.positions_xyz)
        ts_raw = np.asarray(traj.timestamps)
        orientations = getattr(traj, "orientations_quat_wxyz", None)
        aligned_points, ate_series, transforms = _compute_incremental_alignment(xyz_raw, self.gt_xyz)
        length = len(aligned_points) if aligned_points is not None else len(xyz_raw)
        xyz = xyz_raw[:length]
        ts = ts_raw[:length]
        aligned = aligned_points if aligned_points is not None else xyz
        orientations_trim = orientations[:length] if orientations is not None else None
        self.estimates[key] = {
            "label": label,
            "color": color,
            "xyz": xyz,
            "timestamps": ts,
            "orientations": orientations_trim,
            "aligned_points": aligned,
            "ate_series": ate_series,
            "ate_times": ts if ate_series is not None else None,
            "transforms": transforms,
            "linear_speed": compute_linear_speed(aligned, ts),
            "angular_speed": compute_angular_speed(np.asarray(orientations_trim), ts) if orientations_trim is not None else None,
            "ape": self.ape_result if key == "vi" else self.ape_result_vis,
        }
        self.est_order.append(key)

    def _setup_figure(self) -> None:
        self.fig = plt.figure(figsize=(16, 9))
        gs = self.fig.add_gridspec(3, 3, height_ratios=[3, 2.2, 2], width_ratios=[2.2, 1.2, 0.8])
        gs.update(left=0.04, right=0.98, bottom=0.16, top=0.95, wspace=0.25, hspace=0.35)
        self.ax_traj = self.fig.add_subplot(gs[0, 0])
        bias_grid = gs[0, 1].subgridspec(2, 1, hspace=0.08)
        self.ax_bias_gyro = self.fig.add_subplot(bias_grid[0, 0])
        self.ax_bias_accel = self.fig.add_subplot(bias_grid[1, 0], sharex=self.ax_bias_gyro)
        self.ax_image = self.fig.add_subplot(gs[1, 0])
        self.ax_image.axis("off")
        self.ax_rpe = self.fig.add_subplot(gs[1, 1])
        self.ax_dynamics = self.fig.add_subplot(gs[2, :])
        self.ax_dynamics_twin = None

        self._init_traj_plot()
        self._init_bias_plots()
        self._init_rpe_plot()
        self._init_dynamics_plot()
        self._init_slider_and_controls()

    def _init_traj_plot(self) -> None:
        self.traj_lines: dict[str, plt.Line2D] = {}
        self.traj_markers: dict[str, plt.Collection] = {}
        for key in self.est_order:
            info = self.estimates[key]
            line, = self.ax_traj.plot([], [], color=info["color"], label=info["label"])
            marker = self.ax_traj.scatter([], [], color=info["color"], s=40, zorder=3)
            self.traj_lines[key] = line
            self.traj_markers[key] = marker

        self.gt_line = None
        self.gt_marker = None
        if self.gt_xyz is not None:
            self.gt_line, = self.ax_traj.plot([], [], color="#000000", linewidth=1.5, label="Ground Truth")
            self.gt_marker = self.ax_traj.scatter([], [], color="#000000", s=40, zorder=3)

        title = "Trajectory View"
        rmse_parts = []
        for key in self.est_order:
            ape = self.estimates[key].get("ape")
            if ape is not None and ape.rmse is not None:
                rmse_parts.append(f"{self.estimates[key]['label']}: {ape.rmse:.3f} m")
        if rmse_parts:
            title = f"Trajectory View (ATE RMSE {'; '.join(rmse_parts)})"

        self.ax_traj.set_title(title)
        self._set_traj_labels()
        self._update_traj_limits()
        self.ax_traj.legend(loc="upper right")

    def _set_traj_labels(self) -> None:
        axis_names = ["x", "y", "z"]
        a, b = self.view_axes
        self.ax_traj.set_xlabel(f"{axis_names[a]} [m]")
        self.ax_traj.set_ylabel(f"{axis_names[b]} [m]")

    def _update_traj_limits(self) -> None:
        projected = []
        for info in self.estimates.values():
            if info["xyz"] is not None and len(info["xyz"]) > 0:
                projected.append(info["xyz"][:, list(self.view_axes)])
        if self.gt_xyz is not None:
            projected.append(self.gt_xyz[:, list(self.view_axes)])
        if not projected:
            return
        combined = np.vstack(projected)
        x_min, y_min = np.min(combined[:, 0]), np.min(combined[:, 1])
        x_max, y_max = np.max(combined[:, 0]), np.max(combined[:, 1])
        span = max(x_max - x_min, y_max - y_min, 1e-3)
        pad = 0.05 * span
        self.ax_traj.set_xlim(x_min - pad, x_max + pad)
        self.ax_traj.set_ylim(y_min - pad, y_max + pad)
        self.ax_traj.set_aspect("equal", adjustable="box")

    def _project_points(self, points: np.ndarray) -> np.ndarray:
        return points[:, list(self.view_axes)]

    def _init_bias_plots(self) -> None:
        if self.bias_log is None:
            self.ax_bias_gyro.text(0.5, 0.5, "No bias log", ha="center", va="center")
            self.ax_bias_gyro.axis("off")
            self.ax_bias_accel.axis("off")
            self.bias_cursor_gyro = None
            self.bias_cursor_accel = None
            return
        t = self.bias_log.timestamps
        self.ax_bias_gyro.plot(t, self.bias_log.gyro[:, 0], label="bg_x")
        self.ax_bias_gyro.plot(t, self.bias_log.gyro[:, 1], label="bg_y")
        self.ax_bias_gyro.plot(t, self.bias_log.gyro[:, 2], label="bg_z")
        self.ax_bias_gyro.set_ylabel("gyro bias [rad/s]")
        self.ax_bias_gyro.grid(True)
        self.ax_bias_gyro.legend(loc="upper right", fontsize=8)

        self.ax_bias_accel.plot(t, self.bias_log.accel[:, 0], label="ba_x")
        self.ax_bias_accel.plot(t, self.bias_log.accel[:, 1], label="ba_y")
        self.ax_bias_accel.plot(t, self.bias_log.accel[:, 2], label="ba_z")
        self.ax_bias_accel.set_ylabel("accel bias [m/s^2]")
        self.ax_bias_accel.set_xlabel("time [s]")
        self.ax_bias_accel.grid(True)
        self.ax_bias_accel.legend(loc="upper right", fontsize=8)

        self.bias_cursor_gyro = self.ax_bias_gyro.axvline(self.timestamps[0], color="k", linestyle="--", linewidth=1)
        self.bias_cursor_accel = self.ax_bias_accel.axvline(self.timestamps[0], color="k", linestyle="--", linewidth=1)

    def _init_rpe_plot(self) -> None:
        if self.rpe_errors is None or self.rpe_times is None:
            self.ax_rpe.text(0.5, 0.5, "No RPE available", ha="center", va="center")
            self.ax_rpe.axis("off")
            self.rpe_live_line = None
            self.rpe_cursor = None
            return

        self.ax_rpe.plot(self.rpe_times, self.rpe_errors, color="0.8", label="RPE (full)")
        self.rpe_live_line, = self.ax_rpe.plot([], [], color="C3", label="RPE (up to t)")
        self.rpe_cursor = self.ax_rpe.axvline(self.timestamps[0], color="k", linestyle="--", linewidth=1)
        self.ax_rpe.set_title("Relative Pose Error")
        self.ax_rpe.set_xlabel("time [s]")
        self.ax_rpe.set_ylabel("translational error [m]")
        self.ax_rpe.grid(True)
        self.ax_rpe.legend(loc="upper right", fontsize=8)

    def _init_dynamics_plot(self) -> None:
        self.ang_live_lines: dict[str, plt.Line2D] = {}
        self.lin_live_lines: dict[str, plt.Line2D] = {}
        self.ate_live_lines: dict[str, plt.Line2D] = {}
        self.ang_full_lines: dict[str, plt.Line2D] = {}
        self.lin_full_lines: dict[str, plt.Line2D] = {}
        self.ate_full_lines: dict[str, plt.Line2D] = {}
        self.time_cursor_left = None
        self.time_cursor_right = None

        has_velocity = any(
            info.get("angular_speed") is not None or info.get("linear_speed") is not None
            for info in self.estimates.values()
        )
        has_ate = any(info.get("ate_series") is not None for info in self.estimates.values())

        if not has_velocity and not has_ate:
            self.ax_dynamics.text(0.5, 0.5, "No dynamics data", ha="center", va="center")
            self.ax_dynamics.axis("off")
            return

        self.ax_dynamics.set_title("Dynamics & Position Error")
        self.ax_dynamics.set_xlabel("time [s]")
        if has_velocity:
            self.ax_dynamics.set_ylabel("velocity")
            self.ax_dynamics.grid(True)

        if has_ate:
            self.ax_dynamics_twin = self.ax_dynamics.twinx()
            self.ax_dynamics_twin.set_ylabel("ATE [m]")
            self.time_cursor_right = self.ax_dynamics_twin.axvline(
                self.timestamps[0], color="k", linestyle=":", linewidth=1
            )
        else:
            self.ax_dynamics_twin = None

        if has_velocity:
            self.time_cursor_left = self.ax_dynamics.axvline(
                self.timestamps[0], color="k", linestyle="--", linewidth=1
            )

        for key in self.est_order:
            info = self.estimates[key]
            color = info["color"]
            label = info["label"]

            if info.get("angular_speed") is not None:
                full_ang, = self.ax_dynamics.plot(
                    info["timestamps"], info["angular_speed"], color=color, alpha=0.3, label=f"{label} ||ω|| (full)"
                )
                live_ang, = self.ax_dynamics.plot(
                    [], [], color=color, label=f"{label} ||ω|| (up to t)"
                )
                self.ang_full_lines[key] = full_ang
                self.ang_live_lines[key] = live_ang

            if info.get("linear_speed") is not None:
                full_lin, = self.ax_dynamics.plot(
                    info["timestamps"], info["linear_speed"], color=color, linestyle="--", alpha=0.4,
                    label=f"{label} ||v|| (full)"
                )
                live_lin, = self.ax_dynamics.plot(
                    [], [], color=color, linestyle="--", label=f"{label} ||v|| (up to t)"
                )
                self.lin_full_lines[key] = full_lin
                self.lin_live_lines[key] = live_lin

            if self.ax_dynamics_twin is not None and info.get("ate_series") is not None and info.get("ate_times") is not None:
                full_ate, = self.ax_dynamics_twin.plot(
                    info["ate_times"], info["ate_series"], color=color, linestyle=":", alpha=0.5,
                    label=f"{label} ATE (full)"
                )
                live_ate, = self.ax_dynamics_twin.plot(
                    [], [], color=color, label=f"{label} ATE (up to t)"
                )
                self.ate_full_lines[key] = full_ate
                self.ate_live_lines[key] = live_ate

        if has_velocity:
            self.ax_dynamics.legend(loc="upper left", fontsize=8)
        if has_ate and self.ax_dynamics_twin is not None:
            self.ax_dynamics_twin.legend(loc="upper right", fontsize=8)

        self._apply_metric_mode()

    def _init_slider_and_controls(self) -> None:
        self.fig.subplots_adjust(bottom=0.15, right=0.87)
        slider_ax = self.fig.add_axes([0.12, 0.07, 0.65, 0.03])
        valmin = float(self.timestamps[0])
        valmax = float(self.timestamps[-1]) if len(self.timestamps) > 1 else valmin + 1e-3
        self.slider = Slider(
            slider_ax,
            label="time [s]",
            valmin=valmin,
            valmax=valmax,
            valinit=valmin,
        )
        self.slider.on_changed(self._on_slider)

        button_ax = self.fig.add_axes([0.8, 0.065, 0.12, 0.045])
        self.button = Button(button_ax, "Play")
        self.button.on_clicked(self._toggle_play)

        self.timer = self.fig.canvas.new_timer(interval=int(1000.0 / self.fps))
        self.timer.add_callback(self._step)

        radio_ax = self.fig.add_axes([0.9, 0.6, 0.08, 0.18])
        labels = list(self.view_modes.keys())
        self.view_radio = RadioButtons(radio_ax, labels, active=labels.index(self.view_mode))
        self.view_radio.on_clicked(self._on_view_change)

        metric_ax = self.fig.add_axes([0.9, 0.4, 0.08, 0.15])
        metric_labels = ["ATE + Vel", "ATE only", "Vel only"]
        self.metric_radio = RadioButtons(metric_ax, metric_labels, active=0)
        self.metric_radio.on_clicked(self._on_metric_change)

        if len(self.est_order) > 1:
            check_ax = self.fig.add_axes([0.9, 0.8, 0.08, 0.12])
            check_labels = [self.estimates[k]["label"] for k in self.est_order]
            visibility = [self.est_visibility[k] for k in self.est_order]
            self.est_checks = CheckButtons(check_ax, check_labels, visibility)
            self.est_checks.on_clicked(self._on_est_toggle)
        else:
            self.est_checks = None

        self.fig.canvas.mpl_connect("key_press_event", self._on_key_press)
        self.fig.canvas.mpl_connect("button_press_event", self._on_click_expand)

    def _init_factor_error_window(self) -> None:
        """Create a separate window to visualize factor error CSV data."""
        fe = self.factor_errors
        if fe is None:
            return

        # Identify BA runs by (timestamp, t0, t1) preserving order
        keys = list(zip(fe.get("timestamp", []), fe.get("t0", []), fe.get("t1", [])))
        run_indices = []
        seen = {}
        for k in keys:
            if k not in seen:
                seen[k] = len(seen)
            run_indices.append(seen[k])
        run_indices = np.array(run_indices, dtype=int)

        totals_before = fe.get("total_before", np.full_like(run_indices, np.nan, dtype=float))
        totals_after = fe.get("total_after", np.full_like(run_indices, np.nan, dtype=float))
        step_norm = fe.get("step_norm_max", np.full_like(run_indices, np.nan, dtype=float))

        iter_arr = np.asarray(fe.get("iter_idx", np.zeros(len(run_indices), dtype=float)))
        if iter_arr.shape[0] != len(run_indices):
            iter_arr = np.zeros(len(run_indices), dtype=float)
        iter_arr = np.nan_to_num(iter_arr, nan=0.0)
        iter_arr = iter_arr.astype(int)
        unique_iters = sorted(int(i) for i in np.unique(iter_arr)) or [0]
        initial_iter_idx = 0
        initial_iter = unique_iters[initial_iter_idx]

        fig = plt.figure(figsize=(12, 6))
        fig.subplots_adjust(bottom=0.17)
        gs = fig.add_gridspec(2, 2, height_ratios=[2, 1])
        ax_totals = fig.add_subplot(gs[0, :])
        ax_types = fig.add_subplot(gs[1, 0])
        ax_steps = fig.add_subplot(gs[1, 1])
        fig_time = plt.figure(figsize=(10, 4))
        ax_time = fig_time.add_subplot(111)
        fig_sym = plt.figure(figsize=(10, 4))
        ax_sym = fig_sym.add_subplot(111)

        # Plot total error before/after per BA run
        unique_runs = np.unique(run_indices)
        run_x = unique_runs

        def _compute_run_totals(iter_sel: int) -> tuple[np.ndarray, np.ndarray]:
            before_vals: list[float] = []
            after_vals: list[float] = []
            for r in unique_runs:
                mask = (run_indices == r) & (iter_arr == iter_sel)
                if not np.any(mask):
                    before_vals.append(np.nan)
                    after_vals.append(np.nan)
                else:
                    before_vals.append(float(np.nanmean(totals_before[mask])))
                    after_vals.append(float(np.nanmean(totals_after[mask])))
            return np.asarray(before_vals, dtype=float), np.asarray(after_vals, dtype=float)

        init_before, init_after = _compute_run_totals(initial_iter)
        run_before_line, = ax_totals.plot(run_x, init_before, label="total before", color="C1")
        run_after_line, = ax_totals.plot(run_x, init_after, label="total after", color="C2")
        ax_totals.set_title(f"Factor Graph Total Error per BA (iter {initial_iter})")
        ax_totals.set_xlabel("BA run index")
        ax_totals.set_ylabel("error")
        ax_totals.grid(True)
        ax_totals.legend()

        if len(unique_iters) > 1:
            iter_slider_ax = fig.add_axes([0.20, 0.05, 0.55, 0.04])
            iter_slider = Slider(
                iter_slider_ax,
                "iter",
                valmin=0,
                valmax=len(unique_iters) - 1,
                valinit=initial_iter_idx,
                valfmt="%d",
                valstep=1,
            )

            def _set_iter(iter_idx: int) -> None:
                iter_idx = int(np.clip(iter_idx, 0, len(unique_iters) - 1))
                iter_sel = unique_iters[iter_idx]
                before_vals, after_vals = _compute_run_totals(iter_sel)
                run_before_line.set_ydata(before_vals)
                run_after_line.set_ydata(after_vals)
                ax_totals.relim()
                ax_totals.autoscale_view()
                ax_totals.set_title(f"Factor Graph Total Error per BA (iter {iter_sel})")
                if hasattr(iter_slider, "valtext"):
                    iter_slider.valtext.set_text(str(iter_sel))
                fig.canvas.draw_idle()

            def _on_iter_slider(val):
                iter_idx = int(round(val))
                _set_iter(iter_idx)

            iter_slider.on_changed(_on_iter_slider)
                # retain handles to prevent garbage collection of widgets/figures
            self._fe_main_widgets = {
                    "fig": fig,
                    "ax_totals": ax_totals,
                    "iter_slider": iter_slider,
                    "run_before_line": run_before_line,
                    "run_after_line": run_after_line,
                }
        else:
            ax_totals.text(0.02, 0.95, "single iteration", transform=ax_totals.transAxes, fontsize=8, va="top")

        # Plot per-factor-type mean error_after
        ftypes = fe.get("factor_type", [])
        err_after = fe.get("error_after", [])
        if len(ftypes) and len(err_after):
            uniq_types = list(dict.fromkeys(ftypes))
            means = []
            for t in uniq_types:
                mask = np.array(ftypes) == t
                means.append(float(np.nanmean(np.array(err_after)[mask])))
            ax_types.bar(uniq_types, means, color="C0")
            ax_types.set_ylabel("mean error after")
            ax_types.set_title("Per-factor-type mean error")
            ax_types.tick_params(axis="x", rotation=30)
        else:
            ax_types.text(0.5, 0.5, "No factor rows", ha="center", va="center")
            ax_types.axis("off")

        # Plot max step norm per run
        if len(step_norm):
            run_step = []
            for r in unique_runs:
                mask = run_indices == r
                run_step.append(np.nanmax(step_norm[mask]))
            ax_steps.plot(run_x, run_step, marker="o", color="C3")
            ax_steps.set_ylabel("max ||step||")
            ax_steps.set_xlabel("BA run index")
            ax_steps.set_title("Optimizer step norms")
            ax_steps.grid(True)
        else:
            ax_steps.text(0.5, 0.5, "No step data", ha="center", va="center")
            ax_steps.axis("off")

        # Time vs factor error_after (all factors)
        ts_arr = fe.get("timestamp", np.array([], dtype=float))
        err_after_arr = fe.get("error_after", np.array([], dtype=float))
        ftype_arr = np.array(fe.get("factor_type", []))
        if len(ts_arr) and len(err_after_arr):
            uniq_types = list(dict.fromkeys(ftype_arr)) if len(ftype_arr) == len(ts_arr) else ["all"]
            for idx_t, tname in enumerate(uniq_types):
                if tname == "all":
                    mask = np.ones_like(ts_arr, dtype=bool)
                else:
                    mask = ftype_arr == tname
                ax_time.scatter(ts_arr[mask], err_after_arr[mask], s=10, alpha=0.6, label=tname)
            ax_time.set_title("Time vs factor error after")
            ax_time.set_xlabel("time [s] (BA run timestamp)")
            ax_time.set_ylabel("error after")
            ax_time.grid(True)
            ax_time.legend(loc="best", fontsize=8)
        else:
            ax_time.text(0.5, 0.5, "No factor error data", ha="center", va="center")
            ax_time.axis("off")

        # Time vs Hessian symmetry norms (BA H and Hg) if available
        h_sym_arr = np.asarray(fe.get("h_symmetry_norm", np.array([], dtype=float)))
        sym_arr = np.asarray(fe.get("hg_symmetry_norm", np.array([], dtype=float)))
        have_h = len(ts_arr) and len(h_sym_arr) == len(ts_arr) and not np.all(np.isnan(h_sym_arr))
        have_hg = len(ts_arr) and len(sym_arr) == len(ts_arr) and not np.all(np.isnan(sym_arr))
        if have_h or have_hg:
            if have_h:
                ax_sym.plot(
                    ts_arr,
                    h_sym_arr,
                    marker="o",
                    linestyle="none",
                    markersize=4,
                    alpha=0.7,
                    label="H (BA)"
                )
            if have_hg:
                ax_sym.plot(
                    ts_arr,
                    sym_arr,
                    marker="s",
                    linestyle="none",
                    markersize=4,
                    alpha=0.7,
                    label="Hg (GTSAM)"
                )
            ax_sym.set_title("Time vs Hessian symmetry (Frobenius)")
            ax_sym.set_xlabel("time [s] (BA run timestamp)")
            ax_sym.set_ylabel("||H - H^T||_F")
            ax_sym.grid(True)
            if have_h and have_hg:
                ax_sym.legend(loc="best", fontsize=8)
        else:
            ax_sym.text(0.5, 0.5, "No symmetry data", ha="center", va="center")
            ax_sym.axis("off")

        # Avoid tight_layout because of mixed manual axes (slider) and subplots.

        # --- Detail view per BA run with toggling buttons ---
        fig_det = plt.figure(figsize=(10, 5))
        ax_det = fig_det.add_subplot(111)

        # precompute arrays
        factor_idx = fe.get("factor_idx", np.array([], dtype=int))
        err_after_arr = fe.get("error_after", np.array([], dtype=float))
        ftype_arr = np.array(fe.get("factor_type", []))

        run_pos = 0  # current run index in unique_runs

        def _plot_run(idx: int) -> None:
            ax_det.clear()
            run_id = unique_runs[idx]
            mask = run_indices == run_id
            if not np.any(mask):
                ax_det.text(0.5, 0.5, f"No data for run {run_id}", ha="center", va="center")
            else:
                xs = factor_idx[mask]
                ys = err_after_arr[mask]
                labels = ftype_arr[mask] if len(ftype_arr) == len(run_indices) else None
                colors = ["C0" if lbl == "CombinedImuFactor" else "C1" if lbl == "LinearContainerFactor" else "C2" for lbl in labels] if labels is not None else None
                bars = ax_det.bar(xs, ys, color=colors)
                if labels is not None:
                    ax_det.set_xticks(xs)
                    ax_det.set_xticklabels(labels, rotation=45, ha="right")
                ax_det.set_title(f"Factor errors after optimization (run {idx} -> key {run_id})")
                ax_det.set_xlabel("factor index")
                ax_det.set_ylabel("error after")
                ax_det.grid(True)
            fig_det.canvas.draw_idle()

        def _next(_event):
            nonlocal run_pos
            run_pos = (run_pos + 1) % len(unique_runs)
            _plot_run(run_pos)

        def _prev(_event):
            nonlocal run_pos
            run_pos = (run_pos - 1) % len(unique_runs)
            _plot_run(run_pos)

        btn_ax_prev = fig_det.add_axes([0.70, 0.90, 0.08, 0.08])
        btn_ax_next = fig_det.add_axes([0.80, 0.90, 0.08, 0.08])
        slider_ax = fig_det.add_axes([0.10, 0.92, 0.55, 0.04])

        btn_prev = Button(btn_ax_prev, "Prev")
        btn_next = Button(btn_ax_next, "Next")
        run_slider = Slider(slider_ax, "run", valmin=0, valmax=len(unique_runs) - 1, valinit=run_pos, valfmt="%d")

        btn_prev.on_clicked(_prev)
        btn_next.on_clicked(_next)

        def _on_slider(val):
            nonlocal run_pos
            run_pos = int(np.clip(round(val), 0, len(unique_runs) - 1))
            _plot_run(run_pos)

        run_slider.on_changed(_on_slider)

        # Keep references to avoid garbage collection of widgets
        self._fe_detail_widgets = {
            "fig": fig_det,
            "ax": ax_det,
            "btn_prev": btn_prev,
            "btn_next": btn_next,
            "slider": run_slider,
        }

        _plot_run(run_pos)

    def _on_slider(self, val: float) -> None:
        if self.slider_internal:
            return
        idx = int(np.searchsorted(self.timestamps, val))
        idx = np.clip(idx, 0, len(self.timestamps) - 1)
        self._update_plot(idx)

    def _toggle_play(self, _event) -> None:
        self.playing = not self.playing
        self.button.label.set_text("Pause" if self.playing else "Play")
        if self.playing:
            self.timer.start()
        else:
            self.timer.stop()

    def _on_view_change(self, label: str) -> None:
        if label not in self.view_modes:
            return
        self.view_mode = label
        self.view_axes = self.view_modes[label]
        self._set_traj_labels()
        self._update_traj_limits()
        self._update_plot(self.idx)

    def _apply_metric_mode(self) -> None:
        ate_on = self.metric_mode in {"both", "ate"}
        vel_on = self.metric_mode in {"both", "vel"}

        if self.time_cursor_left is not None:
            self.time_cursor_left.set_visible(vel_on)
        if self.time_cursor_right is not None:
            self.time_cursor_right.set_visible(ate_on)

        for key in self.est_order:
            est_visible = self.est_visibility.get(key, True)
            show_vel = vel_on and est_visible
            show_ate = ate_on and est_visible

            if key in self.ang_full_lines:
                self.ang_full_lines[key].set_visible(show_vel)
            if key in self.ang_live_lines:
                self.ang_live_lines[key].set_visible(show_vel)
            if key in self.lin_full_lines:
                self.lin_full_lines[key].set_visible(show_vel)
            if key in self.lin_live_lines:
                self.lin_live_lines[key].set_visible(show_vel)

            if key in self.ate_full_lines:
                self.ate_full_lines[key].set_visible(show_ate)
            if key in self.ate_live_lines:
                self.ate_live_lines[key].set_visible(show_ate)

        if self.ax_dynamics_twin is not None:
            self.ax_dynamics_twin.get_yaxis().set_visible(ate_on)
        self.ax_dynamics.get_yaxis().set_visible(vel_on or not ate_on)
        self.fig.canvas.draw_idle()

    def _on_metric_change(self, label: str) -> None:
        mapping = {
            "ATE + Vel": "both",
            "ATE only": "ate",
            "Vel only": "vel",
        }
        mode = mapping.get(label, self.metric_mode)
        self.metric_mode = mode
        self._apply_metric_mode()

    def _copy_axis(self, src_ax: plt.Axes, dst_ax: plt.Axes) -> None:
        """Copy lines, scatters, limits, labels, and grid from src_ax to dst_ax."""
        for line in src_ax.get_lines():
            if not line.get_visible():
                continue
            label = line.get_label()
            dst_ax.plot(
                line.get_xdata(),
                line.get_ydata(),
                linestyle=line.get_linestyle(),
                linewidth=line.get_linewidth(),
                color=line.get_color(),
                marker=line.get_marker(),
                markersize=line.get_markersize(),
                label=label if not label.startswith("_") else None,
                alpha=line.get_alpha(),
            )
        for coll in src_ax.collections:
            if not coll.get_visible():
                continue
            offsets = coll.get_offsets()
            if offsets is None or len(offsets) == 0:
                continue
            sizes = coll.get_sizes()
            facecolor = coll.get_facecolor()[0] if len(coll.get_facecolor()) else None
            edgecolor = coll.get_edgecolor()[0] if len(coll.get_edgecolor()) else None
            dst_ax.scatter(
                offsets[:, 0],
                offsets[:, 1],
                s=sizes,
                c=[facecolor] if facecolor is not None else None,
                edgecolors=[edgecolor] if edgecolor is not None else None,
            )
        dst_ax.set_title(src_ax.get_title())
        dst_ax.set_xlabel(src_ax.get_xlabel())
        dst_ax.set_ylabel(src_ax.get_ylabel())
        dst_ax.set_xlim(src_ax.get_xlim())
        dst_ax.set_ylim(src_ax.get_ylim())
        dst_ax.set_xscale(src_ax.get_xscale())
        dst_ax.set_yscale(src_ax.get_yscale())
        if src_ax.get_aspect() == "equal":
            dst_ax.set_aspect("equal", adjustable="box")
        grid_on = any(gl.get_visible() for gl in src_ax.get_xgridlines()) or any(
            gl.get_visible() for gl in src_ax.get_ygridlines()
        )
        if grid_on:
            dst_ax.grid(True)

    def _open_popup(self, src_ax: plt.Axes) -> None:
        fig = plt.figure(figsize=(10, 6))
        if src_ax in {self.ax_dynamics, self.ax_dynamics_twin}:
            main_ax = fig.add_subplot(111)
            twin_ax = main_ax.twinx() if self.ax_dynamics_twin is not None else None
            self._copy_axis(self.ax_dynamics, main_ax)
            if twin_ax is not None and self.ax_dynamics_twin is not None:
                self._copy_axis(self.ax_dynamics_twin, twin_ax)
            handles, labels = main_ax.get_legend_handles_labels()
            if handles:
                main_ax.legend(handles, labels, loc="upper left")
            if twin_ax is not None:
                h2, l2 = twin_ax.get_legend_handles_labels()
                if h2:
                    twin_ax.legend(h2, l2, loc="upper right")
        elif src_ax is self.ax_image:
            popup_ax = fig.add_subplot(111)
            popup_ax.axis("off")
            if hasattr(self, "image_artist"):
                popup_ax.imshow(self.image_artist.get_array())
        else:
            popup_ax = fig.add_subplot(111)
            self._copy_axis(src_ax, popup_ax)
            handles, labels = popup_ax.get_legend_handles_labels()
            if handles:
                popup_ax.legend(handles, labels, loc="best")
        fig.suptitle(f"Expanded view: {src_ax.get_title() or src_ax.get_ylabel() or 'Plot'}")
        fig.tight_layout()
        fig.show()

    def _on_click_expand(self, event) -> None:
        if not event.dblclick:
            return
        if event.inaxes is None:
            return
        self._open_popup(event.inaxes)

    def _on_est_toggle(self, label: str) -> None:
        key = self.label_to_key.get(label)
        if key is None:
            return
        self.est_visibility[key] = not self.est_visibility[key]
        visible = self.est_visibility[key]
        if key in self.traj_lines:
            self.traj_lines[key].set_visible(visible)
        if key in self.traj_markers:
            self.traj_markers[key].set_visible(visible)
        if key in self.ang_live_lines:
            self.ang_live_lines[key].set_visible(visible)
        if key in self.ang_full_lines:
            self.ang_full_lines[key].set_visible(visible)
        if key in self.lin_live_lines:
            self.lin_live_lines[key].set_visible(visible)
        if key in self.lin_full_lines:
            self.lin_full_lines[key].set_visible(visible)
        if key in self.ate_live_lines:
            self.ate_live_lines[key].set_visible(visible)
        if key in self.ate_full_lines:
            self.ate_full_lines[key].set_visible(visible)
        self._apply_metric_mode()

    def _on_key_press(self, event) -> None:
        if event.key not in {"left", "right"}:
            return
        step = -1 if event.key == "left" else 1
        new_idx = np.clip(self.idx + step, 0, len(self.timestamps) - 1)
        self._update_plot(new_idx)

    def _step(self) -> None:
        if not self.playing:
            return
        next_idx = (self.idx + 1) % len(self.timestamps)
        self._update_plot(next_idx)
        if next_idx == len(self.timestamps) - 1:
            self.timer.stop()
            self.playing = False
            self.button.label.set_text("Play")

    def _update_plot(self, idx: int) -> None:
        self.idx = idx
        current_time = float(self.timestamps[idx])
        for key in self.est_order:
            info = self.estimates[key]
            if len(info["timestamps"]) == 0:
                continue
            est_idx = int(np.searchsorted(info["timestamps"], current_time, side="right") - 1)
            est_idx = np.clip(est_idx, 0, len(info["timestamps"]) - 1)
            R_t = info.get("transforms")
            if R_t and est_idx < len(R_t):
                R_mat, t_vec = R_t[est_idx]
                aligned_prefix = (info["xyz"][: est_idx + 1] @ R_mat.T) + t_vec
            else:
                aligned_prefix = info["xyz"][: est_idx + 1]
            est_proj = self._project_points(aligned_prefix)
            self.traj_lines[key].set_data(est_proj[:, 0], est_proj[:, 1])
            self.traj_markers[key].set_offsets(est_proj[-1][None, :])
            self.traj_lines[key].set_visible(self.est_visibility.get(key, True))
            self.traj_markers[key].set_visible(self.est_visibility.get(key, True))

        if self.gt_line is not None and self.gt_xyz is not None and self.gt_timestamps is not None:
            gt_idx = int(np.searchsorted(self.gt_timestamps, current_time, side="right"))
            gt_idx = np.clip(gt_idx, 1, len(self.gt_xyz))
            gt_proj = self._project_points(self.gt_xyz)
            gt_slice = gt_proj[:gt_idx]
            self.gt_line.set_data(gt_slice[:, 0], gt_slice[:, 1])
            if self.gt_marker is not None:
                gt_point = gt_proj[gt_idx - 1]
                self.gt_marker.set_offsets(np.array([[gt_point[0], gt_point[1]]]))
        if self.bias_cursor_gyro is not None:
            self.bias_cursor_gyro.set_xdata([current_time, current_time])
        if self.bias_cursor_accel is not None:
            self.bias_cursor_accel.set_xdata([current_time, current_time])
        if self.rpe_cursor is not None:
            self.rpe_cursor.set_xdata([current_time, current_time])
        if self.rpe_live_line is not None and self.rpe_times is not None and self.rpe_errors is not None:
            mask_rpe = self.rpe_times <= current_time
            self.rpe_live_line.set_data(self.rpe_times[mask_rpe], self.rpe_errors[mask_rpe])

        if self.time_cursor_left is not None:
            self.time_cursor_left.set_xdata([current_time, current_time])
        if self.time_cursor_right is not None:
            self.time_cursor_right.set_xdata([current_time, current_time])

        for key in self.est_order:
            info = self.estimates[key]
            visible = self.est_visibility.get(key, True)
            ts = info["timestamps"]
            mask_ts = ts <= current_time
            if key in self.ang_live_lines and info.get("angular_speed") is not None:
                self.ang_live_lines[key].set_data(ts[mask_ts], info["angular_speed"][mask_ts])
            if key in self.lin_live_lines and info.get("linear_speed") is not None:
                self.lin_live_lines[key].set_data(ts[mask_ts], info["linear_speed"][mask_ts])
            if key in self.ate_live_lines and info.get("ate_series") is not None and info.get("ate_times") is not None:
                mask_ate = info["ate_times"] <= current_time
                self.ate_live_lines[key].set_data(info["ate_times"][mask_ate], info["ate_series"][mask_ate])

        self._apply_metric_mode()

        if self.image_seq is not None:
            image = self.image_seq.get_image(current_time)
            if hasattr(self, "image_artist"):
                self.image_artist.set_data(image)
            else:
                self.image_artist = self.ax_image.imshow(image)
        self.fig.canvas.draw_idle()
        self.slider_internal = True
        self.slider.set_val(current_time)
        self.slider_internal = False

    def show(self) -> None:
        plt.show()


def _load_tartan_gt(gt_path: str) -> PoseTrajectory3D:
    data = np.loadtxt(gt_path)
    if data.ndim != 2 or data.shape[1] < 7:
        raise ValueError("Unexpected Tartan GT format; expected Nx7 array")
    if data.shape[1] > 7:
        data = data[:, :7]
    perm = [1, 2, 0, 4, 5, 3, 6]
    data = data[:, perm]
    timestamps = np.arange(len(data), dtype=float) / TARTAN_IMG_FREQ
    return PoseTrajectory3D(
        positions_xyz=data[:, :3],
        orientations_quat_wxyz=data[:, [6, 3, 4, 5]],
        timestamps=timestamps,
    )


def load_trajectories(
    est_path: str,
    gt_path: Optional[str],
    tartan_gt: bool = False,
    est_vis_path: Optional[str] = None,
) -> tuple[PoseTrajectory3D, Optional[PoseTrajectory3D], Optional[PoseTrajectory3D], ApeResult, ApeResult, RpeResult]:
    if not os.path.exists(est_path):
        raise FileNotFoundError(est_path)
    traj_est = file_interface.read_tum_trajectory_file(est_path)
    traj_est_vis: Optional[PoseTrajectory3D] = None
    traj_gt = None
    ape_info = ApeResult(rmse=None, stats=None)
    ape_vis_info = ApeResult(rmse=None, stats=None)
    rpe_info = RpeResult(times=None, errors=None, stats=None)
    if gt_path is None:
        if est_vis_path is not None:
            if not os.path.exists(est_vis_path):
                raise FileNotFoundError(est_vis_path)
            traj_est_vis = file_interface.read_tum_trajectory_file(est_vis_path)
        return traj_est, traj_est_vis, traj_gt, ape_info, ape_vis_info, rpe_info
    if not os.path.exists(gt_path):
        raise FileNotFoundError(gt_path)
    if tartan_gt:
        traj_gt = _load_tartan_gt(gt_path)
    else:
        traj_gt = file_interface.read_tum_trajectory_file(gt_path)
    traj_gt, traj_est = sync.associate_trajectories(traj_gt, traj_est)

    if est_vis_path is not None:
        if not os.path.exists(est_vis_path):
            raise FileNotFoundError(est_vis_path)
        traj_est_vis = file_interface.read_tum_trajectory_file(est_vis_path)
        traj_gt, traj_est_vis = sync.associate_trajectories(traj_gt, traj_est_vis)
        traj_gt, traj_est = sync.associate_trajectories(traj_gt, traj_est)
        traj_gt, traj_est_vis = sync.associate_trajectories(traj_gt, traj_est_vis)

    try:
        result = main_ape.ape(
            traj_gt,
            traj_est,
            est_name="traj",
            pose_relation=PoseRelation.translation_part,
            align=True,
            correct_scale=False,
        )
        stats_dict = dict(result.stats)
        ape_info = ApeResult(rmse=stats_dict.get("rmse"), stats=stats_dict)
    except np.linalg.LinAlgError:
        pass

    if traj_est_vis is not None:
        try:
            result_vis = main_ape.ape(
                traj_gt,
                traj_est_vis,
                est_name="traj_vis",
                pose_relation=PoseRelation.translation_part,
                align=True,
                correct_scale=False,
            )
            stats_dict_vis = dict(result_vis.stats)
            ape_vis_info = ApeResult(rmse=stats_dict_vis.get("rmse"), stats=stats_dict_vis)
        except np.linalg.LinAlgError:
            pass

    try:
        est_ts = np.asarray(traj_est.timestamps, dtype=float)
        if est_ts.size < 2:
            raise ValueError("Not enough samples for RPE")
        delta_frames = 1
        rpe_result = main_rpe.rpe(
            traj_gt,
            traj_est,
            est_name="traj",
            pose_relation=PoseRelation.translation_part,
            delta=delta_frames,
            delta_unit=Unit.frames,
            all_pairs=False,
            align=True,
            correct_scale=False,
        )
        rpe_stats = dict(rpe_result.stats)
        raw_errors = rpe_result.np_arrays.get("error_array")
        if raw_errors is not None:
            rpe_errors = np.asarray(raw_errors, dtype=float)
            if rpe_errors.size > 0:
                raw_times = rpe_result.np_arrays.get("timestamps")
                if raw_times is not None:
                    rpe_times_full = np.asarray(raw_times, dtype=float)
                else:
                    rpe_times_full = est_ts[-rpe_errors.size :]
                rpe_info = RpeResult(times=rpe_times_full, errors=rpe_errors, stats=rpe_stats)
    except (np.linalg.LinAlgError, ValueError):
        pass
    return traj_est, traj_est_vis, traj_gt, ape_info, ape_vis_info, rpe_info


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DVIO debugging GUI")
    parser.add_argument("--est", required=True, help="Estimated trajectory file in TUM format")
    parser.add_argument("--est-vis", help="Visual-only estimated trajectory file in TUM format")
    parser.add_argument("--gt", help="Ground-truth trajectory in TUM format")
    parser.add_argument("--bias", help="IMU bias CSV log")
    parser.add_argument("--data-h5", help="Source HDF5 file to fetch images")
    parser.add_argument("--camera", default="/ovc/left", help="Camera group inside the HDF5 file")
    parser.add_argument("--scale", type=float, default=1.0, help="Image rescale factor")
    parser.add_argument("--clahe", action="store_true", help="Apply CLAHE to images")
    parser.add_argument("--stride", type=int, default=1, help="Subsample ratio for camera frames")
    parser.add_argument("--fps", type=float, default=10.0, help="Playback FPS for the slider animation")
    parser.add_argument(
        "--tartan",
        action="store_true",
        help="Use TartanAir folder structure instead of HDF5 (derives scene root from --gt unless --tartan-root is set)",
    )
    parser.add_argument(
        "--tartan-root",
        help="Explicit path to the TartanAir scene root when --tartan is set",
    )
    parser.add_argument(
        "--tartan-side",
        choices=["left", "right"],
        default="left",
        help="Camera side to visualize when --tartan is set",
    )
    parser.add_argument(
        "--factor-errors",
        help="CSV file with factor error logs for extra visualization",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    factor_errors = load_factor_error_csv(args.factor_errors) if args.factor_errors else None
    traj_est, traj_est_vis, traj_gt, ape_result, ape_result_vis, rpe_result = load_trajectories(
        args.est, args.gt, tartan_gt=args.tartan, est_vis_path=args.est_vis
    )

    bias_log = BiasLog(args.bias) if args.bias else None
    image_seq = None
    if args.tartan:
        scene_root = args.tartan_root
        if scene_root is None:
            if args.gt is None:
                raise ValueError("--tartan requires --gt or an explicit --tartan-root path")
            scene_root = os.path.dirname(os.path.abspath(args.gt))
        image_seq = TartanImageSequence(
            scene_path=scene_root,
            side=args.tartan_side,
            scale=args.scale,
            clahe=args.clahe,
            stride=args.stride,
        )
    elif args.data_h5:
        image_seq = ImageSequence(
            h5_path=args.data_h5,
            camera=args.camera,
            scale=args.scale,
            clahe=args.clahe,
            stride=args.stride,
        )

    gui = TrajectoryGUI(
        traj_est=traj_est,
        traj_est_vis=traj_est_vis,
        traj_gt=traj_gt,
        bias_log=bias_log,
        image_seq=image_seq,
        ape_result=ape_result,
        ape_result_vis=ape_result_vis,
        rpe_result=rpe_result,
        factor_errors=factor_errors,
        fps=args.fps,
    )
    gui.show()


if __name__ == "__main__":
    main()
