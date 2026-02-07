import argparse
import cProfile
import os
import pstats
import time

import cv2
import evo.main_ape as main_ape
import gtsam
import h5py
import hdf5plugin
import numpy as np
from sympy import plot
import torch
from evo.core import sync
from evo.core.metrics import PoseRelation
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface
from scipy.spatial.transform import Rotation as R
from tqdm import tqdm

import argparse
import cProfile
import os
import pstats
from itertools import islice
from collections import OrderedDict
import time
import copy

import cv2
import evo.main_ape as main_ape
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from evo.core import sync
from evo.core.metrics import PoseRelation
from evo.core.trajectory import PoseTrajectory3D
from evo.tools import file_interface, plot
from scipy.spatial.transform import Rotation as R


from dpvo.config import cfg
from dpvo.deio import DEIO
from dpvo.event import (
    compute_remap,
    compute_stereo_rectification,
    to_voxel_grid,
    voxel_to_img,
)
from dpvo.parallel import pgenerator
from dpvo.plot_utils import (
    plot_trajectory,
    save_output_for_COLMAP,
    save_ply,
    save_point_cloud,
)
from dpvo.utils import Timer


def ev_generator(
    path, camera_name, period, t_limits=(None, None), scale=1.0, bins=5, stride=1,
    stereo_rect_map=None, stereo_intrinsics=None,
):
    f = h5py.File(path, "r")
    camera_model = f.get(f"{camera_name}/calib/camera_model")[()]
    distortion_coeffs = f.get(f"{camera_name}/calib/distortion_coeffs")[()]
    distortion_model = f.get(f"{camera_name}/calib/distortion_model")[()]
    intrinsics = f.get(f"{camera_name}/calib/intrinsics")[()] * scale
    resolution = f.get(f"{camera_name}/calib/resolution")[()] * scale
    H, W = int(resolution[1]), int(resolution[0])

    x = f.get(f"{camera_name}/x")
    y = f.get(f"{camera_name}/y")
    t = f.get(f"{camera_name}/t")
    p = f.get(f"{camera_name}/p")
    ms_map = f.get(f"{camera_name}/ms_map_idx")[()]

    if stereo_rect_map is not None and stereo_intrinsics is not None:
        rect_map = stereo_rect_map
        intrinsics_new = stereo_intrinsics
        print(f"[ev_generator] Using STEREO-RECTIFIED maps for {camera_name}")
    else:
        K = np.array(
            [
                [intrinsics[0], 0, intrinsics[2]],
                [0, intrinsics[1], intrinsics[3]],
                [0, 0, 1],
            ]
        )
        K_new, rect_map = compute_remap(K, distortion_coeffs, W, H)
        intrinsics_new = np.array([K_new[0, 0], K_new[1, 1], K_new[0, 2], K_new[1, 2]])

    duration = (t[-1] - t[0]) / 1e6

    N1, N2 = t_limits
    if N1 is None:
        N1 = 0
    if N2 is None:
        N2 = duration
    N1, N2 = int(N1 / period * 1e3), int(N2 / period * 1e3)

    print("camera_model", camera_model.decode())
    print("intrinsics", intrinsics)
    print("intrinsics_new", intrinsics_new)
    print("resolution", resolution)
    print("distortion_model", distortion_model.decode())
    print("distortion_coeffs", distortion_coeffs)
    print("duration", duration)
    print("number of events", len(t))

    for idx in tqdm(range(N1, N2, stride)):
        tperf = time.perf_counter()
        t0_ms = period * idx
        t1_ms = period * (idx + 1)

        idx0 = int(ms_map[t0_ms])
        idx1 = int(ms_map[t1_ms])
        idx1 = min(idx1, len(x))
        if idx0 == idx1:
            break

        tb = t[idx0:idx1]
        tp = p[idx0:idx1]
        tx = x[idx0:idx1]
        ty = y[idx0:idx1]
        if scale != 1.0:
            tx = (tx * scale).astype(np.int32)
            ty = (ty * scale).astype(np.int32)

        #print("event count", idx1 - idx0)

        rect = rect_map[ty, tx]
        x_rect = np.ascontiguousarray(rect[..., 0])
        y_rect = np.ascontiguousarray(rect[..., 1])

        tperf = time.perf_counter()
        voxel = to_voxel_grid(x_rect, y_rect, tb, tp, H, W, bins)
        #print("to_voxel_grid time", time.perf_counter() - tperf)

        yield (t1_ms / 1e3, voxel, intrinsics_new)


def read_extrinsic_cam(path, camera_name, camera2_name):
    """
    Read stereo extrinsic: T_right_to_left (transform from right camera to left camera).

    The CUDA BA code expects T_right_to_left for correct stereo disparity computation.
    """
    with h5py.File(path, "r") as h5:
        T_camera = h5[f"{camera_name}/calib/T_to_prophesee_left"][()]
        T_camera2 = h5[f"{camera2_name}/calib/T_to_prophesee_left"][()]

    # T_camera2_to_camera = T_right_to_left
    T_camera2_to_camera = T_camera @ np.linalg.inv(T_camera2)

    # convert to [x, y, z, qx, qy, qz, qw]
    r = R.from_matrix(T_camera2_to_camera[:3, :3])
    q = r.as_quat()
    extrinsic = np.hstack((T_camera2_to_camera[:3, 3], q))

    # Print baseline for verification
    baseline = np.linalg.norm(T_camera2_to_camera[:3, 3])
    print(f"[Stereo Extrinsic] T_right_to_left: t={T_camera2_to_camera[:3, 3]}, baseline={baseline:.4f}m")

    return extrinsic


def read_imu(path, imu_name):
    with h5py.File(path, "r") as h5:
        accel = h5[f"{imu_name}/accel"][()]
        gyro = h5[f"{imu_name}/omega"][()]
        ts = h5[f"{imu_name}/ts"][()] / 1e6

    all_imu = np.hstack((ts[:, None], gyro, accel))
    all_imu[:, 1:4] *= 180 / np.pi  # Convert gyro to degrees
    all_imu = all_imu[all_imu[:, 0].argsort()]  # Sort by timestamp
    return all_imu


def read_extrinsic_imu(path, imu_name, camera_name):
    with h5py.File(path, "r") as h5:
        T_imu = h5[f"{imu_name}/calib/T_to_prophesee_left"][()]
        T_camera = h5[f"{camera_name}/calib/T_to_prophesee_left"][()]

    T_imu_to_camera = T_camera @ np.linalg.inv(T_imu)
    return T_imu_to_camera


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_h5")
    parser.add_argument("--gt", default=None)
    parser.add_argument("--scene", default=None)
    parser.add_argument("--network", default="weights/devo.pth")
    parser.add_argument("--camera", default="/prophesee/left")
    parser.add_argument("--imu", default="/ovc/imu")
    parser.add_argument("--timeit", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--name", default="")
    parser.add_argument("--profile", type=str, default=None)
    parser.add_argument("--config", default="config/default.yaml")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--opts", nargs="+", default=[])
    parser.add_argument("--save_ply", action="store_true")
    parser.add_argument("--save_colmap", action="store_true")
    parser.add_argument("--save_trajectory", action="store_true")
    parser.add_argument("--period", type=int, default=100)
    parser.add_argument("--timeit-file", type=str, default=None)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--stop", type=float, default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--clahe", action="store_true")  # wont work
    parser.add_argument("--save_point_cloud", action="store_true")
    parser.add_argument("--save_matches", action="store_true")
    parser.add_argument("--stereo_rectify", action="store_true",
                        help="Enable stereo rectification (aligns epipolar lines horizontally)")
    parser.add_argument("--imu_params", nargs='*', type=float, default=[0.16, 0.05, 0.003, 4.0e-5], help="IMU parameters: [accel_noise, gyro_noise, accel_bias_rw, gyro_bias_rw]")
 # Live trajectory visualization arguments
    parser.add_argument("--live", action="store_true", help="Enable live trajectory visualization")
    parser.add_argument("--refresh_rate", type=float, default=2.0, help="Live plot refresh rate in seconds")
    parser.add_argument("--plot_mode", type=str, default="xyz", choices=["xy", "xz", "yz", "xyz"], help="Plot mode for trajectory visualization")
    parser.add_argument("--t_max", type=float, default=0.02, help="Max time for trajectory plot (seconds from start)")
    parser.add_argument("--align_live", action="store_true", help="Align trajectory to ground truth in live mode")
    parser.add_argument("--correct_scale_live", action="store_true", help="Correct scale during live alignment")
    parser.add_argument("--live_figsize", type=float, nargs=2, default=[10, 8], help="Figure size for live plot (width height)")
    parser.add_argument("--axis_equal", action="store_true", default=True, help="Use equal axis scaling")
    parser.add_argument("--align_interval", type=float, default=5.0, help="Interval in seconds for GT alignment and ATE calculation")

    args = parser.parse_args()

    cfg.merge_from_file(args.config)
    cfg.merge_from_list(args.opts)
    
     # Live trajectory plotter class
    class LiveTrajectoryPlotter:
        def __init__(self, gt_path=None, refresh_rate=2.0, plot_mode="xz", t_max=None,
                     align=True, correct_scale=False, figsize=(10, 8), axis_equal=True,
                     align_interval=100.0):
            self.gt_path = gt_path
            self.refresh_rate = refresh_rate
            self.plot_mode_str = plot_mode
            self.t_max = t_max
            self.align = align
            self.correct_scale = correct_scale
            self.figsize = figsize
            self.axis_equal = axis_equal
            self.align_interval = align_interval
            
            self.traj_ref = None
            if gt_path is not None:
                self.traj_ref = file_interface.read_tum_trajectory_file(gt_path)
            
            self._poses = None
            self._tstamps = None
            self._last_update = 0
            self._last_align = 0
            self._start_time = None
            self._cached_ate = None
            self._cached_aligned_positions = None
            self._cached_gt_positions = None
            
            # Set up plot mode
            self.plot_mode = {
                "xy": plot.PlotMode.xy,
                "xz": plot.PlotMode.xz,
                "yz": plot.PlotMode.yz,
                "xyz": plot.PlotMode.xyz,
            }.get(plot_mode, plot.PlotMode.xz)
            
            # Initialize figure with interactive mode
            plt.ion()  # Enable interactive mode
            self.fig = plt.figure(figsize=self.figsize)
            if self.plot_mode_str == "xyz":
                self.ax = self.fig.add_subplot(111, projection='3d')
            else:
                self.ax = self.fig.add_subplot(111)
            self.fig.canvas.manager.set_window_title('Live Trajectory Visualization')
            self.ax.set_title('Waiting for trajectory data...')
            plt.show(block=False)  # Show window immediately without blocking
            plt.pause(0.1)  # Small pause to ensure window appears
            
        def start(self):
            self._start_time = time.time()
            
        def stop(self):
            plt.ioff()
            plt.close(self.fig)
            
        def update_trajectory(self, poses, tstamps):
            """Update the trajectory data and redraw if enough time has passed (called from main thread)"""
            self._poses = poses.copy() if poses is not None else None
            self._tstamps = tstamps.copy() if tstamps is not None else None
            
            # Check if enough time has passed since last update
            current_time = time.time()
            if current_time - self._last_update >= self.refresh_rate:
                self._last_update = current_time
                
                # Check if we should do alignment (every align_interval seconds)
                do_align = False
                if self.traj_ref is not None and self.align:
                    if current_time - self._last_align >= self.align_interval:
                        self._last_align = current_time
                        do_align = True
                
                self._redraw(do_align=do_align)
                
        def _redraw(self, do_align=False):
            """Redraw the plot with current trajectory data"""
            poses = self._poses
            tstamps = self._tstamps
                
            if poses is None or len(poses) < 2:
                return
                
            try:
                # Get positions directly from poses array (x, y, z are first 3 columns)
                positions = poses[:, :3]
                ate_str = ""
                gt_positions = None
                
                # Do alignment if requested
                if do_align and self.traj_ref is not None and len(poses) >= 3:
                    try:
                        traj_est = PoseTrajectory3D(
                            positions_xyz=poses[:, :3],
                            orientations_quat_wxyz=poses[:, [6, 3, 4, 5]],
                            timestamps=tstamps,
                        )
                        
                        traj_ref_sync, traj_est_sync = sync.associate_trajectories(
                            copy.deepcopy(self.traj_ref), copy.deepcopy(traj_est)
                        )
                        
                        if traj_est_sync.num_poses >= 3:
                            traj_est_sync.align(traj_ref_sync, correct_scale=self.correct_scale)
                            
                            # Calculate ATE
                            result = main_ape.ape(
                                traj_ref_sync,
                                traj_est_sync,
                                est_name="traj",
                                pose_relation=PoseRelation.translation_part,
                                align=False,
                                correct_scale=False,
                            )
                            
                            # Cache results
                            self._cached_ate = result.stats['rmse']
                            self._cached_aligned_positions = traj_est_sync.positions_xyz
                            self._cached_gt_positions = traj_ref_sync.positions_xyz
                            print(f"[ALIGN] ATE: {self._cached_ate:.3f}m (aligned {traj_est_sync.num_poses}")
                    except Exception as e:
                        print(f"Alignment error: {e}")
                
                # Use cached ATE if available
                if self._cached_ate is not None:
                    ate_str = f" | ATE: {self._cached_ate:.3f}m"
                
                # Clear and redraw
                self.ax.clear()
                
                # Plot ground truth if we have cached aligned positions
                if self._cached_gt_positions is not None:
                    gt_pos = self._cached_gt_positions
                    if self.plot_mode_str == "xy":
                        self.ax.plot(gt_pos[:, 0], gt_pos[:, 1], '--', color='gray', linewidth=1.5, label='Ground Truth')
                    elif self.plot_mode_str == "xz":
                        self.ax.plot(gt_pos[:, 0], gt_pos[:, 2], '--', color='gray', linewidth=1.5, label='Ground Truth')
                    elif self.plot_mode_str == "yz":
                        self.ax.plot(gt_pos[:, 1], gt_pos[:, 2], '--', color='gray', linewidth=1.5, label='Ground Truth')
                    elif self.plot_mode_str == "xyz":
                        self.ax.plot(gt_pos[:, 0], gt_pos[:, 1], gt_pos[:, 2], '--', color='gray', linewidth=1.5, label='Ground Truth')
                
                # Use aligned positions if available, otherwise raw
                plot_positions = self._cached_aligned_positions if self._cached_aligned_positions is not None else positions
                
                # Simple matplotlib plotting based on plot mode
                if self.plot_mode_str == "xy":
                    self.ax.plot(plot_positions[:, 0], plot_positions[:, 1], '-', color='blue', linewidth=2, label='Estimated')
                    self.ax.scatter([plot_positions[-1, 0]], [plot_positions[-1, 1]], c='red', s=100, marker='o', zorder=5, label='Current')
                    self.ax.set_xlabel('X (m)')
                    self.ax.set_ylabel('Y (m)')
                elif self.plot_mode_str == "xz":
                    self.ax.plot(plot_positions[:, 0], plot_positions[:, 2], '-', color='blue', linewidth=2, label='Estimated')
                    self.ax.scatter([plot_positions[-1, 0]], [plot_positions[-1, 2]], c='red', s=100, marker='o', zorder=5, label='Current')
                    self.ax.set_xlabel('X (m)')
                    self.ax.set_ylabel('Z (m)')
                elif self.plot_mode_str == "yz":
                    self.ax.plot(plot_positions[:, 1], plot_positions[:, 2], '-', color='blue', linewidth=2, label='Estimated')
                    self.ax.scatter([plot_positions[-1, 1]], [plot_positions[-1, 2]], c='red', s=100, marker='o', zorder=5, label='Current')
                    self.ax.set_xlabel('Y (m)')
                    self.ax.set_ylabel('Z (m)')
                elif self.plot_mode_str == "xyz":
                    self.ax.plot(plot_positions[:, 0], plot_positions[:, 1], plot_positions[:, 2], '-', color='blue', linewidth=2, label='Estimated')
                    self.ax.scatter([plot_positions[-1, 0]], [plot_positions[-1, 1]], [plot_positions[-1, 2]], c='red', s=100, marker='o', zorder=5, label='Current')
                    self.ax.set_xlabel('X (m)')
                    self.ax.set_ylabel('Y (m)')
                    self.ax.set_zlabel('Z (m)')
                
                # Set title with stats
                elapsed = time.time() - self._start_time if self._start_time else 0
                title = f"Live Trajectory | Poses: {len(poses)} | Time: {elapsed:.1f}s{ate_str}"
                self.ax.set_title(title)
                self.ax.legend(loc='upper right')
                
                if self.axis_equal and self.plot_mode_str != "xyz":
                    self.ax.set_aspect('equal')
                
                # Force update the display
                self.fig.canvas.draw()
                self.fig.canvas.flush_events()
                plt.pause(0.01)
                
            except Exception as e:
                print(f"Live plot error: {e}")
                import traceback
                traceback.print_exc()
    
    # Initialize live plotter if enabled
    live_plotter = None
    if args.live:
        live_plotter = LiveTrajectoryPlotter(
            gt_path=args.gt,
            refresh_rate=args.refresh_rate,
            plot_mode=args.plot_mode,
            t_max=args.t_max,
            align=args.align_live or args.gt is not None,
            correct_scale=args.correct_scale_live,
            figsize=tuple(args.live_figsize),
            axis_equal=args.axis_equal,
            align_interval=args.align_interval,
        )
        live_plotter.start()

    def _vec7_to_mat44(vec7):
        t = np.array(vec7[:3], dtype=np.float64)
        q = np.array(vec7[3:], dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = R.from_quat(q).as_matrix()
        T[:3, 3] = t
        return T

    if args.scene is not None:
        scene = args.scene
    else:
        scene = os.path.splitext(os.path.basename(args.data_h5))[0]
    print(f"Processing M3ED_{scene}{args.name}")

    if args.profile:
        profile = cProfile.Profile()
        profile.enable()

    with torch.no_grad():
        with h5py.File(args.data_h5, "r") as f:
            resolution = f.get(f"{args.camera}/calib/resolution")[()] * args.scale
            H, W = int(resolution[1]), int(resolution[0])
            bins = 5

        camera_right = args.camera.replace("left", "right")

        # --- stereo rectification or standard undistortion ---
        stereo = None
        if args.stereo_rectify:
            stereo = compute_stereo_rectification(
                args.data_h5, args.camera, camera_right, args.scale
            )
            extrinsics = stereo["extrinsic"]
        else:
            extrinsics = read_extrinsic_cam(
                args.data_h5, args.camera, camera_right
            )

        slam = DEIO(
            cfg,
            args.network,
            ht=H,
            wd=W,
            show=args.show,
            extrinsics=extrinsics,
            enable_timing=args.timeit,
            timing_file=args.timeit_file,
        )

        slam.Ti1c = read_extrinsic_imu(args.data_h5, args.imu, args.camera)
        if args.stereo_rectify:
            R1_homo = np.eye(4)
            R1_homo[:3, :3] = stereo["R1"]
            slam.Ti1c = R1_homo @ slam.Ti1c
            print(f"[Stereo Rectify] Updated IMU-to-camera extrinsic with R1")
        slam.Tbc = gtsam.Pose3(slam.Ti1c)
        #make imu params such that it is an argument to be passed
        slam.state.set_imu_params(args.imu_params)
        slam.all_imu = read_imu(args.data_h5, args.imu)

        gen_kwargs_left = dict(
            path=args.data_h5,
            camera_name=args.camera,
            period=args.period,
            t_limits=(args.start, args.stop),
            scale=args.scale,
            bins=bins,
            stride=args.stride,
        )
        gen_kwargs_right = dict(
            path=args.data_h5,
            camera_name=camera_right,
            period=args.period,
            t_limits=(args.start, args.stop),
            scale=args.scale,
            bins=bins,
            stride=args.stride,
        )
        if stereo is not None:
            gen_kwargs_left["stereo_rect_map"] = stereo["rect_map_left"]
            gen_kwargs_left["stereo_intrinsics"] = stereo["intrinsics_left"]
            gen_kwargs_right["stereo_rect_map"] = stereo["rect_map_right"]
            gen_kwargs_right["stereo_intrinsics"] = stereo["intrinsics_right"]

        generator1 = pgenerator(ev_generator, **gen_kwargs_left, size=10)
        generator2 = pgenerator(ev_generator, **gen_kwargs_right, size=10)

        for i, ((t1, voxel1, intrinsics1), (t2, voxel2, intrinsics2)) in enumerate(
            zip(generator1, generator2, strict=False)
        ):
            if args.show:
                #render only the quarter of the resolution for speed    
                
                image1 = voxel_to_img(voxel1)
                image2 = voxel_to_img(voxel2)
                image1 = cv2.resize(image1, (W // 4, H // 4))
                image2 = cv2.resize(image2, (W // 4, H // 4))   
                concat = cv2.hconcat([image1, image2])
                cv2.imshow("concat", concat)
                cv2.waitKey(1)

            voxel1 = torch.from_numpy(voxel1).cuda()
            intrinsics1 = torch.from_numpy(intrinsics1).cuda()

            voxel2 = torch.from_numpy(voxel2).cuda()
            intrinsics2 = torch.from_numpy(intrinsics2).cuda()

            with Timer("total", enabled=args.timeit, file=args.timeit_file):
                slam(t1, (voxel1, voxel2), (intrinsics1, intrinsics2))
                
                        # Update live trajectory visualization
            if live_plotter is not None and slam.n > 1:
                try:
                    # Get current trajectory estimate
                    current_poses, current_tstamps = slam.get_current_trajectory()
                    if current_poses is not None and len(current_poses) > 1:
                        live_plotter.update_trajectory(current_poses, current_tstamps)
                    elif i % 100 == 0:  # Debug every 100 frames
                        print(f"[DEBUG] Frame {i}: poses={current_poses is not None}, n={slam.n}, counter={slam.counter}")
                except Exception as e:
                    print(f"Live update error: {e}")  # Debug output

        # Stop live plotter before final processing
        if live_plotter is not None:
            live_plotter.stop()

            if args.save_matches and slam.concatenated_image is not None:
                os.makedirs(f"saved_matches/M3ED_{scene}{args.name}", exist_ok=True)
                cv2.imwrite(
                    f"saved_matches/M3ED_{scene}{args.name}/{i:06d}.jpg",
                    slam.concatenated_image,
                )

        points = slam.pg.points_.cpu().numpy()[: slam.m]
        colors = slam.pg.colors_.view(-1, 3).cpu().numpy()[: slam.m]
        points_idx = slam.pg.tstamps_[slam.pg.ix[: slam.m].cpu().numpy()]

        poses, tstamps = slam.terminate()

    if args.profile:
        profile.disable()

        with open(args.profile, "w") as f:
            stats = pstats.Stats(profile, stream=f)
            stats = stats.strip_dirs().sort_stats("cumtime")
            stats.print_stats()

    traj_est = PoseTrajectory3D(
        positions_xyz=poses[:, :3],
        orientations_quat_wxyz=poses[:, [6, 3, 4, 5]],
        timestamps=tstamps,
    )

    if args.save_trajectory:
        os.makedirs("saved_trajectories", exist_ok=True)
        file_interface.write_tum_trajectory_file(
            f"saved_trajectories/M3ED_{scene}{args.name}.txt", traj_est
        )

    if args.save_ply:
        save_ply(scene, points, colors)

    if args.save_colmap:
        save_output_for_COLMAP(scene, traj_est, points, colors, *intrinsics1, H, W)

    if args.save_point_cloud:
        os.makedirs("saved_point_clouds", exist_ok=True)
        save_point_cloud(
            f"saved_point_clouds/M3ED_{scene}{args.name}.viz.txt",
            traj_est,
            points,
            points_idx,
            colors,
        )

    ate_score = None
    if args.gt is not None:
        traj_ref = file_interface.read_tum_trajectory_file(args.gt)
        traj_ref, traj_est = sync.associate_trajectories(
            traj_ref, traj_est, max_diff=0.1
        )

        try:
            result = main_ape.ape(
                traj_ref,
                traj_est,
                est_name="traj",
                pose_relation=PoseRelation.translation_part,
                align=True,
                correct_scale=False,
            )
            ate_score = result.stats["rmse"]
            print(f"ATE: {ate_score:.03f}")
            print(result.stats)
            plot_name = f"M3ED {scene} (ATE: {ate_score:.03f})"
        except np.linalg.LinAlgError:
            print("Error in trajectory association, skipping ATE calculation.")
            ate_score = None
            plot_name = f"M3ED {scene} (ATE: NaN)"
    else:
        plot_name = f"M3ED {scene}"

    if args.plot:
        os.makedirs("trajectory_plots", exist_ok=True)
        plot_trajectory(
            traj_est,
            traj_ref if ate_score is not None else None,
            plot_name,
            f"trajectory_plots/M3ED_{scene}{args.name}.pdf",
            align=True,
            correct_scale=False,
        )


if __name__ == "__main__":
    main()
