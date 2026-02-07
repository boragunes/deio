import copy
import math

import gtsam
import numpy as np
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from gtsam.symbol_shorthand import B, V, X
from scipy.spatial.transform import Rotation

from . import altcorr, fastba, lietorch
from . import geo as trans
from . import projective_ops as pops
from .lietorch import SE3
from .multi_sensor import MultiSensorState
from .net import eVONet
from .patchgraph import PatchGraph
from .utils import Timer, flatmeshgrid

import csv
from pathlib import Path

mp.set_start_method("spawn", True)

autocast = torch.amp.autocast
Id = SE3.Identity(1, device="cuda")


class DEIO:
    def __init__(
        self,
        cfg,
        network,
        ht=480,
        wd=640,
        viz=False,
        show=False,
        enable_timing=False,
        timing_file=None,
        extrinsics=np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32),
        dim_inet=384,
        dim_fnet=128,
        dim=32,
    ):
        self.cfg = cfg
        self.evs = True

        self.dim_inet = dim_inet
        self.dim_fnet = dim_fnet
        self.dim = dim

        self.args = cfg
        self.load_weights(network)
        self.is_initialized = False
        self.enable_timing = enable_timing
        self.timing_file = timing_file

        self.M = self.cfg.PATCHES_PER_FRAME
        self.N = self.cfg.BUFFER_SIZE

        self.ht = ht  # image height
        self.wd = wd  # image width

        RES = self.RES

        self.stereo = True

        ### state attributes ###
        self.tlist = []
        self.counter = 0

        # keep track of global-BA calls
        self.ran_global_ba = np.zeros(100000, dtype=bool)

        self.flow_data = {}

        # dummy image for visualization
        self.image_ = torch.zeros(self.ht, self.wd, 3, dtype=torch.uint8, device="cpu")
        ### network attributes ###
        if self.cfg.MIXED_PRECISION:
            self.kwargs = kwargs = {"device": "cuda", "dtype": torch.half}
        else:
            self.kwargs = kwargs = {"device": "cuda", "dtype": torch.float}

        ### frame memory size ###
        self.pmem = self.mem = 36  # 32
        if self.cfg.LOOP_CLOSURE:
            self.last_global_ba = -1000  # keep track of time since last global opt
            self.pmem = self.cfg.MAX_EDGE_AGE  # patch memory

        self.imap_ = torch.zeros(self.pmem, self.M, self.dim_inet, **kwargs)
        self.gmap_ = torch.zeros(
            self.pmem, self.M, self.dim_fnet, self.P, self.P, **kwargs
        )

        ht = int(ht // RES)
        wd = int(wd // RES)

        self.pg = PatchGraph(self.cfg, self.P, self.dim_inet, self.pmem, **kwargs)

        self.fmap1_ = torch.zeros(
            1, self.mem, self.dim_fnet, int(ht // 1), int(wd // 1), **kwargs
        )
        self.fmap2_ = torch.zeros(
            1, self.mem, self.dim_fnet, int(ht // 4), int(wd // 4), **kwargs
        )
        self.fmap1_s_ = torch.zeros(
            1, self.mem, self.dim_fnet, int(ht // 1), int(wd // 1), **kwargs
        )
        self.fmap2_s_ = torch.zeros(
            1, self.mem, self.dim_fnet, int(ht // 4), int(wd // 4), **kwargs
        )

        # feature pyramid
        self.pyramid = (self.fmap1_, self.fmap2_)
        self.pyramid_s = (self.fmap1_s_, self.fmap2_s_)

        extrinsics = torch.from_numpy(extrinsics).cuda()
        self.extrinsics = extrinsics.view(1, 7).float()

        # Print stereo baseline for debugging scale issues
        baseline = np.linalg.norm(extrinsics[:3].cpu().numpy())
        print(f"\033[33m[DEIO] Stereo extrinsics: t=[{extrinsics[0]:.4f}, {extrinsics[1]:.4f}, {extrinsics[2]:.4f}], baseline={baseline:.4f}m\033[0m")
        if baseline < 0.01:
            print(f"\033[31m[WARNING] Stereo baseline is very small ({baseline:.6f}m)! This will not provide good scale constraints.\033[0m")

        self.viewer = None

        ### event-based DBA (all times should have been offset by a time offset)
        self.state = MultiSensorState()
        # Pose estimation state
        self.last_t0 = 0  # t0 of the previous frame
        self.last_t1 = 0  # t1 of the previous frame
        self.cur_graph = None  # The current graph maintained by gtsam
        self.cur_result = None  # The result of gtsam optimization

        ### Record the marginalized matrix
        self.marg_factor = None  # This is the marginalization factor
        self.prior_factor_map = {}  # Used to store the prior map? See the set_prior() function
        self.cur_ii = None
        self.cur_jj = None
        self.cur_kk = None
        # Stores all the optical flow under the current window
        self.cur_target = None
        # Stores the weights of all the optical flow under the current window
        self.cur_weight = None
        self.cur_target_s = None
        self.cur_weight_s = None

        self.imu_enabled = False
        self.ignore_imu = False

        # IMU-Camera Extrinsics. extrinsics, need to be set in the main .py
        self.Ti1c = None  # shape = (4,4) (the transformation matrix from camera to IMU)
        self.Tbc = None  # gtsam.Pose3 (the pose of the IMU-Camera Extrinsics represented in the form of gtsam.Pose3)
        self.tbg = None  # shape = (3) This is probably the transformation from gravity g to IMU

        self.reinit = False  # Re-initialize
        self.vi_init_time = 0.0  # The time of visual-inertial initialization
        self.vi_init_t1 = -1  # t1 of visual-inertial initialization
        self.vi_warmup = self.cfg.VI_WARM_UP_N
        # The visual warmup starts initialization after 12 frames
        # STEREO FIX: Use symmetric translation sigma - asymmetric z (0.0001) prevented scale correction
        # For stereo, all translation directions should have similar uncertainty
        self.init_pose_sigma = np.array([0.1, 0.1, 0.1, 0.001, 0.001, 0.001])
        self.init_bias_sigma = np.array([0.5, 0.5, 0.5, 0.05, 0.05, 0.05])
        self.init_vel_sigma = np.array([0.5, 0.5, 0.5])  # Velocity prior sigma

        # local optimization window
        # Starting frame index
        self.t0 = 0
        # Ending frame index (should also be the index of the current input data)
        self.t1 = 0

        self.all_imu = None  # All IMU data (read in from the previous file)
        self.cur_imu_ii = 0  # The index of the current IMU data being processed
        self.is_init = False  # Is IMU initialized
        self.is_init_VI = False  # Is visual-inertial initialized

        # Whether to perform visual estimation only. When cfg.ENALBE_IMU is False, only visual estimation is performed and visual_only is true. When cfg.ENALBE_IMU is True, visual_only is False.
        self.visual_only = True
        self.visual_only_init = False

        # True # Whether to perform high-frequency output
        self.high_freq_output = False

        # visualization/output
        self.plt_pos = [[], []]
        # X, Y
        self.plt_pos_ref = [[], []]
        # X, Y
        self.refTw = np.eye(4, 4)
        self.poses_save = []
        # Record poses
        
        
        #---------- IMU bias logging ----------
        # Set IMU_BIAS_LOG_FILE in cfg to control the output file.
        # If set to "" or None, bias logging is disabled.
        bias_log_file = getattr(self.cfg, "IMU_BIAS_LOG_FILE", "imu_biases.csv")
        self.bias_log_path = Path(bias_log_file) if bias_log_file else None
        self._bias_header_written = False
        # --------------------------------------
        # Factor error logging (visual / IMU / priors / marginalization)
        factor_err_file = getattr(self.cfg, "FACTOR_ERROR_LOG_FILE", "factor_errors.csv")
        self.factor_error_log_path = Path(factor_err_file) if factor_err_file else None
        self._factor_error_header_written = False
        # --------------------------------------

    # Used to set prior_factor_map
    def set_prior(self, t0, t1):
        for i in range(t0, t0 + 2):
            self.prior_factor_map[i] = []
            init_pose_sigma = self.init_pose_sigma
            if len(self.init_pose_sigma.shape) > 1:
                init_pose_sigma = self.init_pose_sigma[i - t0]
            self.prior_factor_map[i].append(
                gtsam.PriorFactorPose3(
                    X(i),
                    self.state.wTbs[i],
                    gtsam.noiseModel.Diagonal.Sigmas(init_pose_sigma),
                )
            )
            if not self.ignore_imu:
                self.prior_factor_map[i].append(
                    gtsam.PriorFactorConstantBias(
                        B(i),
                        self.state.bs[i],
                        gtsam.noiseModel.Diagonal.Sigmas(self.init_bias_sigma),
                    )
                )
                # STEREO FIX: Add velocity prior to prevent velocity drift causing scale issues
                self.prior_factor_map[i].append(
                    gtsam.PriorFactorVector(
                        V(i),
                        self.state.vs[i],
                        gtsam.noiseModel.Diagonal.Sigmas(self.init_vel_sigma),
                    )
                )
            self.last_t0 = t0
            self.last_t1 = t1

    def load_weights(self, network):
        # load network from checkpoint file
        if isinstance(network, str):
            print(f"Loading from {network}")
            checkpoint = torch.load(network)
            # TODO infer dim_inet=self.dim_inet, dim_fnet=self.dim_fnet, dim=self.dim
            self.network = eVONet(
                dim_inet=self.dim_inet,
                dim_fnet=self.dim_fnet,
                dim=self.dim,
                patch_selector=self.cfg.PATCH_SELECTOR,
            )
            if "model_state_dict" in checkpoint:
                self.network.load_state_dict(checkpoint["model_state_dict"])
            else:
                # legacy
                from collections import OrderedDict

                new_state_dict = OrderedDict()
                for k, v in checkpoint.items():
                    if "update.lmbda" not in k:
                        new_state_dict[k.replace("module.", "")] = v
                self.network.load_state_dict(new_state_dict)

        else:
            self.network = network

        # steal network attributes
        self.dim_inet = self.network.dim_inet
        self.dim_fnet = self.network.dim_fnet
        self.dim = self.network.dim
        self.RES = self.network.RES
        self.P = self.network.P

        self.network.cuda()
        self.network.eval()

    @property
    def poses(self):
        return self.pg.poses_.view(1, self.N, 7)

    @property
    def patches(self):
        return self.pg.patches_.view(1, self.N * self.M, 3, 3, 3)

    @property
    def intrinsics(self):
        return self.pg.intrinsics_.view(1, self.N, 4)

    @property
    def intrinsics_s(self):
        return self.pg.intrinsics_s_.view(1, self.N, 4)

    @property
    def ix(self):
        return self.pg.index_.view(-1)

    @property
    def imap(self):
        return self.imap_.view(1, self.pmem * self.M, self.dim_inet)

    @property
    def gmap(self):
        return self.gmap_.view(1, self.pmem * self.M, self.dim_fnet, 3, 3)

    @property
    def n(self):
        return self.pg.n

    @n.setter
    def n(self, val):
        self.pg.n = val

    @property
    def m(self):
        return self.pg.m

    @m.setter
    def m(self, val):
        self.pg.m = val

    def get_pose(self, t):
        if t in self.traj:
            return SE3(self.traj[t])

        t0, dP = self.pg.delta[t]
        return dP * self.get_pose(t0)
    
    def get_current_trajectory(self):
        """Get current trajectory estimate without running terminate/final optimization.
        Returns poses and timestamps for all frames processed so far."""
        if self.n < 2:
            return None, None
        
        try:
            # Simply return the keyframe poses we have
            # Get poses directly from pg.poses_ for keyframes
            n_poses = min(self.n, len(self.tlist))
            if n_poses < 2:
                return None, None
            
            # Collect keyframe poses
            poses_list = []
            for i in range(n_poses):
                poses_list.append(SE3(self.pg.poses_[i]))
            
            poses = lietorch.stack(poses_list, dim=0)
            poses = poses.inv().data.cpu().numpy()
            
            # Get timestamps for keyframes
            tstamps = []
            for i in range(n_poses):
                frame_idx = self.pg.tstamps_[i]
                if isinstance(frame_idx, torch.Tensor):
                    frame_idx = frame_idx.item()
                if frame_idx < len(self.tlist):
                    tstamps.append(self.tlist[frame_idx])
                else:
                    tstamps.append(float(frame_idx))  # Fallback
            
            tstamps = np.array(tstamps, dtype=np.float64)
            
            return poses, tstamps
        except Exception as e:
            print(f"get_current_trajectory error: {e}")
            import traceback
            traceback.print_exc()
            return None, None


    def terminate(self):
        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.long_term_lc.terminate(self.n)

        if self.cfg.LOOP_CLOSURE:
            self.append_factors(*self.pg.edges_loop())

        for _ in range(12):
            self.ran_global_ba[self.n] = False
            self.update()

        if self.cfg.LOOP_CLOSURE:
            """ interpolate missing poses """
            self.traj = {}
            for i in range(self.n):
                self.traj[self.pg.tstamps_[i]] = self.pg.poses_[i]

            poses = [self.get_pose(t) for t in range(self.counter)]
            poses = lietorch.stack(poses, dim=0)
            poses = poses.inv().data.cpu().numpy()
            # Note that all are stored as w2c, and need to be changed to c2w when outputting
            tstamps = np.array(self.tlist, dtype=np.float64)
            if self.viewer is not None:
                self.viewer.join()
        else:
            # Get tstamps and poses from self.poses_save. The first element of each row in self.poses_save is the time, and the other seven are the pose
            poses = np.array(self.poses_save)[:, 1:]
            # Get timestamps
            tstamps = np.array(self.poses_save, dtype=np.float64)[:, 0]

        # Poses: x y z qx qy qz qw
        return poses, tstamps

    def corr(self, coords, indicies=None):
        """local correlation volume"""
        ii, jj = indicies if indicies is not None else (self.pg.kk, self.pg.jj)
        ii1 = ii % (self.M * self.pmem)
        jj1 = jj % (self.mem)
        corr1 = altcorr.corr(self.gmap, self.pyramid[0], coords / 1, ii1, jj1, 3)
        corr2 = altcorr.corr(self.gmap, self.pyramid[1], coords / 4, ii1, jj1, 3)
        return torch.stack([corr1, corr2], -1).view(1, len(ii), -1)

    def _get_line_search_mode(self):
        """Normalize STEREO_LINE_SEARCH config to string mode.
        Returns: "off", "mask", or "1d"
        Backward compat: True → "mask", False → "off"
        """
        val = getattr(self.cfg, 'STEREO_LINE_SEARCH', 'off')
        if val is True or val == 'True':
            return 'mask'
        if val is False or val == 'False':
            return 'off'
        return str(val).lower()

    def corr_s(self, coords, indicies=None):
        """local correlation volume for stereo (right camera)"""
        ii, jj = indicies if indicies is not None else (self.pg.kk, self.pg.jj)
        ii1 = ii % (self.M * self.pmem)
        jj1 = jj % (self.mem)

        ls_mode = self._get_line_search_mode()

        if ls_mode == '1d':
            # Efficient 1D CUDA kernel — only computes along horizontal epipolar line
            # Returns shape [B, edges, 2R+1, P_h, P_w] (no y-offset dimension)
            R = 3
            corr1_1d = altcorr.corr_1d(self.gmap, self.pyramid_s[0], coords / 1, ii1, jj1, R)
            corr2_1d = altcorr.corr_1d(self.gmap, self.pyramid_s[1], coords / 4, ii1, jj1, R)

            # Pad into [B, edges, 2R+1, 2R+1, P_h, P_w] for GRU compatibility
            D = 2 * R + 1  # = 7
            shape = list(corr1_1d.shape)  # [B, edges, 7, P_h, P_w]
            pad_shape = [shape[0], shape[1], D, D, shape[3], shape[4]]
            corr1 = torch.zeros(pad_shape, device=corr1_1d.device, dtype=corr1_1d.dtype)
            corr2 = torch.zeros(pad_shape, device=corr2_1d.device, dtype=corr2_1d.dtype)
            corr1[:, :, :, R, :, :] = corr1_1d  # center y-row
            corr2[:, :, :, R, :, :] = corr2_1d

        elif ls_mode == 'mask':
            # Full 2D correlation then mask to horizontal center row
            corr1 = altcorr.corr(self.gmap, self.pyramid_s[0], coords / 1, ii1, jj1, 3)
            corr2 = altcorr.corr(self.gmap, self.pyramid_s[1], coords / 4, ii1, jj1, 3)
            # Shape: (B, edges, x_off, y_off, P_h, P_w) — zero all y except center
            center_y = corr1.shape[3] // 2
            mask = torch.zeros_like(corr1)
            mask[:, :, :, center_y, :, :] = 1.0
            corr1 = corr1 * mask
            corr2 = corr2 * mask

        else:  # "off" — standard full 2D correlation
            corr1 = altcorr.corr(self.gmap, self.pyramid_s[0], coords / 1, ii1, jj1, 3)
            corr2 = altcorr.corr(self.gmap, self.pyramid_s[1], coords / 4, ii1, jj1, 3)

        return torch.stack([corr1, corr2], -1).view(1, len(ii), -1)

    def reproject(self, indicies=None):
        """reproject patch k from i -> j"""
        (ii, jj, kk) = (
            indicies if indicies is not None else (self.pg.ii, self.pg.jj, self.pg.kk)
        )
        coords = fastba.reproject(
            self.poses,
            self.patches,
            self.intrinsics,
            ii,
            jj,
            kk,
        )
        return coords

    def reproject_s(self, indicies=None):
        """reproject patch k from i -> j"""
        (ii, jj, kk) = (
            indicies if indicies is not None else (self.pg.ii, self.pg.jj, self.pg.kk)
        )
        coords = fastba.reproject_s(
            self.poses,
            self.patches,
            self.intrinsics,
            self.intrinsics_s,
            ii,
            jj,
            kk,
            self.extrinsics,
        )
        return coords

    def append_factors(self, ii, jj):
        self.pg.jj = torch.cat([self.pg.jj, jj])
        self.pg.kk = torch.cat([self.pg.kk, ii])
        self.pg.ii = torch.cat([self.pg.ii, self.ix[ii]])

        net = torch.zeros(1, len(ii), self.dim_inet, **self.kwargs)
        self.pg.net = torch.cat([self.pg.net, net], dim=1)
        self.pg.net_s = torch.cat([self.pg.net_s, net], dim=1)

    def remove_factors(self, m, store: bool):
        assert self.pg.ii.numel() == self.pg.weight.shape[1]
        if store:
            self.pg.ii_inac = torch.cat((self.pg.ii_inac, self.pg.ii[m]))
            self.pg.jj_inac = torch.cat((self.pg.jj_inac, self.pg.jj[m]))
            self.pg.kk_inac = torch.cat((self.pg.kk_inac, self.pg.kk[m]))
            self.pg.weight_inac = torch.cat(
                (self.pg.weight_inac, self.pg.weight[:, m]), dim=1
            )
            self.pg.target_inac = torch.cat(
                (self.pg.target_inac, self.pg.target[:, m]), dim=1
            )
            self.pg.weight_s_inac = torch.cat(
                (self.pg.weight_s_inac, self.pg.weight_s[:, m]), dim=1
            )
            self.pg.target_s_inac = torch.cat(
                (self.pg.target_s_inac, self.pg.target_s[:, m]), dim=1
            )
        self.pg.weight = self.pg.weight[:, ~m]
        self.pg.target = self.pg.target[:, ~m]

        self.pg.weight_s = self.pg.weight_s[:, ~m]
        self.pg.target_s = self.pg.target_s[:, ~m]

        self.pg.ii = self.pg.ii[~m]
        self.pg.jj = self.pg.jj[~m]
        self.pg.kk = self.pg.kk[~m]
        self.pg.net = self.pg.net[:, ~m]
        self.pg.net_s = self.pg.net_s[:, ~m]
        assert self.pg.ii.numel() == self.pg.weight.shape[1]

    def motion_probe(self):
        """kinda hacky way to ensure enough motion for initialization"""
        kk = torch.arange(self.m - self.M, self.m, device="cuda")
        jj = self.n * torch.ones_like(kk)
        ii = self.ix[kk]

        net = torch.zeros(1, len(ii), self.dim_inet, **self.kwargs)
        coords = self.reproject(indicies=(ii, jj, kk))

        with autocast(device_type="cuda", enabled=self.cfg.MIXED_PRECISION):
            corr = self.corr(coords, indicies=(kk, jj))
            ctx = self.imap[:, kk % (self.M * self.pmem)]
            net, (delta, weight, _) = self.network.update(
                net, ctx, corr, None, ii, jj, kk
            )

        return torch.quantile(delta.norm(dim=-1).float(), 0.5)

    def motionmag(self, i, j):
        k = (self.pg.ii == i) & (self.pg.jj == j)
        ii = self.pg.ii[k]
        jj = self.pg.jj[k]
        kk = self.pg.kk[k]

        mag = fastba.motionmag(
            self.poses,
            self.patches,
            self.intrinsics,
            ii,
            jj,
            kk,
        ).item()

        return mag

    def keyframe(self):
        with Timer("keyframe", enabled=self.enable_timing, file=self.timing_file):
            i = self.n - self.cfg.KEYFRAME_INDEX - 1
            j = self.n - self.cfg.KEYFRAME_INDEX + 1
            m = self.motionmag(i, j) + self.motionmag(j, i)

            if m / 2 < self.cfg.KEYFRAME_THRESH:
                k = self.n - self.cfg.KEYFRAME_INDEX
                t0 = self.pg.tstamps_[k - 1].item()
                t1 = self.pg.tstamps_[k].item()

                dP = SE3(self.pg.poses_[k]) * SE3(self.pg.poses_[k - 1]).inv()
                self.pg.delta[t1] = (t0, dP)

                to_remove = (self.pg.ii == k) | (self.pg.jj == k)
                self.remove_factors(to_remove, store=False)

                self.pg.kk[self.pg.ii > k] -= self.M
                self.pg.ii[self.pg.ii > k] -= 1
                self.pg.jj[self.pg.jj > k] -= 1

                for i in range(k, self.n - 1):
                    self.pg.tstamps_[i] = self.pg.tstamps_[i + 1]
                    self.pg.colors_[i] = self.pg.colors_[i + 1]
                    self.pg.poses_[i] = self.pg.poses_[i + 1]
                    self.pg.patches_[i] = self.pg.patches_[i + 1]
                    self.pg.intrinsics_[i] = self.pg.intrinsics_[i + 1]

                    self.imap_[i % self.pmem] = self.imap_[(i + 1) % self.pmem]
                    self.gmap_[i % self.pmem] = self.gmap_[(i + 1) % self.pmem]
                    self.fmap1_[0, i % self.mem] = self.fmap1_[0, (i + 1) % self.mem]
                    self.fmap2_[0, i % self.mem] = self.fmap2_[0, (i + 1) % self.mem]

                    self.pg.intrinsics_s_[i] = self.pg.intrinsics_s_[i + 1]

                    self.fmap1_s_[0, i % self.mem] = self.fmap1_s_[
                        0, (i + 1) % self.mem
                    ]
                    self.fmap2_s_[0, i % self.mem] = self.fmap2_s_[
                        0, (i + 1) % self.mem
                    ]

                    # IMU data movement
                    if i == k:
                        for iii in range(len(self.state.preintegrations_meas[i])):
                            dd = self.state.preintegrations_meas[i][iii]
                            # Get the IMU information of the kth frame (Acc, Omega, Delta_t, t)
                            if dd[2] > 0:
                                self.state.preintegrations[i - 1].integrateMeasurement(
                                    dd[0], dd[1], dd[2]
                                )

                            self.state.preintegrations_meas[i - 1].append(dd)
                        self.state.preintegrations.pop(i)
                        self.state.preintegrations_meas.pop(i)

                        self.state.wTbs.pop(i)
                        self.state.bs.pop(i)
                        self.state.vs.pop(i)

                self.n -= 1
                self.m -= self.M

                if self.cfg.CLASSIC_LOOP_CLOSURE:
                    self.long_term_lc.keyframe(k)

            to_remove = self.ix[self.pg.kk] < self.n - self.cfg.REMOVAL_WINDOW
            if self.cfg.LOOP_CLOSURE:
                # ...unless they are being used for loop closure
                lc_edges = ((self.pg.jj - self.pg.ii) > 30) & (
                    self.pg.jj > (self.n - self.cfg.OPTIMIZATION_WINDOW)
                )
                to_remove = to_remove & ~lc_edges
            self.remove_factors(to_remove, store=True)

    def __run_global_BA(self):
        """Global bundle adjustment
        Includes both active and inactive edges"""
        full_target = torch.cat((self.pg.target_inac, self.pg.target), dim=1)
        full_weight = torch.cat((self.pg.weight_inac, self.pg.weight), dim=1)
        full_target_s = torch.cat((self.pg.target_s_inac, self.pg.target_s), dim=1)
        full_weight_s = torch.cat((self.pg.weight_s_inac, self.pg.weight_s), dim=1)
        full_ii = torch.cat((self.pg.ii_inac, self.pg.ii))
        full_jj = torch.cat((self.pg.jj_inac, self.pg.jj))
        full_kk = torch.cat((self.pg.kk_inac, self.pg.kk))

        lmbda = torch.as_tensor([1e-4], device="cuda")
        t0 = self.pg.ii.min().item()
        fastba.BA(
            self.poses,
            self.patches,
            self.intrinsics,
            self.intrinsics_s,
            self.extrinsics,
            full_target,
            full_weight,
            full_target_s,
            full_weight_s,
            lmbda,
            full_ii,
            full_jj,
            full_kk,
            t0,
            self.n,
            M=self.M,
            iterations=2,
            eff_impl=True,
            stereo=self.stereo,
        )
        self.ran_global_ba[self.n] = True

        # Mark that the current frame has run global BA optimization
        self.last_t0 = t0
        self.last_t1 = self.n

    def __run_DBA(self, target, weight,target_s,weight_s, lmbda, ii, jj, kk, t0, t1, eff_impl):
        """Perform marginalization"""
        if self.last_t1 != t1 or self.last_t0 != t0:
            if self.last_t0 >= t0:
                if not eff_impl:
                    # If not doing GBA
                    t0 = self.last_t0
            else:
                # self.last_t0 < t0, which means the previous t0 is smaller than the current t0
                # print(f"Marginalization!!!!!!!!!!!{self.tstamp[t1-1]}")
                marg_paras = []
                # Construct a temporary factor graph (related to the old states) to obtain the marginalization information
                graph = gtsam.NonlinearFactorGraph()
                # Build a new graph to store the marginalization factors

                # Get the indices to be marginalized
                marg_idx = torch.logical_and(
                    self.last_t0 <= self.cur_ii, self.cur_ii < t0
                )
                # last_t0 <= ii < t0
                marg_idx2 = torch.logical_and(
                    self.cur_ii < self.last_t1 - 2, self.cur_jj < self.last_t1 - 2
                )
                marg_idx = torch.logical_and(marg_idx, marg_idx2)
                # Get the indices to be marginalized
                # marg_idx = (self.cur_ii == self.last_t0)
                marg_ii = self.cur_ii[marg_idx]
                marg_jj = self.cur_jj[marg_idx]
                marg_kk = self.cur_kk[marg_idx]
                marg_t0 = self.last_t0  # Remove the previous t0
                marg_t1 = t0 + 1  # The current t0+1
                if len(marg_ii) > 0:
                    marg_t0 = self.last_t0
                    marg_t1 = torch.max(marg_jj).item() + 1
                    marg_result = gtsam.Values()
                    for i in range(self.last_t0, marg_t1):
                        if i < t0:
                            marg_paras.append(X(i))
                        marg_result.insert(X(i), self.cur_result.atPose3(X(i)))

                    # The visual factors to be marginalized
                    marg_target = self.cur_target[:, marg_idx]
                    marg_weight = self.cur_weight[:, marg_idx]
                    marg_target_s = self.cur_target_s[:, marg_idx]
                    marg_weight_s = self.cur_weight_s[:, marg_idx]

                    # Next, add the visual factors for marginalization
                    bafactor = fastba.BAFactor()
                    # Initialize the class, ready to build visual factors
                    # It needs to be confirmed that what is obtained are
                    # marg_target, marg_weight, marg_target_s, marg_weight_s, marg_ii, marg_jj, marg_t0, marg_t1
                    bafactor.init(
                        self.poses.data,
                        self.patches,
                        self.intrinsics,
                        self.intrinsics_s,
                        self.extrinsics,
                        marg_target,
                        marg_weight,
                        marg_target_s,
                        marg_weight_s,
                        lmbda,
                        marg_ii,
                        marg_jj,
                        marg_kk,
                        self.M,
                        marg_t0,
                        marg_t1,
                        2,
                        eff_impl,
                        self.stereo,
                    )
                    H = torch.zeros(
                        [(marg_t1 - marg_t0) * 6, (marg_t1 - marg_t0) * 6],
                        dtype=torch.float64,
                        device="cpu",
                    )
                    v = torch.zeros(
                        [(marg_t1 - marg_t0) * 6], dtype=torch.float64, device="cpu"
                    )
                    # Marginalization
                    bafactor.hessian(H, v)

                    for i in range(6):
                        H[i, i] += 0.00025  # for stability

                    # Hg,vg = BA2GTSAM(H,v,self.Tbc)
                    Hgg = gtsam.BA2GTSAM(H, v, self.Tbc)
                    # Convert BA's Hessian and v to gtsam's Hessian and v
                    Hg = Hgg[0 : (marg_t1 - marg_t0) * 6, 0 : (marg_t1 - marg_t0) * 6]
                    vg = Hgg[0 : (marg_t1 - marg_t0) * 6, (marg_t1 - marg_t0) * 6]
                    vis_factor = CustomHessianFactor(marg_result, Hg, vg)
                    # Build visual factors
                    # Add visual factors to the marginalization graph
                    # graph.push_back(vis_factor)

                # Add other factors to the marginalization graph
                for i in range(self.last_t0, marg_t1):
                    if i < t0:
                        if X(i) not in marg_paras:
                            marg_paras.append(X(i))
                        if not self.ignore_imu:
                            # If IMU is not ignored
                            marg_paras.append(V(i))
                            marg_paras.append(B(i))
                            graph.push_back(
                                gtsam.gtsam.CombinedImuFactor(
                                    X(i),
                                    V(i),
                                    X(i + 1),
                                    V(i + 1),
                                    B(i),
                                    B(i + 1),
                                    self.state.preintegrations[i],
                                )
                            )
                            # Add IMU factors

                # Get the prior map
                keys_to_delete = []
                for i in sorted(self.prior_factor_map.keys()):
                    if i < t0:
                        for iii in range(len(self.prior_factor_map[i])):
                            graph.push_back(self.prior_factor_map[i][iii])
                        keys_to_delete.append(i)
                for i in keys_to_delete:
                    del self.prior_factor_map[i]
                # If there is a marg_factor, add it to the graph
                if self.marg_factor is not None:
                    graph.push_back(self.marg_factor)

                # Optimize to get the marginalization factors
                self.marg_factor = gtsam.marginalizeOut(
                    graph, self.cur_result, marg_paras
                )

                # covariance inflation of IMU biases
                if self.reinit:
                    # If re-initializing
                    all_keys = self.marg_factor.keys()
                    for i in range(len(all_keys)):
                        if all_keys[i] == B(t0):
                            all_keys[i] = B(0)
                    graph = gtsam.NonlinearFactorGraph()
                    graph.push_back(self.marg_factor.rekey(all_keys))
                    b_l = gtsam.BetweenFactorConstantBias(
                        B(0),
                        B(t0),
                        gtsam.imuBias.ConstantBias(
                            np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0])
                        ),
                        gtsam.noiseModel.Diagonal.Sigmas(self.init_bias_sigma),
                    )
                    graph.push_back(b_l)
                    result_tmp = self.marg_factor.linearizationPoint()
                    result_tmp.insert(B(0), result_tmp.atConstantBias(B(t0)))
                    self.marg_factor = gtsam.marginalizeOut(graph, result_tmp, [B(0)])
                    self.reinit = False

            # print(f'last_t0 :{self.last_t0},last_t1: {self.last_t1}; t0: {t0}, t1: {t1}; t0_temp: {t0_temp}, t1_temp: {t1_temp}')
            if not eff_impl:
                # If there is GBA, do not update
                self.last_t0 = t0
            self.last_t1 = t1

        """ optimization multi-sensor joint backend optimization """
        self.cur_graph = gtsam.NonlinearFactorGraph()
        # The current graph maintained during gtsam optimization (the naming is the same as for marginalization, but the meaning is different~)
        params = gtsam.LevenbergMarquardtParams()
        # ;params.setMaxIterations(1)

        # Now, start adding various factors to the gtsam graph
        # imu factor
        if not self.ignore_imu:
            for i in range(t0, t1):
                if i > t0:
                    imu_factor = gtsam.gtsam.CombinedImuFactor(
                        X(i - 1),
                        V(i - 1),
                        X(i),
                        V(i),
                        B(i - 1),
                        B(i),
                        self.state.preintegrations[i - 1],
                    )
                    self.cur_graph.add(imu_factor)
                    # Add IMU pre-integration

        # prior factor (this prior factor graph feels like it's from the IMU)
        keys = self.prior_factor_map.keys()
        for i in sorted(keys):
            if i >= t0 and i < t1:
                for iii in range(len(self.prior_factor_map[i])):
                    # Add prior factors
                    self.cur_graph.push_back(self.prior_factor_map[i][iii])

        # marginalization factor
        # if self.marg_factor is not None:
        if not eff_impl and self.marg_factor is not None:
            # No GBA and there is a marginalization factor
            self.cur_graph.push_back(self.marg_factor)
            # Add the factor calculated from the previous marginalization

        # Initialize a series of parameters in gtsam (some of which are used in marginalization~)
        # active_index = torch.logical_and(ii>=t0,jj>=t0)# The maximum value of ii and jj is t0+10. So here, those greater than or equal to t0 should be active_index
        self.cur_ii = ii  # [active_index]
        self.cur_jj = jj  # [active_index]
        self.cur_kk = kk  # [active_index]
        self.cur_target = target  # [:,active_index]
        self.cur_weight = weight  # [:,active_index]
        self.cur_target_s = target_s  # [:,active_index]
        self.cur_weight_s = weight_s  # [:,active_index]

        # Next, start building visual constraint factors and put them into the gtsam graph
        H = torch.zeros(
            [(t1 - t0) * 6, (t1 - t0) * 6], dtype=torch.float64, device="cpu"
        )
        v = torch.zeros([(t1 - t0) * 6], dtype=torch.float64, device="cpu")
        dx = torch.zeros([(t1 - t0) * 6], dtype=torch.float64, device="cpu")
        # Used to get the gtsam result and update dba

        bafactor = fastba.BAFactor()
        # Initialize the class, ready to build visual factors
        # Perform initialization
        bafactor.init(
            self.poses.data,
            self.patches,
            self.intrinsics,
            self.intrinsics_s,
            self.extrinsics,
            self.cur_target,
            self.cur_weight,
            self.cur_target_s,
            self.cur_weight_s,
            lmbda,
            self.cur_ii,
            self.cur_jj,
            self.cur_kk,
            self.M,
            t0,
            t1,
            2,
            eff_impl,
            self.stereo,
        )

        """ multi-sensor DBA iterations """
        h_symmetry = float("nan")
        hg_symmetry = float("nan")
        for iter_idx in range(5):
            if iter_idx > 0:
                self.cur_graph.resize(self.cur_graph.size() - 1)
                # The size of the graph was originally 16, resized to 15
            bafactor.hessian(H, v)
            try:
                h_symmetry = float(torch.linalg.norm(H - H.T, ord="fro").item())
            except Exception:
                h_symmetry = float("nan")
            # camera frame
            Hgg = gtsam.BA2GTSAM(H, v, self.Tbc)
            Hg = Hgg[0 : (t1 - t0) * 6, 0 : (t1 - t0) * 6]
            Hg = 0.5 * (Hg + Hg.T)
            vg = Hgg[0 : (t1 - t0) * 6, (t1 - t0) * 6]
            try:
                hg_symmetry = float(np.linalg.norm(Hg - Hg.T, ord="fro"))
            except Exception:
                hg_symmetry = float("nan")


            initial = gtsam.Values()
            for i in range(t0, t1):
                # Give initial values for the states
                initial.insert(X(i), self.state.wTbs[i])
                # the indice need to be handled
            initial_vis = copy.deepcopy(initial)
            vis_factor = CustomHessianFactor(initial_vis, Hg, vg)
            self.cur_graph.push_back(vis_factor)
            # Build visual factors based on the droid result

            if not self.ignore_imu:
                # If IMU is not ignored, add the bias
                for i in range(t0, t1):
                    initial.insert(B(i), self.state.bs[i])
                    initial.insert(V(i), self.state.vs[i])

            optimizer = gtsam.LevenbergMarquardtOptimizer(
                self.cur_graph, initial, params
            )
            self.cur_result = optimizer.optimize()

            # retraction and depth update
            for i in range(t0, t1):
                p0 = initial.atPose3(X(i))
                p1 = self.cur_result.atPose3(X(i))
                xi = gtsam.Pose3.Logmap(p0.inverse() * p1)
                dx[(i - t0) * 6 : (i - t0) * 6 + 6] = torch.tensor(xi)
                if not self.ignore_imu:
                    self.state.bs[i] = self.cur_result.atConstantBias(B(i))
                    self.state.vs[i] = self.cur_result.atVector(V(i))
                self.state.wTbs[i] = self.cur_result.atPose3(X(i))
            dx = torch.tensor(gtsam.GTSAM2BA(dx, self.Tbc))
            # Pose change
            _ = bafactor.retract(dx)
            # ! (needs double check) Update pose and patch for the next iteration
            # Detailed per-factor logging (before/after) for debugging/visualization
            self._log_factor_errors_detailed(
                initial,
                self.cur_result,
                t0,
                t1,
                h_symmetry_norm=h_symmetry,
                hg_symmetry_norm=hg_symmetry,
                iter_idx=iter_idx,
            )
        del bafactor  # Release memory

    def update(self):
        with Timer("reproject", enabled=self.enable_timing, file=self.timing_file):
            coords = self.reproject()
            coords_s = self.reproject_s()

        with autocast(device_type="cuda", enabled=self.cfg.MIXED_PRECISION):
            with Timer("corr", enabled=self.enable_timing, file=self.timing_file):
                corr = self.corr(coords)
                corr_s = self.corr_s(coords_s)

            with Timer("gru", enabled=self.enable_timing, file=self.timing_file):
                ctx = self.imap[:, self.pg.kk % (self.M * self.pmem)]

                self.pg.net, (delta, weight, _) = self.network.update(
                    self.pg.net, ctx, corr, None, self.pg.ii, self.pg.jj, self.pg.kk
                )
                self.pg.net_s, (delta_s, weight_s, _) = self.network.update(
                    self.pg.net_s, ctx, corr_s, None, self.pg.ii, self.pg.jj, self.pg.kk
                )

                lmbda = torch.as_tensor([1e-4], device="cuda")
                weight = weight.float()
                target = coords[..., self.P // 2, self.P // 2] + delta.float()

                weight_s = weight_s.float()
                target_s = coords_s[..., self.P // 2, self.P // 2] + delta_s.float()

        ls_mode = self._get_line_search_mode()
        if ls_mode in ('mask', '1d'):
            # For rectified stereo: suppress y-component
            # Keep reprojected y-coord (no delta correction in y)
            target_s[..., 1] = coords_s[..., self.P // 2, self.P // 2, 1]
            # Zero y-weight so BA ignores y-residual entirely
            weight_s[..., 1] = 0.0

        self.pg.target = target
        self.pg.weight = weight
        self.pg.target_s = target_s
        self.pg.weight_s = weight_s

        # Diagnostic: Compare mono vs stereo weights (print occasionally)
        if self.n % 10 == 0 and self.n > 0:
            mono_w = weight.mean().item()
            mono_max = weight.max().item()
            if ls_mode in ('mask', '1d'):
                stereo_w = weight_s[..., 0].mean().item()
                stereo_max = weight_s[..., 0].max().item()
            else:
                stereo_w = weight_s.mean().item()
                stereo_max = weight_s.max().item()
            # Check self-edges (ii == jj) which are critical for stereo scale
            self_edges = (self.pg.ii == self.pg.jj)
            n_self_edges = self_edges.sum().item()
            ls_tag = f" [LINE_SEARCH={ls_mode}]" if ls_mode != 'off' else ""
            print(f"\033[36m[Weights n={self.n}] Mono: mean={mono_w:.3f}, max={mono_max:.3f} | Stereo: mean={stereo_w:.3f}, max={stereo_max:.3f} | Self-edges: {n_self_edges}{ls_tag}\033[0m")

        with Timer("ba", enabled=self.enable_timing, file=self.timing_file):
            try:
                if self.imu_enabled:
                    t1 = self.n
                    eff_impl_flag = False

                    if (
                        self.pg.ii < self.n - self.cfg.REMOVAL_WINDOW - 1
                    ).any() and not self.ran_global_ba[self.n]:
                        eff_impl_flag = True
                        full_target = torch.cat(
                            (self.pg.target_inac, self.pg.target), dim=1
                        )
                        full_weight = torch.cat(
                            (self.pg.weight_inac, self.pg.weight), dim=1
                        )
                        full_target_s = torch.cat(
                            (self.pg.target_s_inac, self.pg.target_s), dim=1
                        )
                        full_weight_s = torch.cat(
                            (self.pg.weight_s_inac, self.pg.weight_s), dim=1
                        )
                        full_ii = torch.cat((self.pg.ii_inac, self.pg.ii))
                        full_jj = torch.cat((self.pg.jj_inac, self.pg.jj))
                        full_kk = torch.cat((self.pg.kk_inac, self.pg.kk))

                        t0 = self.pg.ii.min().item()
                        self.ran_global_ba[self.n] = True
                    else:
                        # Run local BA optimization
                        t0 = (
                            self.n - self.cfg.OPTIMIZATION_WINDOW
                            if self.is_initialized
                            else 1
                        )
                        t0 = max(t0, 1)
                        full_target = self.pg.target
                        full_weight = self.pg.weight
                        full_target_s = self.pg.target_s
                        full_weight_s = self.pg.weight_s
                        full_ii = self.pg.ii
                        full_jj = self.pg.jj
                        full_kk = self.pg.kk
                        eff_impl_flag = False
                    self.__run_DBA(
                        target=full_target,
                        weight=full_weight,
                        target_s=full_target_s,
                        weight_s=full_weight_s,
                        lmbda=lmbda,
                        ii=full_ii,
                        jj=full_jj,
                        kk=full_kk,
                        t0=t0,
                        t1=t1,
                        eff_impl=eff_impl_flag,
                    )
                else:
                    if (
                        self.pg.ii < self.n - self.cfg.REMOVAL_WINDOW - 1
                    ).any() and not self.ran_global_ba[self.n]:
                        self.__run_global_BA()
                    else:
                        t0 = (
                            self.n - self.cfg.OPTIMIZATION_WINDOW
                            if self.is_initialized
                            else 1
                        )
                        t0 = max(t0, 1)
                        fastba.BA(
                            self.poses,
                            self.patches,
                            self.intrinsics,
                            self.intrinsics_s,
                            self.extrinsics,
                            target,
                            weight,
                            target_s,
                            weight_s,
                            lmbda,
                            self.pg.ii,
                            self.pg.jj,
                            self.pg.kk,
                            t0,
                            self.n,
                            M=self.M,
                            iterations=2,
                            eff_impl=False,
                            stereo=self.stereo,
                        )
                        self.last_t0 = t0
                        self.last_t1 = self.n
            except Exception as e:
                print("Warning BA failed...", e)

            # Update point cloud
            points = pops.point_cloud(
                SE3(self.poses),
                self.patches[:, : self.m],
                self.intrinsics,
                self.ix[: self.m],
            )
            points = (points[..., 1, 1, :3] / points[..., 1, 1, 3:]).reshape(-1, 3)
            self.pg.points_[: len(points)] = points[:]

    def flow_viz_step(self):
        # [DEBUG]
        # dij = (self.ii - self.jj).abs()
        # assert (dij==0).sum().item() == len(torch.unique(self.kk))
        # [DEBUG]

        coords_est = pops.transform(
            SE3(self.poses), self.patches, self.intrinsics, self.ii, self.jj, self.kk
        )
        # p_ij (B,close_edges,P,P,2)
        self.flow_data[self.counter - 1] = {
            "ii": self.ii,
            "jj": self.jj,
            "kk": self.kk,
            "coords_est": coords_est,
            "img": self.image_,
            "n": self.n,
        }

    def __edges_all(self):
        return flatmeshgrid(
            torch.arange(0, self.m, device="cuda"),
            torch.arange(0, self.n, device="cuda"),
            indexing="ij",
        )

    def __edges_forw(self):
        r = self.cfg.PATCH_LIFETIME
        t0 = self.M * max((self.n - r), 0)
        t1 = self.M * max((self.n - 1), 0)
        return flatmeshgrid(
            torch.arange(t0, t1, device="cuda"),
            torch.arange(self.n - 1, self.n, device="cuda"),
            indexing="ij",
        )

    def __edges_back(self):
        r = self.cfg.PATCH_LIFETIME
        t0 = self.M * max((self.n - 1), 0)
        t1 = self.M * max((self.n - 0), 0)
        return flatmeshgrid(
            torch.arange(t0, t1, device="cuda"),
            torch.arange(max(self.n - r, 0), self.n, device="cuda"),
            indexing="ij",
        )

    def init_IMU(self):
        """initialize IMU states"""

        cur_t = float(self.tlist[self.pg.tstamps_[self.t0]])
        # Get the current timestamp, self.t0 is just the counter for keyframes as 0, corresponding to getting the global time index

        # find the first IMU data (the first IMU data after the time of the first frame)
        for i in range(len(self.all_imu)):
            # if self.all_imu[i][0] < cur_t - 1e-6: continue
            if self.all_imu[i][0] < cur_t:
                continue
            else:
                self.cur_imu_ii = i  # Record the index of the current IMU data
                break

        # For the range from t0 to t1
        for i in range(self.t0, self.t1):
            self.tlist[self.pg.tstamps_[i]]
            # Get the timestamp of the current frame
            if i == self.t0:
                # If it's the first frame
                self.state.init_first_state(cur_t, np.zeros(3), np.eye(3), np.zeros(3))
                # Initialize the state to 0 (except for time)
                # Then insert IMU data
                self.state.append_imu(
                    self.all_imu[self.cur_imu_ii][0],
                    self.all_imu[self.cur_imu_ii][4:7],
                    self.all_imu[self.cur_imu_ii][1:4] / 180 * math.pi,
                )
                self.cur_imu_ii += 1
                self.is_init = True
            else:
                cur_t = float(self.tlist[self.pg.tstamps_[i]])
                while self.all_imu[self.cur_imu_ii][0] < cur_t:
                    # Add all IMU data before the current time
                    self.state.append_imu(
                        self.all_imu[self.cur_imu_ii][0],
                        self.all_imu[self.cur_imu_ii][4:7],
                        self.all_imu[self.cur_imu_ii][1:4] / 180 * math.pi,
                    )
                    self.cur_imu_ii += 1
                self.state.append_imu(
                    cur_t,
                    self.all_imu[self.cur_imu_ii][4:7],
                    self.all_imu[self.cur_imu_ii][1:4] / 180 * math.pi,
                )
                # Here, insert the current time and IMU measurements greater than or equal to the current time, probably to ensure continuity
                self.state.append_img(cur_t)
                # Perform state insertion and update (this is unrelated to img)

                # The following is probably to insert another IMU data for continuity
                self.state.append_imu(
                    self.all_imu[self.cur_imu_ii][0],
                    self.all_imu[self.cur_imu_ii][4:7],
                    self.all_imu[self.cur_imu_ii][1:4] / 180 * math.pi,
                )

                self.cur_imu_ii += 1

            # # Initialize as the transformation matrix from camera to IMU
            # Twc = np.matmul(
            #     np.array(
            #         [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.02 * i], [0, 0, 0, 1]]
            #     ),
            #     self.Ti1c,
            # )
            # #  perturb the camera poses, which benefits the robustness of initial BA
            # TTT = torch.tensor(np.linalg.inv(Twc))
            # # Convert the inverse of the homogeneous transformation matrix Twc to a PyTorch tensor. i.e. Tcw
            # q = torch.tensor(Rotation.from_matrix(TTT[:3, :3]).as_quat())
            # # Convert the rotation matrix to a quaternion
            # t = TTT[:3, 3]
            # if not self.imu_enabled:
            #     # If IMU is not used (if it is false, it is initialized to false, so it will be executed)
            #     self.pg.poses_[i] = torch.cat([t, q])
            #     # Assign values

    def __initialize(self):
        """initialize the DEIO system"""
        self.t0 = 0  # Starting frame index
        self.t1 = self.n
        # Ending frame index (should also be the index of the current input data)

        # Initialize imu
        self.init_IMU()

        # The following is to update the graph
        self.imu_enabled = False  # The imu is not used for graph updates here
        for _ in range(12):
            self.update()

        # initialization complete Mark initialization as successful
        # Flag for completion of initialization
        self.is_initialized = True

    def VisualIMUAlignment(self, t0, t1, ignore_lever, disable_scale=False):
        
        if not self.stereo:
            poses = SE3(self.pg.poses_)
            wTcs = poses.inv().matrix().cpu().numpy()

            if not ignore_lever:
                wTbs = np.matmul(wTcs, self.Tbc.inverse().matrix())
            else:
                T_tmp = self.Tbc.inverse().matrix()
                T_tmp[0:3, 3] = 0.0
                wTbs = np.matmul(wTcs, T_tmp)
            cost = 0.0

            # solveGyroscopeBias
            A = np.zeros([3, 3])
            b = np.zeros(3)
            H1 = np.zeros([15, 6], order="F", dtype=np.float64)
            H2 = np.zeros([15, 3], order="F", dtype=np.float64)
            H3 = np.zeros([15, 6], order="F", dtype=np.float64)
            H4 = np.zeros([15, 3], order="F", dtype=np.float64)
            H5 = np.zeros([15, 6], order="F", dtype=np.float64)
            # navstate wrt. bias
            H6 = np.zeros([15, 6], order="F", dtype=np.float64)
            for i in range(t0, t1 - 1):
                pose_i = gtsam.Pose3(wTbs[i])
                pose_j = gtsam.Pose3(wTbs[i + 1])
                # Rij = np.matmul(pose_i.rotation().matrix().T, pose_j.rotation().matrix())
                imu_factor = gtsam.gtsam.CombinedImuFactor(
                    0, 1, 2, 3, 4, 5, self.state.preintegrations[i]
                )
                err = imu_factor.evaluateErrorCustom(
                    pose_i,
                    self.state.vs[i],
                    pose_j,
                    self.state.vs[i + 1],
                    self.state.bs[i],
                    self.state.bs[i + 1],
                    H1,
                    H2,
                    H3,
                    H4,
                    H5,
                    H6,
                )
                tmp_A = H5[0:3, 3:6]
                tmp_b = err[0:3]
                cost += np.dot(tmp_b, tmp_b)
                A += np.matmul(tmp_A.T, tmp_A)
                b += np.matmul(tmp_A.T, tmp_b)
            bg = -np.matmul(np.linalg.inv(A), b)

            for i in range(0, t1 - 1):
                pim = gtsam.PreintegratedCombinedMeasurements(
                    self.state.params,
                    gtsam.imuBias.ConstantBias(np.array([0.0, 0.0, 0.0]), bg),
                )
                for iii in range(len(self.state.preintegrations_meas[i])):
                    dd = self.state.preintegrations_meas[i][iii]
                    if dd[2] > 0:
                        pim.integrateMeasurement(dd[0], dd[1], dd[2])
                self.state.preintegrations[i] = pim
                self.state.bs[i] = gtsam.imuBias.ConstantBias(np.array([0.0, 0.0, 0.0]), bg)

            # linearAlignment
            all_frame_count = t1 - t0
            n_state = all_frame_count * 3 + 3 + 1
            A = np.zeros([n_state, n_state])
            b = np.zeros(n_state)
            i_count = 0
            for i in range(t0, t1 - 1):
                pose_i = gtsam.Pose3(wTbs[i])
                pose_j = gtsam.Pose3(wTbs[i + 1])
                R_i = pose_i.rotation().matrix()
                t_i = pose_i.translation()
                R_j = pose_j.rotation().matrix()
                t_j = pose_j.translation()
                pim = self.state.preintegrations[i]
                # tic = self.Tbc.translation()

                tmp_A = np.zeros([6, 10])
                tmp_b = np.zeros(6)
                dt = pim.deltaTij()
                tmp_A[0:3, 0:3] = -dt * np.eye(3, 3)
                tmp_A[0:3, 6:9] = R_i.T * dt * dt / 2
                tmp_A[0:3, 9] = np.matmul(R_i.T, t_j - t_i) / 100.0
                tmp_b[0:3] = pim.deltaPij()
                tmp_A[3:6, 0:3] = -np.eye(3, 3)
                tmp_A[3:6, 3:6] = np.matmul(R_i.T, R_j)
                tmp_A[3:6, 6:9] = R_i.T * dt
                tmp_b[3:6] = pim.deltaVij()

                r_A = np.matmul(tmp_A.T, tmp_A)
                r_b = np.matmul(tmp_A.T, tmp_b)

                A[i_count * 3 : i_count * 3 + 6, i_count * 3 : i_count * 3 + 6] += r_A[
                    0:6, 0:6
                ]
                b[i_count * 3 : i_count * 3 + 6] += r_b[0:6]
                A[-4:, -4:] += r_A[-4:, -4:]
                b[-4:] += r_b[-4:]

                A[i_count * 3 : i_count * 3 + 6, n_state - 4 :] += r_A[0:6, -4:]
                A[n_state - 4 :, i_count * 3 : i_count * 3 + 6] += r_A[-4:, 0:6]
                i_count += 1

            A = A * 1000.0
            b = b * 1000.0
            x = np.matmul(np.linalg.inv(A), b)
            s = x[n_state - 1] / 100.0

            g = x[-4:-1]

            # RefineGravity
            g0 = g / np.linalg.norm(g) * 9.81
            # lx = np.zeros(3)
            # ly = np.zeros(3)
            n_state = all_frame_count * 3 + 2 + 1
            A = np.zeros([n_state, n_state])
            b = np.zeros(n_state)

            for k in range(4):
                aa = g / np.linalg.norm(g)
                tmp = np.array([0.0, 0.0, 1.0])

                bb = tmp - np.dot(aa, tmp) * aa
                bb /= np.linalg.norm(bb)
                cc = np.cross(aa, bb)
                bc = np.zeros([3, 2])
                bc[0:3, 0] = bb
                bc[0:3, 1] = cc
                lxly = bc

                i_count = 0
                for i in range(t0, t1 - 1):
                    pose_i = gtsam.Pose3(wTbs[i])
                    pose_j = gtsam.Pose3(wTbs[i + 1])
                    R_i = pose_i.rotation().matrix()
                    t_i = pose_i.translation()
                    R_j = pose_j.rotation().matrix()
                    t_j = pose_j.translation()
                    tmp_A = np.zeros([6, 9])
                    tmp_b = np.zeros(6)
                    pim = self.state.preintegrations[i]
                    dt = pim.deltaTij()

                    tmp_A[0:3, 0:3] = -dt * np.eye(3, 3)
                    tmp_A[0:3, 6:8] = np.matmul(R_i.T, lxly) * dt * dt / 2
                    tmp_A[0:3, 8] = np.matmul(R_i.T, t_j - t_i) / 100.0
                    tmp_b[0:3] = pim.deltaPij() - np.matmul(R_i.T, g0) * dt * dt / 2

                    tmp_A[3:6, 0:3] = -np.eye(3)
                    tmp_A[3:6, 3:6] = np.matmul(R_i.T, R_j)
                    tmp_A[3:6, 6:8] = np.matmul(R_i.T, lxly) * dt
                    tmp_b[3:6] = pim.deltaVij() - np.matmul(R_i.T, g0) * dt

                    r_A = np.matmul(tmp_A.T, tmp_A)
                    r_b = np.matmul(tmp_A.T, tmp_b)

                    A[i_count * 3 : i_count * 3 + 6, i_count * 3 : i_count * 3 + 6] += r_A[
                        0:6, 0:6
                    ]
                    b[i_count * 3 : i_count * 3 + 6] += r_b[0:6]
                    A[-3:, -3:] += r_A[-3:, -3:]
                    b[-3:] += r_b[-3:]

                    A[i_count * 3 : i_count * 3 + 6, n_state - 3 :] += r_A[0:6, -3:]
                    A[n_state - 3 :, i_count * 3 : i_count * 3 + 6] += r_A[-3:, 0:6]
                    i_count += 1

                A = A * 1000.0
                b = b * 1000.0
                x = np.matmul(np.linalg.inv(A), b)
                dg = x[-3:-1]
                g0 = g0 + np.matmul(lxly, dg)
                g0 = g0 / np.linalg.norm(g0) * 9.81
                s = x[-1] / 100.0

            if disable_scale:
                s = 1.0

            # print('g,s:',g,s)
            print(f"\033[31m the calculate g {g} and scaler {s} \033[0m ")
            if math.fabs(np.linalg.norm(g) - 9.81) < 0.5 and s > 0:
                print("V-I successfully initialized!")
            else:
                # STEREO FIX: Abort initialization if gravity or scale estimate is bad
                print(f"\033[31m WARNING: VI init failed! g_norm={np.linalg.norm(g):.3f}, s={s:.3f}. Skipping this init attempt. \033[0m")
                return  # Don't proceed with bad initialization

            # visualInitialAlign
            wTbs[:, 0:3, 3] *= s  # !!!!!!!!!!!!!!!!!!!!!!!!
            for i in range(0, t1 - t0):
                self.state.vs[i + t0] = np.matmul(
                    wTbs[i + t0, 0:3, 0:3], x[i * 3 : i * 3 + 3]
                )

            # g2R
            ng1 = g0 / np.linalg.norm(g0)
            ng2 = np.array([0, 0, 1.0])
            R0 = trans.FromTwoVectors(ng1, ng2)
            yaw = trans.R2ypr(R0)[0]
            R0 = np.matmul(trans.ypr2R(np.array([-yaw, 0, 0])), R0)

            # align for visualization
            # ppp = np.matmul(R0, wTbs[t1 - 1, 0:3, 3])
            # RRR = np.matmul(R0, wTbs[t1 - 1, 0:3, 0:3])

            g = np.matmul(R0, g0)
            for i in range(0, t1):
                wTbs[i, 0:3, 3] = np.matmul(R0, wTbs[i, 0:3, 3])
                wTbs[i, 0:3, 0:3] = np.matmul(R0, wTbs[i, 0:3, 0:3])
                self.state.vs[i] = np.matmul(R0, self.state.vs[i])
                self.state.wTbs[i] = gtsam.Pose3(wTbs[i])

            self.vi_init_t1 = t1
            self.vi_init_time = self.tlist[self.pg.tstamps_[t1 - 1]]

            if not ignore_lever:
                wTcs = np.matmul(wTbs, self.Tbc.matrix())
            else:
                T_tmp = self.Tbc.matrix()
                T_tmp[0:3, 3] = 0.0
                wTcs = np.matmul(wTbs, T_tmp)

            for i in range(0, t1):
                TTT = np.linalg.inv(wTcs[i])
                q = torch.tensor(Rotation.from_matrix(TTT[:3, :3]).as_quat())
                t = torch.tensor(TTT[:3, 3])
                self.pg.poses_[i] = torch.cat([t, q])
                # self.disps[i] /= s
                # Rewrite the depth of all patches
                self.pg.patches_[i, :, 2] /= s

            # For all non-keyframe poses
            # s = torch.tensor(s).to(dtype=self.pg.poses_.dtype, device=self.pg.poses_.device)
            # for t, (t0, dP) in self.pg.delta.items():
            #     self.pg.delta[t] = (t0, dP.scale(s))
        elif self.stereo:
            disable_scale = True
            poses = SE3(self.pg.poses_)
            wTcs = poses.inv().matrix().cpu().numpy()

            if not ignore_lever:
                wTbs = np.matmul(wTcs, self.Tbc.inverse().matrix())
            else:
                T_tmp = self.Tbc.inverse().matrix()
                T_tmp[0:3, 3] = 0.0
                wTbs = np.matmul(wTcs, T_tmp)
            cost = 0.0
            #self.debug_rotation_imu_vs_visual(t0, t1, wTbs)


            # solveGyroscopeBias
            A = np.zeros([3, 3])
            b = np.zeros(3)
            H1 = np.zeros([15, 6], order="F", dtype=np.float64)
            H2 = np.zeros([15, 3], order="F", dtype=np.float64)
            H3 = np.zeros([15, 6], order="F", dtype=np.float64)
            H4 = np.zeros([15, 3], order="F", dtype=np.float64)
            H5 = np.zeros([15, 6], order="F", dtype=np.float64)
            # navstate wrt. bias
            H6 = np.zeros([15, 6], order="F", dtype=np.float64)
            for i in range(t0, t1 - 1):
                pose_i = gtsam.Pose3(wTbs[i])
                pose_j = gtsam.Pose3(wTbs[i + 1])
                # Rij = np.matmul(pose_i.rotation().matrix().T, pose_j.rotation().matrix())
                imu_factor = gtsam.gtsam.CombinedImuFactor(
                    0, 1, 2, 3, 4, 5, self.state.preintegrations[i]
                )
                err = imu_factor.evaluateErrorCustom(
                    pose_i,
                    self.state.vs[i],
                    pose_j,
                    self.state.vs[i + 1],
                    self.state.bs[i],
                    self.state.bs[i + 1],
                    H1,
                    H2,
                    H3,
                    H4,
                    H5,
                    H6,
                )
                tmp_A = H5[0:3, 3:6]
                tmp_b = err[0:3]
                cost += np.dot(tmp_b, tmp_b)
                A += np.matmul(tmp_A.T, tmp_A)
                b += np.matmul(tmp_A.T, tmp_b)
            bg = -np.matmul(np.linalg.inv(A), b)
            print(bg)

            for i in range(0, t1 - 1):
                pim = gtsam.PreintegratedCombinedMeasurements(
                    self.state.params,
                    gtsam.imuBias.ConstantBias(np.array([0.0, 0.0, 0.0]), bg),
                )
                for iii in range(len(self.state.preintegrations_meas[i])):
                    dd = self.state.preintegrations_meas[i][iii]
                    if dd[2] > 0:
                        pim.integrateMeasurement(dd[0], dd[1], dd[2])
                self.state.preintegrations[i] = pim
                self.state.bs[i] = gtsam.imuBias.ConstantBias(np.array([0.0, 0.0, 0.0]), bg)

            # linearAlignment
            all_frame_count = t1 - t0
            n_state = all_frame_count * 3 + 3 # + 1
            A = np.zeros([n_state, n_state])
            b = np.zeros(n_state)
            i_count = 0
            for i in range(t0, t1 - 1):
                pose_i = gtsam.Pose3(wTbs[i])
                pose_j = gtsam.Pose3(wTbs[i + 1])
                R_i = pose_i.rotation().matrix()
                t_i = pose_i.translation()
                R_j = pose_j.rotation().matrix()
                t_j = pose_j.translation()
                pim = self.state.preintegrations[i]
                # tic = self.Tbc.translation()

                tmp_A = np.zeros([6, 9])
                tmp_b = np.zeros(6)
                dt = pim.deltaTij()
                tmp_A[0:3, 0:3] = -dt * np.eye(3, 3)
                tmp_A[0:3, 6:9] = R_i.T * dt * dt / 2
                # For stereo: scale s=1 is known, so move translation term to RHS
                # Original mono: tmp_A[0:3, 9] = np.matmul(R_i.T, t_j - t_i) / 100.0
                tmp_b[0:3] = pim.deltaPij() - np.matmul(R_i.T, t_j - t_i)
                tmp_A[3:6, 0:3] = -np.eye(3, 3)
                tmp_A[3:6, 3:6] = np.matmul(R_i.T, R_j)
                tmp_A[3:6, 6:9] = R_i.T * dt
                tmp_b[3:6] = pim.deltaVij()

                r_A = np.matmul(tmp_A.T, tmp_A)
                r_b = np.matmul(tmp_A.T, tmp_b)

                A[i_count * 3 : i_count * 3 + 6, i_count * 3 : i_count * 3 + 6] += r_A[
                    0:6, 0:6
                ]
                b[i_count * 3 : i_count * 3 + 6] += r_b[0:6]
                A[-3:, -3:] += r_A[-3:, -3:]
                b[-3:] += r_b[-3:]

                A[i_count * 3 : i_count * 3 + 6, n_state - 3 :] += r_A[0:6, -3:]
                A[n_state - 3 :, i_count * 3 : i_count * 3 + 6] += r_A[-3:, 0:6]
                i_count += 1

            A = A * 1000.0
            b = b * 1000.0
            x = np.matmul(np.linalg.inv(A), b)

            # STEREO FIX: Scale is already known from stereo baseline, always 1.0
            s = 1.0

            g = x[-3:]

            # RefineGravity
            g0 = g / np.linalg.norm(g) * 9.81
            # lx = np.zeros(3)
            # ly = np.zeros(3)
            n_state = all_frame_count * 3 + 2 # + 1
            A = np.zeros([n_state, n_state])
            b = np.zeros(n_state)

            for k in range(4):
                aa = g / np.linalg.norm(g)
                tmp = np.array([0.0, 0.0, 1.0])

                bb = tmp - np.dot(aa, tmp) * aa
                bb /= np.linalg.norm(bb)
                cc = np.cross(aa, bb)
                bc = np.zeros([3, 2])
                bc[0:3, 0] = bb
                bc[0:3, 1] = cc
                lxly = bc

                i_count = 0
                for i in range(t0, t1 - 1):
                    pose_i = gtsam.Pose3(wTbs[i])
                    pose_j = gtsam.Pose3(wTbs[i + 1])
                    R_i = pose_i.rotation().matrix()
                    t_i = pose_i.translation()
                    R_j = pose_j.rotation().matrix()
                    t_j = pose_j.translation()
                    tmp_A = np.zeros([6, 8])
                    tmp_b = np.zeros(6)
                    pim = self.state.preintegrations[i]
                    dt = pim.deltaTij()

                    tmp_A[0:3, 0:3] = -dt * np.eye(3, 3)
                    tmp_A[0:3, 6:8] = np.matmul(R_i.T, lxly) * dt * dt / 2
                    # For stereo: scale s=1 is known, so move translation term to RHS
                    # Original mono: tmp_A[0:3, 8] = np.matmul(R_i.T, t_j - t_i) / 100.0
                    tmp_b[0:3] = pim.deltaPij() - np.matmul(R_i.T, g0) * dt * dt / 2 - np.matmul(R_i.T, t_j - t_i)

                    tmp_A[3:6, 0:3] = -np.eye(3)
                    tmp_A[3:6, 3:6] = np.matmul(R_i.T, R_j)
                    tmp_A[3:6, 6:8] = np.matmul(R_i.T, lxly) * dt
                    tmp_b[3:6] = pim.deltaVij() - np.matmul(R_i.T, g0) * dt

                    r_A = np.matmul(tmp_A.T, tmp_A)
                    r_b = np.matmul(tmp_A.T, tmp_b)

                    A[i_count * 3 : i_count * 3 + 6, i_count * 3 : i_count * 3 + 6] += r_A[
                        0:6, 0:6
                    ]
                    b[i_count * 3 : i_count * 3 + 6] += r_b[0:6]
                    A[-2:, -2:] += r_A[-2:, -2:]
                    b[-2:] += r_b[-2:]

                    A[i_count * 3 : i_count * 3 + 6, n_state - 2 :] += r_A[0:6, -2:]
                    A[n_state - 2 :, i_count * 3 : i_count * 3 + 6] += r_A[-2:, 0:6]
                    i_count += 1

                A = A * 1000.0
                b = b * 1000.0
                x = np.matmul(np.linalg.inv(A), b)
                dg = x[-2:]
                g0 = g0 + np.matmul(lxly, dg)
                g0 = g0 / np.linalg.norm(g0) * 9.81
                # s = x[-1] / 100.0

            # NOTE: s is already set to 1.0 before gravity refinement loop for stereo.
            # The disable_scale check here is redundant but kept for safety.
            if disable_scale:
                s = 1.0

            # Diagnostic output for stereo VI alignment
            print(f"\033[33m[Stereo VI] Gravity estimate: g0={g0}, |g0|={np.linalg.norm(g0):.4f}\033[0m")
            print(f"\033[33m[Stereo VI] Scale: s={s:.6f} (should be 1.0 for stereo)\033[0m")

            # Check velocity magnitudes
            vel_norms = [np.linalg.norm(x[i*3:(i+1)*3]) for i in range(t1-t0)]
            print(f"\033[33m[Stereo VI] Velocity norms (body frame): min={min(vel_norms):.3f}, max={max(vel_norms):.3f}, mean={np.mean(vel_norms):.3f} m/s\033[0m")

            # Check translation magnitudes before and after
            trans_norms = [np.linalg.norm(wTbs[i, 0:3, 3]) for i in range(t0, t1)]
            print(f"\033[33m[Stereo VI] Translation norms: min={min(trans_norms):.3f}, max={max(trans_norms):.3f} m\033[0m")

            if math.fabs(np.linalg.norm(g0) - 9.81) < 0.5 and s > 0:
                print("\033[32mV-I successfully initialized! stereo version\033[0m")
            else:
                # STEREO FIX: Abort initialization if gravity estimate is too far from 9.81
                print(f"\033[31m WARNING: VI init failed! g_norm={np.linalg.norm(g0):.3f}, s={s:.3f}. Skipping this init attempt. \033[0m")
                return  # Don't proceed with bad initialization

            # visualInitialAlign
            # STEREO FIX: s=1.0 for stereo, so this is effectively a no-op
            wTbs[:, 0:3, 3] *= s

            # Use refined velocities from the final gravity refinement iteration
            # The gravity refinement loop jointly optimizes velocities and gravity,
            # so the final 'x' contains the best velocity estimates
            for i in range(0, t1 - t0):
                self.state.vs[i + t0] = np.matmul(
                    wTbs[i + t0, 0:3, 0:3], x[i * 3 : i * 3 + 3]
                )

            # g2R
            ng1 = g0 / np.linalg.norm(g0)
            ng2 = np.array([0, 0, 1.0])
            R0 = trans.FromTwoVectors(ng1, ng2)
            yaw = trans.R2ypr(R0)[0]
            R0 = np.matmul(trans.ypr2R(np.array([-yaw, 0, 0])), R0)

            # align for visualization
            # ppp = np.matmul(R0, wTbs[t1 - 1, 0:3, 3])
            # RRR = np.matmul(R0, wTbs[t1 - 1, 0:3, 0:3])

            g = np.matmul(R0, g0)
            for i in range(0, t1):
                wTbs[i, 0:3, 3] = np.matmul(R0, wTbs[i, 0:3, 3])
                wTbs[i, 0:3, 0:3] = np.matmul(R0, wTbs[i, 0:3, 0:3])
                self.state.vs[i] = np.matmul(R0, self.state.vs[i])
                self.state.wTbs[i] = gtsam.Pose3(wTbs[i])

            self.vi_init_t1 = t1
            self.vi_init_time = self.tlist[self.pg.tstamps_[t1 - 1]]

            if not ignore_lever:
                wTcs = np.matmul(wTbs, self.Tbc.matrix())
            else:
                T_tmp = self.Tbc.matrix()
                T_tmp[0:3, 3] = 0.0
                wTcs = np.matmul(wTbs, T_tmp)

            for i in range(0, t1):
                TTT = np.linalg.inv(wTcs[i])
                q = torch.tensor(Rotation.from_matrix(TTT[:3, :3]).as_quat())
                t = torch.tensor(TTT[:3, 3])
                self.pg.poses_[i] = torch.cat([t, q])
                # STEREO FIX: Depths are already metric from stereo baseline.
                # Dividing by s=1.0 is a no-op but could introduce float precision issues.
                # Only rescale if s is significantly different from 1.0 (shouldn't happen in stereo)
                if abs(s - 1.0) > 1e-6:
                    self.pg.patches_[i, :, 2] /= s

            # For all non-keyframe poses
            # s = torch.tensor(s).to(dtype=self.pg.poses_.dtype, device=self.pg.poses_.device)
            # for t, (t0, dP) in self.pg.delta.items():
            #     self.pg.delta[t] = (t0, dP.scale(s))

    def init_VI(self):
        """initialize the V-I system, referring to VIN-Fusion"""
        sum_g = np.zeros(3, dtype=np.float64)
        ccount = 0
        for i in range(self.t1 - 16, self.t1 - 1):
            dt = self.state.preintegrations[i].deltaTij()
            tmp_g = self.state.preintegrations[i].deltaVij() / dt
            sum_g += tmp_g
            ccount += 1
        aver_g = sum_g * 1.0 / ccount
        var_g = 0.0
        for i in range(self.t1 - 16, self.t1 - 1):
            dt = self.state.preintegrations[i].deltaTij()
            tmp_g = self.state.preintegrations[i].deltaVij() / dt
            var_g += np.linalg.norm(tmp_g - aver_g) ** 2
        var_g = math.sqrt(var_g / ccount)
        norm = np.linalg.norm(self.poses[-1].data[:3].cpu().numpy())
        if var_g < self.cfg.VI_INIT_VAR_G:
            print("IMU excitation not enough!", var_g, norm)
        else:
            poses = SE3(self.pg.poses_)
            self.plt_pos = [[], []]
            self.plt_pos_ref = [[], []]
            for i in range(0, self.t1):
                ppp = np.matmul(
                    poses[i].cpu().inv().matrix(), np.linalg.inv(self.Ti1c)
                )[0:3, 3]
                self.plt_pos[0].append(ppp[0])
                self.plt_pos[1].append(ppp[1])

            if not self.visual_only:
                # If there is an IMU
                self.VisualIMUAlignment(self.t1 - 8, self.t1, ignore_lever=True)
                self.update()
                # Update graph
                self.VisualIMUAlignment(self.t1 - 8, self.t1, ignore_lever=False)
                self.update()
                # Update graph
                self.imu_enabled = True  # Turn on IMU after completing visual-inertial alignment (IMU will be used in BA update after this~)
            else:
                # The following can be ignored
                # Report error
                raise ValueError("Visual only initialization in init_VI???")
                self.visual_only_init = True  # Use only visual, not imu

            self.set_prior(self.last_t0, self.t1)

            self.plt_pos = [[], []]
            self.plt_pos_ref = [[], []]
            for i in range(0, self.t1):
                TTT = self.state.wTbs[i].matrix()
                ppp = TTT[0:3, 3]
                qqq = Rotation.from_matrix(TTT[:3, :3]).as_quat()
                # Write results
                # self.result_file.writelines('%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f\n'%(self.tlist[i],ppp[0],ppp[1],ppp[2]\
                #                             ,qqq[0],qqq[1],qqq[2],qqq[3]))
                self.poses_save.append(
                    [
                        self.tlist[i],
                        ppp[0],
                        ppp[1],
                        ppp[2],
                        qqq[0],
                        qqq[1],
                        qqq[2],
                        qqq[3],
                    ]
                )
                # Save the current pose to the list, #x,y,z xyzw

                TTTref = np.matmul(self.refTw, TTT)
                # for visualization
                ppp = TTTref[0:3, 3]
                qqq = Rotation.from_matrix(TTTref[:3, :3]).as_quat()
                self.plt_pos[0].append(ppp[0])
                self.plt_pos[1].append(ppp[1])

            for itr in range(1):
                self.update()

    def VIO_update(self):
        """perform VIO/EIO update"""
        self.t1 = self.n

        # If there is IMU data, and the time difference between the current time and self.video.vi_init_time is greater than 5s, reset reinit to True
        if self.imu_enabled and (
            self.tlist[self.pg.tstamps_[self.t1 - 1]] - self.vi_init_time > 5.0
        ):
            self.reinit = True
            self.vi_init_time = 1e9

        ## new frame comes, append IMU (insert imu information)
        cur_t = float(self.tlist[self.pg.tstamps_[self.t1 - 1]])
        # Get the current image timestamp

        while True:
            # If the index time of the current IMU is less than the current time
            # Insert IMU data
            if self.cur_imu_ii >= len(self.all_imu):
                return

            if not (self.all_imu[self.cur_imu_ii][0] < cur_t):
                break

            self.state.append_imu(
                self.all_imu[self.cur_imu_ii][0],
                self.all_imu[self.cur_imu_ii][4:7],
                self.all_imu[self.cur_imu_ii][1:4] / 180 * math.pi,
            )
            self.cur_imu_ii += 1  # Update IMU index, keep adding

        # Insert IMU data (at this point self.all_imu[self.cur_imu_ii][0] >= cur_t, but inserting the time cur_t and the next frame's IMU data seems to ensure time continuity)
        self.state.append_imu(
            cur_t,
            self.all_imu[self.cur_imu_ii][4:7],
            self.all_imu[self.cur_imu_ii][1:4] / 180 * math.pi,
        )
        self.state.append_img(cur_t)
        # Update state after inserting IMU

        # To ensure continuity, insert IMU data again, ensuring that the data in the IMU at this time is definitely greater than or equal to the current timestamp
        self.state.append_imu(
            self.all_imu[self.cur_imu_ii][0],
            self.all_imu[self.cur_imu_ii][4:7],
            self.all_imu[self.cur_imu_ii][1:4] / 180 * math.pi,
        )
        self.cur_imu_ii += 1

        ## predict pose (<5 ms)
        if self.imu_enabled:
            # If IMU is used
            Twc = (self.state.wTbs[-1] * self.Tbc).matrix()
            # The latest Twb*Tbc
            TTT = torch.tensor(np.linalg.inv(Twc))
            # Get its inverse, which is Tcw
            q = torch.tensor(Rotation.from_matrix(TTT[:3, :3]).as_quat())
            # Get the quaternion
            t = TTT[:3, 3]
            self.pg.poses_[self.t1 - 1] = torch.cat([t, q])
            # Initialize the current pose

        self.update()
        # Perform update operation

        # Save and output the pose result
        poses = SE3(self.pg.poses_)
        # Get pose
        TTT = np.matmul(
            poses[self.t1 - 1].cpu().inv().matrix(), np.linalg.inv(self.Ti1c)
        )
        # Get the latest frame and convert to body frame
        # If IMU is used or only visual is used and it has been initialized
        if self.imu_enabled or (self.visual_only and self.visual_only_init):
            ppp = TTT[0:3, 3]
            qqq = Rotation.from_matrix(TTT[:3, :3]).as_quat()
            self.poses_save.append(
                [cur_t, ppp[0], ppp[1], ppp[2], qqq[0], qqq[1], qqq[2], qqq[3]]
            )
            # Save the current pose to the list, #x,y,z xyzw
            # save the bias state.
            self._log_bias_state(self.t1 - 1, float(cur_t))

        self.keyframe()
        # Keyframe management
        self.t1 = self.n  # Update t1, because it might have been affected at the keyframe! (This should mainly affect initialization!!!)

        ## Try visual-inertial initialization. try initializing VI (vi_warmup is the number of frames for visual initialization, which is 12)
        if (
            self.t1 > self.vi_warmup
            and self.vi_init_t1 < 0
            and self.tlist[-1] >= self.cfg.VI_WARM_UP_T
        ):
            # The number of frames is greater than 12 and the initialization time is less than 0
            if self.visual_only:
                # IMU is not used, this is a passed parameter
                self.visual_only_init = True
            else:
                self.init_VI()
                # Visual initialization will only be performed when IMU is used

        # End of processing the current frame

    def __call__(self, tstamp, images, intrinsics):
        """track new frame"""
        # Create a copy of the current frame
        image_p = images[0]
        image_s = images[1]
        current_frame = image_p.clone()

        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.long_term_lc(image_p, self.n)

        if (self.n + 1) >= self.N:
            raise Exception(
                f'The buffer size is too small. You can increase it using "--buffer {self.N * 2}"'
            )

        if self.viewer is not None:
            self.viewer.update_image(image_p.contiguous())

        image_p = self.normalize_voxel(image_p)
        if image_p is None:
            print("skip frame due to empty voxel")
            return
        image_s = self.normalize_voxel(image_s)
        if image_s is None:
            print("skip frame due to empty voxel")
            return

        with Timer("patchify", enabled=self.enable_timing, file=self.timing_file):
            with autocast(device_type="cuda", enabled=self.cfg.MIXED_PRECISION):
                fmap, gmap, imap, patches, _, clr = self.network.patchify(
                    image_p,
                    patches_per_image=self.cfg.PATCHES_PER_FRAME,
                    return_color=True,
                    scorer_eval_mode=self.cfg.SCORER_EVAL_MODE,
                    scorer_eval_use_grid=self.cfg.SCORER_EVAL_USE_GRID,
                )

                fmap_s = self.network.patchify.fnet(image_s) / 4.0

        ### update state attributes ###
        self.tlist.append(tstamp)
        self.pg.tstamps_[self.n] = self.counter
        self.pg.intrinsics_[self.n] = intrinsics[0] / self.RES
        self.pg.intrinsics_s_[self.n] = intrinsics[1] / self.RES

        # color info for visualization
        clr = (clr[0, :, [0, 0, 0]] + 0.5) * (255.0 / 2)
        self.pg.colors_[self.n] = clr.to(torch.uint8)

        self.pg.index_[self.n + 1] = self.n + 1
        self.pg.index_map_[self.n + 1] = self.m + self.M

        if self.n > 1:
            if self.cfg.MOTION_MODEL == "DAMPED_LINEAR":
                P1 = SE3(self.pg.poses_[self.n - 1])
                P2 = SE3(self.pg.poses_[self.n - 2])

                # To deal with varying camera hz
                *_, a, b, c = [1] * 3 + self.tlist
                fac = (c - b) / (b - a)

                xi = self.cfg.MOTION_DAMPING * fac * (P1 * P2.inv()).log()
                tvec_qvec = (SE3.exp(xi) * P1).data
                self.pg.poses_[self.n] = tvec_qvec
            else:
                tvec_qvec = self.pg.poses_[self.n - 1]
                self.pg.poses_[self.n] = tvec_qvec

        # TODO better depth initialization
        patches[:, :, 2] = torch.rand_like(patches[:, :, 2, 0, 0, None, None]) * 0.002

        self.pg.patches_[self.n] = patches
        # self.images[self.n] = current_frame.cpu().numpy().transpose(1, 2, 0)

        ### update network attributes ###
        self.imap_[self.n % self.pmem] = imap.squeeze()
        self.gmap_[self.n % self.pmem] = gmap.squeeze()
        self.fmap1_[:, self.n % self.mem] = F.avg_pool2d(fmap[0], 1, 1)
        self.fmap2_[:, self.n % self.mem] = F.avg_pool2d(fmap[0], 4, 4)
        self.fmap1_s_[:, self.n % self.mem] = F.avg_pool2d(fmap_s[0], 1, 1)
        self.fmap2_s_[:, self.n % self.mem] = F.avg_pool2d(fmap_s[0], 4, 4)

        self.counter += 1
        if self.n > 0 and not self.is_initialized:
            if self.motion_probe() < 2.0:
                self.pg.delta[self.counter - 1] = (self.counter - 2, Id[0])
                return

        self.n += 1
        self.m += self.M

        if self.cfg.LOOP_CLOSURE:
            if self.n - self.last_global_ba >= self.cfg.GLOBAL_OPT_FREQ:
                """ Add loop closure factors """
                lii, ljj = self.pg.edges_loop()
                if lii.numel() > 0:
                    self.last_global_ba = self.n
                    self.append_factors(lii, ljj)

        # Add forward and backward factors
        self.append_factors(*self.__edges_forw())
        self.append_factors(*self.__edges_back())

        if self.n == 8 and not self.is_initialized:
            self.__initialize()
        elif self.is_initialized:
            self.VIO_update()

        if self.cfg.CLASSIC_LOOP_CLOSURE:
            self.long_term_lc.attempt_loop_closure(self.n)
            self.long_term_lc.lc_callback()
            
    def _init_patch_depth_logging(self):
        self.enable_patch_depth_logging = bool(
            getattr(self.cfg, "LOG_PATCH_DEPTHS", False)
        )
        self.patch_depth_log_path = None
        self.patch_depth_index_filter = set()
        self.patch_depth_coord_filter = []
        self.patch_depth_pixel_tol = float(
            getattr(self.cfg, "PATCH_DEPTH_PIXEL_TOL", 2.0)
        )
        self._patch_depth_header_written = False

        if not self.enable_patch_depth_logging:
            return

        log_file = getattr(self.cfg, "PATCH_DEPTH_LOG_FILE", "") or "patch_depths.csv"
        self.patch_depth_log_path = Path(log_file)

        valid_ids = set()
        for idx in getattr(self.cfg, "PATCH_DEPTH_FILTER_IDS", []):
            try:
                val = int(idx)
            except (TypeError, ValueError):
                continue
            if 0 <= val < self.M:
                valid_ids.add(val)
        self.patch_depth_index_filter = valid_ids

        coord_filters = []
        for entry in getattr(self.cfg, "PATCH_DEPTH_FILTER_PIXELS", []):
            if isinstance(entry, dict):
                if "x" in entry and "y" in entry:
                    coord_filters.append((float(entry["x"]), float(entry["y"])))
            elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                coord_filters.append((float(entry[0]), float(entry[1])))
        self.patch_depth_coord_filter = coord_filters

    def _frame_timestamp(self, frame_idx):
        if frame_idx < 0 or frame_idx >= self.n:
            return None
        stamp_idx = int(self.pg.tstamps_[frame_idx].item())
        if 0 <= stamp_idx < len(self.tlist):
            return float(self.tlist[stamp_idx])
        return None

    def _should_log_patch(self, local_idx, x_px, y_px):
        if self.patch_depth_index_filter and local_idx not in self.patch_depth_index_filter:
            return False

        if self.patch_depth_coord_filter:
            tol_sq = self.patch_depth_pixel_tol * self.patch_depth_pixel_tol
            for cx, cy in self.patch_depth_coord_filter:
                dx = x_px - cx
                dy = y_px - cy
                if dx * dx + dy * dy <= tol_sq:
                    return True
            return False

        return True

    def _write_patch_depth_rows(self, rows):
        if not rows or self.patch_depth_log_path is None:
            return

        path = self.patch_depth_log_path
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = (not self._patch_depth_header_written) or (not path.exists())

        with path.open("a", newline="") as handle:
            writer = csv.writer(handle)
            if write_header:
                writer.writerow(
                    [
                        "timestamp",
                        "frame_graph_idx",
                        "stamp_idx",
                        "patch_local_idx",
                        "x_feat",
                        "y_feat",
                        "x_px",
                        "y_px",
                        "inv_depth",
                        "depth",
                    ]
                )
                self._patch_depth_header_written = True

            writer.writerows(rows)
            
    def _maybe_log_patch_depths(self, frame_idx, timestamp=None):
        if not self.enable_patch_depth_logging or self.n == 0:
            return

        if frame_idx < 0 or frame_idx >= self.n:
            return

        if timestamp is None:
            timestamp = self._frame_timestamp(frame_idx)

        if timestamp is None:
            return

        center = self.P // 2
        patch_center = (
            self.pg.patches_[frame_idx, :, :, center, center].detach().cpu()
        )
        coords = patch_center[:, :2]
        inv_depths = patch_center[:, 2]
        stamp_idx = int(self.pg.tstamps_[frame_idx].item())

        rows = []
        res = float(self.RES)
        for local_idx in range(coords.shape[0]):
            x_feat = float(coords[local_idx, 0])
            y_feat = float(coords[local_idx, 1])
            x_px = x_feat * res
            y_px = y_feat * res

            if not self._should_log_patch(local_idx, x_px, y_px):
                continue

            inv_depth_val = float(inv_depths[local_idx])
            depth_val = ""
            if math.isfinite(inv_depth_val) and abs(inv_depth_val) > 1e-6:
                depth_val = 1.0 / inv_depth_val

            rows.append(
                [
                    timestamp,
                    frame_idx,
                    stamp_idx,
                    local_idx,
                    x_feat,
                    y_feat,
                    x_px,
                    y_px,
                    inv_depth_val,
                    depth_val,
                ]
            )

        self._write_patch_depth_rows(rows)
        
    def _log_bias_state(self, frame_idx, timestamp):
        """
        Log current accelerometer and gyroscope biases for the given frame.

        Parameters
        ----------
        frame_idx : int
            Index in pose / bias arrays (0-based).
        timestamp : float
            Timestamp (same units as self.tlist, e.g. seconds).
        """
        # Logging can be disabled by setting IMU_BIAS_LOG_FILE = "" in cfg.
        if self.bias_log_path is None:
            return

        # Safety checks
        if frame_idx < 0:
            return
        if not hasattr(self.state, "bs") or frame_idx >= len(self.state.bs):
            return

        bias = self.state.bs[frame_idx]
        if bias is None:
            return

        # Extract accel / gyro biases from gtsam.imuBias.ConstantBias
        try:
            acc = bias.accelerometer()
            gyro = bias.gyroscope()
            acc_vec = np.array([acc.x(), acc.y(), acc.z()], dtype=float)
            gyro_vec = np.array([gyro.x(), gyro.y(), gyro.z()], dtype=float)
        except AttributeError:
            # Fallback: use 6D vector ordering [ax, ay, az, gx, gy, gz]
            vec = np.array(bias.vector(), dtype=float).reshape(-1)
            acc_vec = vec[:3]
            gyro_vec = vec[3:6]

        bg_norm = float(np.linalg.norm(gyro_vec))
        ba_norm = float(np.linalg.norm(acc_vec))

        # Frame's index into tlist (same convention as pose logging)
        stamp_idx = -1
        try:
            if 0 <= frame_idx < len(self.pg.tstamps_):
                stamp_idx = int(self.pg.tstamps_[frame_idx].item())
        except Exception:
            stamp_idx = -1

        row = [
            float(timestamp),          # timestamp
            int(frame_idx),            # frame_idx (graph state index)
            int(stamp_idx),            # index into tlist (if valid)
            gyro_vec[0], gyro_vec[1], gyro_vec[2], bg_norm,
            acc_vec[0], acc_vec[1], acc_vec[2], ba_norm,
        ]

        path = self.bias_log_path
        path.parent.mkdir(parents=True, exist_ok=True)

        write_header = (not self._bias_header_written) or (not path.exists())
        with path.open("a", newline="") as handle:
            writer = csv.writer(handle)
            if write_header:
                writer.writerow(
                    [
                        "timestamp",
                        "frame_idx",
                        "stamp_idx",
                        "bg_x",
                        "bg_y",
                        "bg_z",
                        "bg_norm",
                        "ba_x",
                        "ba_y",
                        "ba_z",
                        "ba_norm",
                    ]
                )
                self._bias_header_written = True

            writer.writerow(row)
            
    def _log_factor_errors(self, values, t0: int, t1: int):
        """Aggregate factor errors by type and append to CSV for debugging."""
        if self.factor_error_log_path is None:
            return
        if values is None or self.cur_graph is None:
            return

        totals = {"visual": 0.0, "imu": 0.0, "prior": 0.0, "marginal": 0.0, "other": 0.0}
        counts = {k: 0 for k in totals}

        for idx in range(int(self.cur_graph.size())):
            factor = self.cur_graph.at(idx)
            try:
                err_val = float(factor.error(values))
            except Exception:
                continue

            if isinstance(factor, gtsam.gtsam.CombinedImuFactor):
                cat = "imu"
            elif isinstance(factor, gtsam.PriorFactorPose3) or isinstance(
                factor, gtsam.PriorFactorConstantBias
            ):
                cat = "prior"
            elif isinstance(factor, gtsam.LinearContainerFactor):
                # LinearContainerFactor is used for visual Hessian and marginalized priors
                cat = "marginal" if self.marg_factor is not None and factor.equals(self.marg_factor) else "visual"
            else:
                cat = "other"

            totals[cat] += err_val
            counts[cat] += 1

        total_err = sum(totals.values())
        total_count = sum(counts.values())

        try:
            ts_idx = int(self.pg.tstamps_[t1 - 1].item()) if t1 > 0 else -1
            timestamp = float(self.tlist[ts_idx]) if 0 <= ts_idx < len(self.tlist) else float("nan")
        except Exception:
            timestamp = float("nan")

        path = self.factor_error_log_path
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = (not self._factor_error_header_written) or (not path.exists())
        with path.open("a", newline="") as handle:
            writer = csv.writer(handle)
            if write_header:
                writer.writerow(
                    [
                        "timestamp",
                        "t0",
                        "t1",
                        "visual_error",
                        "visual_count",
                        "imu_error",
                        "imu_count",
                        "prior_error",
                        "prior_count",
                        "marginal_error",
                        "marginal_count",
                        "other_error",
                        "other_count",
                        "total_error",
                        "total_count",
                    ]
                )
                self._factor_error_header_written = True

            writer.writerow(
                [
                    timestamp,
                    int(t0),
                    int(t1),
                    totals["visual"],
                    counts["visual"],
                    totals["imu"],
                    counts["imu"],
                    totals["prior"],
                    counts["prior"],
                    totals["marginal"],
                    counts["marginal"],
                    totals["other"],
                    counts["other"],
                    total_err,
                    total_count,
                ]               
            )

    def _log_factor_errors_detailed(
        self,
        initial: gtsam.Values,
        result: gtsam.Values,
        t0: int,
        t1: int,
        h_symmetry_norm: float | None = None,
        hg_symmetry_norm: float | None = None,
        iter_idx: int | None = None,
    ):
        """Write per-factor errors (before/after) and step norms to CSV (with iteration index)."""
        if self.factor_error_log_path is None:
            return
        if initial is None or result is None or self.cur_graph is None:
            return

        try:
            total_before = float(self.cur_graph.error(initial))
        except Exception:
            total_before = float("nan")
        try:
            total_after = float(self.cur_graph.error(result))
        except Exception:
            total_after = float("nan")

        # max norm of pose updates
        step_norm = float("nan")
        norms = []
        for i in range(t0, t1):
            try:
                xi = gtsam.Pose3.Logmap(initial.atPose3(X(i)).inverse() * result.atPose3(X(i)))
                norms.append(np.linalg.norm(xi))
            except Exception:
                continue
        if norms:
            step_norm = float(max(norms))

        try:
            ts_idx = int(self.pg.tstamps_[t1 - 1].item()) if t1 > 0 else -1
            timestamp = float(self.tlist[ts_idx]) if 0 <= ts_idx < len(self.tlist) else float("nan")
        except Exception:
            timestamp = float("nan")

        h_val = float(h_symmetry_norm) if h_symmetry_norm is not None else float("nan")
        sym_val = float(hg_symmetry_norm) if hg_symmetry_norm is not None else float("nan")
        iter_val = float(iter_idx) if iter_idx is not None else float("nan")

        path = self.factor_error_log_path
        path.parent.mkdir(parents=True, exist_ok=True)
        write_header = (not self._factor_error_header_written) or (not path.exists())
        with path.open("a", newline="") as handle:
            writer = csv.writer(handle)
            if write_header:
                writer.writerow(
                    [
                        "timestamp",
                        "t0",
                        "t1",
                        "iter_idx",
                        "factor_idx",
                        "factor_type",
                        "error_before",
                        "error_after",
                        "total_before",
                        "total_after",
                        "step_norm_max",
                        "h_symmetry_norm",
                        "hg_symmetry_norm",
                    ]
                )
                self._factor_error_header_written = True

            for f_i in range(int(self.cur_graph.size())):
                f = self.cur_graph.at(f_i)
                try:
                    err_before = float(f.error(initial))
                except Exception:
                    err_before = float("nan")
                try:
                    err_after = float(f.error(result))
                except Exception:
                    err_after = float("nan")

                writer.writerow(
                    [
                        timestamp,
                        int(t0),
                        int(t1),
                        iter_val,
                        int(f_i),
                        type(f).__name__,
                        err_before,
                        err_after,
                        total_before,
                        total_after,
                        step_norm,
                        h_val,
                        sym_val,
                    ]
                )

    def normalize_voxel(self, image):
        image = image[None, None]

        if self.n == 0:
            nonzero_ev = image != 0.0
            zero_ev = ~nonzero_ev
            num_nonzeros = nonzero_ev.sum().item()
            num_zeros = zero_ev.sum().item()
            # [DEBUG]
            # print("nonzero-zero-ratio", num_nonzeros, num_zeros, num_nonzeros / (num_zeros + num_nonzeros))
            if num_nonzeros / (num_zeros + num_nonzeros) < 2e-2:
                # TODO eval hyperparam (add to config.py)
                print("skip voxel at due to lack of events!")
                return None

        b, n, v, h, w = image.shape
        flatten_image = image.view(b, n, -1)

        if self.cfg.NORM.lower() == "none":
            pass
        elif self.cfg.NORM.lower() == "rescale" or self.cfg.NORM.lower() == "norm":
            # Normalize (rescaling) neg events into [-1,0) and pos events into (0,1] sequence-wise
            # Preserve pos-neg inequality (quantity only)
            pos = flatten_image > 0.0
            neg = flatten_image < 0.0
            vx_max = (
                torch.Tensor([1]).to("cuda")
                if pos.sum().item() == 0
                else flatten_image[pos].max(dim=-1, keepdim=True)[0]
            )
            vx_min = (
                torch.Tensor([1]).to("cuda")
                if neg.sum().item() == 0
                else flatten_image[neg].min(dim=-1, keepdim=True)[0]
            )
            # [DEBUG]
            # print("vx_max", vx_max.item())
            # print("vx_min", vx_min.item())
            if vx_min.item() == 0.0 or vx_max.item() == 0.0:
                # no information for at least one polarity
                print("empty voxel at!")
                return
            flatten_image[pos] = flatten_image[pos] / vx_max
            flatten_image[neg] = flatten_image[neg] / -vx_min
        elif self.cfg.NORM.lower() == "standard" or self.cfg.NORM.lower() == "std":
            # Data standardization of events only
            # Does not preserve pos-neg inequality
            # see https://github.com/uzh-rpg/rpg_e2depth/blob/master/utils/event_tensor_utils.py#L52
            nonzero_ev = flatten_image != 0.0
            num_nonzeros = nonzero_ev.sum(dim=-1)
            if torch.all(num_nonzeros > 0):
                # compute mean and stddev of the **nonzero** elements of the event tensor
                # we do not use PyTorch's default mean() and std() functions since it's faster
                # to compute it by hand than applying those funcs to a masked array

                mean = (
                    torch.sum(flatten_image, dim=-1, dtype=torch.float32) / num_nonzeros
                )
                # force torch.float32 to prevent overflows when using 16-bit precision
                stddev = torch.sqrt(
                    torch.sum(flatten_image**2, dim=-1, dtype=torch.float32)
                    / num_nonzeros
                    - mean**2
                )
                mask = nonzero_ev.type_as(flatten_image)
                flatten_image = (
                    mask * (flatten_image - mean[..., None]) / stddev[..., None]
                )
        else:
            print(f"{self.cfg.NORM} not implemented")
            raise NotImplementedError

        image = flatten_image.view(b, n, v, h, w)

        if image.shape[-1] == 346:
            image = image[..., 1:-1]
            # hack for MVSEC, FPV,...

        return image
    


def CustomHessianFactor(values: gtsam.Values, H: np.ndarray, v: np.ndarray):
    info_expand = np.zeros([H.shape[0] + 1, H.shape[1] + 1])
    info_expand[0:-1, 0:-1] = H
    info_expand[0:-1, -1] = v

    info_expand[-1, -1] = np.matmul(v.T, np.matmul(np.linalg.inv(H), v))
    h_f = gtsam.HessianFactor(values.keys(), [6] * len(values.keys()), info_expand)
    l_c = gtsam.LinearContainerFactor(h_f, values)
    return l_c

