# Stereo Deep Event-Inertial Odometry (S-DEIO)

## System Architecture & Stereo Epipolar Line Search

---

## Table of Contents

1. System Overview
2. Pipeline Architecture
3. Feature Extraction & Patch Selection
4. Correlation Volumes
5. GRU Update Operator
6. Bundle Adjustment
7. Stereo Extension
8. IMU Integration & Visual-Inertial Alignment
9. Stereo Epipolar Line Search
10. Implementation Details
11. Experimental Setup

---

## 1. System Overview

### What is S-DEIO?

S-DEIO is a real-time stereo event-based visual-inertial odometry system. It estimates 6-DoF camera poses from:

- **Stereo event cameras** (neuromorphic sensors that output per-pixel brightness changes)
- **IMU** (accelerometer + gyroscope)

The system builds on the DPVO (Deep Patch Visual Odometry) architecture, extending it from monocular RGB to stereo event+IMU.

### Variant Family

| Variant | Input | Stereo | IMU | Entry Point |
|---------|-------|--------|-----|-------------|
| DPVO | RGB | No | No | dpvo.py |
| DEVO | Events | No | No | devo.py |
| DVIO | RGB | Yes | Yes | dvio.py |
| **DEIO** | **Events** | **Yes** | **Yes** | **deio.py** |

All variants share the same neural network weights (`net.py`) and CUDA BA kernels (`fastba/`). The key difference is the sensor fusion frontend.

### Key Design Principles

1. **Patch-based**: Track sparse 3x3 patches, not dense pixels
2. **Learned correlation**: Neural network replaces handcrafted descriptors
3. **Iterative refinement**: GRU-based recurrent updates (not one-shot)
4. **Joint optimization**: Single Gauss-Newton system for poses + depths
5. **Tightly-coupled IMU**: Factor graph with preintegrated IMU factors

---

## 2. Pipeline Architecture

### High-Level Flow

```
Event Voxel Grid (Left + Right)
         |
    [Patchify]
         |
    Feature Maps + Patch Descriptors
         |
    [Edge Creation]
         |
    (ii, jj, kk) edge triples
         |
    [Iterative Update Loop]
    |                      |
    |   [Reproject]        |
    |       |              |
    |   [Correlate]        |
    |       |              |
    |   [GRU Update]       |
    |       |              |
    |   [BA Solve]         |
    |       |              |
    +-------+--------------+
         |
    Optimized Poses + Depths
         |
    [IMU Factor Graph]
         |
    Final Trajectory
```

### Frame Processing Timeline

```
Frame 1-7:  Accumulate keyframes, build initial edges
Frame 8:    __initialize() — 12 BA iterations, then VI alignment
Frame 9+:   VIO_update() — incremental update per keyframe
```

### Data Dimensions (default config)

| Parameter | Value | Description |
|-----------|-------|-------------|
| P | 3 | Patch size (3x3 pixels) |
| M | 96 | Patches per frame (default.yaml) |
| N | 1024 | Maximum keyframes in buffer |
| DIM | 384 | Hidden state dimension |
| RES | 4.0 | Feature extraction resolution divisor |
| Radius | 3 | Correlation search radius |
| Bins | 5 | Event voxel temporal bins |

---

## 3. Feature Extraction & Patch Selection

### Input Representation

Event cameras output asynchronous per-pixel brightness changes `(x, y, t, p)`. These are accumulated into **voxel grids**:

- Temporal window: configurable period (e.g., 100ms)
- Voxel dimensions: `(bins=5, H, W)` — 5 temporal bins
- Each bin holds the weighted count of events in that time slice

### Encoder Network

```
Event Voxel Grid: (1, 5, H, W)
        |
  [BasicEncoder4] — Instance Norm, residual blocks
        |
  Feature Map (fmap): (1, 128, H/4, W/4)
        |
  [BasicEncoder4] — No norm, 384-dim
        |
  Context Map (imap): (1, 384, H/4, W/4)
```

Two separate encoder heads share the same input:
- **fmap** (128-dim): Matching features for correlation — what does this patch look like?
- **imap** (384-dim): Context features for GRU — what is the local scene structure?

### Patch Selection (Scorer Network)

```
fmap: (1, 128, H/4, W/4)
        |
  [Scorer] — Lightweight CNN
        |
  Score Map: (1, 1, H/4, W/4)
        |
  [Multinomial Sampling] — Draw M=96 patches
        |
  Patch Coordinates: (1, M, 2)  — (x, y) centers
```

The scorer learns to select patches with high trackability — corners, edges, textured regions.

### Patch Extraction

For each selected center `(cx, cy)`, extract a 3x3 grid of features:

```
gmap[i] = fmap[:, cx-1:cx+2, cy-1:cy+2]   → (128, 3, 3)
```

Plus initial inverse depth (randomly initialized):

```
patches[i] = (x_grid, y_grid, depth_grid)  → (3, 3, 3)
```

Depth initialization: `inv_depth ~ Uniform(0, 0.002)` (very distant initial assumption).

---

## 4. Correlation Volumes

### Purpose

Given a patch template (from the left camera at frame `i`) and a target feature map (left or right camera at frame `j`), compute a local similarity score grid around the predicted reprojection location.

### Reprojection

Before correlation, we predict where each patch should appear:

**Mono reprojection** (`reproject`):
```
X_i = K^{-1} * [x, y, 1] * depth      (backproject from frame i)
X_j = T_j^{-1} * T_i * X_i            (transform to frame j)
coords = K * X_j / Z_j                 (project to image)
```

**Stereo reprojection** (`reproject_s`):
```
X_i = K_left^{-1} * [x, y, 1] * depth  (backproject from left at frame i)
X_j = (T_extr * T_j)^{-1} * T_i * X_i  (transform to right at frame j)
coords_s = K_right * X_j / Z_j          (project with right intrinsics)
```

### CUDA Correlation Kernel

The `altcorr` kernel computes dot-product correlation between patch templates and target features:

```
For each edge (ii, jj, kk):
  For each offset (dx, dy) in [-3, +3] x [-3, +3]:
    For each patch pixel (u, v) in [0, 2] x [0, 2]:
      score = sum_c( gmap[kk, c, u, v] * fmap[jj, c, y+dy, x+dx] )
```

With **bilinear interpolation** at sub-pixel reprojection locations.

### Multi-Scale Correlation

Two pyramid levels capture different motion magnitudes:

```
Level 0: altcorr.corr(gmap, pyramid[0], coords / 1, ...)  → fine motion
Level 1: altcorr.corr(gmap, pyramid[1], coords / 4, ...)  → coarse motion
```

### Output Shape

```
Per level: (1, E, 7, 7, 3, 3)
                    |  |  |  |
                    |  |  |  +-- patch height
                    |  |  +----- patch width
                    |  +-------- y search offsets (-3 to +3)
                    +----------- x search offsets (-3 to +3)

Stacked: (1, E, 7, 7, 3, 3, 2)    — 2 pyramid levels
Flattened: (1, E, 882)             — input to GRU
```

Each of the 882 values encodes: "how well does this patch match at this offset, at this scale?"

---

## 5. GRU Update Operator

### Architecture

```
Correlation (882) ---[Linear 882→384]---> corr_feat (384)
                                             |
Context (384) ----[Linear 384→384]--------> ctx_feat (384)
                                             |
                           [Soft Aggregation over graph edges]
                                             |
Hidden State (384) ------[GRU Cell]-------> updated_hidden (384)
                                             |
                         +-------------------+------------------+
                         |                                      |
               [Linear 384→2]                         [Linear 384→2]
                         |                                      |
                   delta (x, y)                        weight (wx, wy)
                                                     (sigmoid activated)
```

### Two Separate Passes

The same network weights process mono and stereo correlation independently:

```python
# Mono: left patches tracked in left camera across time
net, (delta, weight, _) = network.update(net, ctx, corr, ...)

# Stereo: left patches matched in right camera
net_s, (delta_s, weight_s, _) = network.update(net_s, ctx, corr_s, ...)
```

- **Separate hidden states**: `net` (mono) and `net_s` (stereo) evolve independently
- **Shared context**: Both use left-camera context features (anchor patches are in the left frame)
- **Shared weights**: Same network parameters for both passes

### Output Interpretation

- **delta** `(1, E, 2)`: Subpixel correction to the reprojected location. "The patch actually lands 0.3px left and 0.1px up from where the current depth/pose predicts."
- **weight** `(1, E, 2)`: Per-axis confidence in `[0, 1]`. High weight = reliable match, fed directly into BA as measurement precision.

### Target Construction

```python
target   = coords[..., P//2, P//2]   + delta        # mono
target_s = coords_s[..., P//2, P//2] + delta_s      # stereo
```

The center pixel of the reprojected patch, corrected by the GRU's predicted flow.

---

## 6. Bundle Adjustment

### Problem Formulation

Minimize the weighted reprojection error over all active edges:

```
E(X, Z) = sum_{(i,j,k)} [ w_ij * || target_ij - pi(T_j^{-1} * T_i * X_k) ||^2 ]
         + sum_{(i,j,k)} [ w_ij_s * || target_ij_s - pi_s(T_extr * T_j^{-1} * T_i * X_k) ||^2 ]
```

Where:
- `X = {T_0, ..., T_n}` — camera poses (SE3)
- `Z = {z_0, ..., z_m}` — patch inverse depths
- `pi()` — projection function (left camera)
- `pi_s()` — stereo projection function (right camera via extrinsic)

### Gauss-Newton with Schur Complement

The CUDA kernel builds the normal equations in one pass:

```
[B   E] [dX]   [v]
[E^T C] [dZ] = [u]
```

Where:
- `B` `(6N x 6N)` — Hessian block for poses (6-DoF each)
- `E` `(6N x M)` — Cross-coupling between poses and depths
- `C` `(M x M)` — Diagonal Hessian for depths
- `v` `(6N)` — Pose gradient
- `u` `(M)` — Depth gradient

**Schur complement** eliminates depth variables:

```
S = B - E * C^{-1} * E^T
dX = S^{-1} * (v - E * C^{-1} * u)
dZ = C^{-1} * (u - E^T * dX)
```

This reduces the system from `(6N + M) x (6N + M)` to `(6N x 6N)`.

### Mono + Stereo Hessian Accumulation

The CUDA kernel processes both in a single pass:

```cuda
// MONO residuals (left → left across time)
for (row = 0; row < 2; row++) {  // x and y independently
    w = mask * weight[n][row];
    // Accumulate into B, E, C, v, u with Jacobians J_i, J_j, J_z
}

// STEREO residuals (left → right, same or different time)
if (stereo) {
    // Compose extrinsic: T_stereo = T_extr * T_j
    actSE3Fully(tps, qps, tij, qij, tij_s, qij_s);

    for (row = 0; row < 2; row++) {  // x and y independently
        w = mask_s * weight_s[n][row];
        // Adjoint trick for Jacobian through extrinsic
        adjSE3(tps, qps, Jj, Jjs);
        adjSE3(tij_s, qij_s, Jj, Jis);
        // Accumulate into SAME B, E, C, v, u
    }
}
```

Both mono and stereo residuals contribute to a **single unified linear system**.

### The Adjoint Trick

When computing Jacobians for stereo, the extrinsic transform creates a chain:

```
T_stereo_ij = T_extr * T_j^{-1} * T_i
```

Instead of re-deriving Jacobians from scratch, the adjoint representation of SE3 allows transforming existing Jacobians through the extrinsic:

```cuda
adjSE3(t_extr, q_extr, J_target, J_transformed);
```

This is mathematically equivalent to `J_new = Ad(T_extr) * J_old`, avoiding redundant computation.

---

## 7. Stereo Extension

### What Stereo Adds

Without stereo, the system has **scale ambiguity** — monocular vision cannot distinguish a small nearby object from a large distant one. Stereo provides:

1. **Metric scale** from the known baseline between cameras
2. **Additional constraints** on depth from cross-camera correspondence
3. **Self-edges** (ii == jj): patches observed in left and right at the same timestep provide pure stereo depth constraints

### Data Flow (Stereo Components)

```
Left Camera                          Right Camera
-----------                          ------------
image_p → fmap, gmap, imap          image_s → fmap_s
             |                              |
        [pyramid]                     [pyramid_s]
             |                              |
        corr(gmap, pyramid)          corr_s(gmap, pyramid_s)
             |                              |
        GRU(net, corr)               GRU(net_s, corr_s)
             |                              |
        delta, weight                delta_s, weight_s
             |                              |
             +--------- BA -----------------+
                         |
                    Poses + Depths
```

Key design choice: **Patches are anchored in the left camera only**. The right camera provides matching features but no new patches. This avoids cross-camera data association.

### Stereo Extrinsic Convention

The BA kernel receives the extrinsic as `T_right_to_left`:

```
extrinsic = [tx, ty, tz, qx, qy, qz, qw]
```

This represents the position and orientation of the right camera expressed in the left camera's coordinate frame. The CUDA kernel uses it via:

```cuda
float tps[3] = {extrinsics[0][0], extrinsics[0][1], extrinsics[0][2]};
float qps[4] = {extrinsics[0][3], extrinsics[0][4], extrinsics[0][5], extrinsics[0][6]};
actSE3Fully(tps, qps, tij, qij, tij_s, qij_s);
```

---

## 8. IMU Integration & Visual-Inertial Alignment

### Factor Graph Structure

After visual initialization (frame 8), the system transitions to a GTSAM factor graph:

```
Variables per keyframe i:
  X(i) — Pose3 (SE3)
  V(i) — Vector3 (velocity)
  B(i) — imuBias::ConstantBias (6D: accel + gyro biases)

Factors:
  [CombinedImuFactor]  X(i), V(i), X(i+1), V(i+1), B(i), B(i+1)
  [PriorFactorPose3]   X(i) — from initial visual estimate
  [PriorFactorVector]  V(i) — velocity prior
  [CustomHessianFactor] — Visual BA Hessian wrapped as a GTSAM factor
  [Marginalization]    — Schur complement of removed keyframes
```

### Visual-Inertial Alignment

When transitioning from visual-only to VIO:

1. **Solve gyroscope bias**: Match IMU-predicted rotations to visual rotations
2. **Linear alignment**: Solve for velocities + gravity (+ scale for mono):
   ```
   deltaPij = v_i * dt - 0.5 * g * dt^2 + R_i^T * (t_j - t_i) * s
   deltaVij = v_j - v_i - g * dt
   ```
3. **Refine gravity**: Iteratively refine gravity direction on the 2-sphere
4. **Apply rotation**: Rotate entire trajectory so gravity aligns with [0, 0, -9.81]

For stereo, scale `s = 1.0` (known from baseline), so the system solves only for velocities and gravity.

### Sliding Window Marginalization

As the optimization window advances:

1. Extract the visual Hessian from the BA for the marginalizable poses
2. Wrap it as a `LinearContainerFactor` in GTSAM
3. Apply Schur complement to marginalize old poses
4. The marginalized information persists as a prior on the remaining variables

---

## 9. Stereo Epipolar Line Search

### Motivation

In the baseline system, `corr_s()` computes a **full 2D** 7x7 correlation grid between left-camera patches and right-camera features. For rectified stereo cameras, this is wasteful:

```
Rectified stereo geometry:
  - Corresponding points lie on the SAME horizontal scanline
  - The y-offset between left and right is always 0
  - Only the x-offset (horizontal disparity) carries information
```

The 6 off-epipolar rows in the 7x7 grid are pure noise. They:

1. **Dilute the GRU input**: 378 of 882 correlation values are noise
2. **Produce spurious y-corrections**: The GRU may output nonzero `delta_s[..., 1]`
3. **Add noisy y-residuals to BA**: The Hessian accumulates incorrect information from `weight_s[..., 1] * ry^2`

### The Epipolar Constraint

After stereo rectification, the fundamental matrix becomes:

```
F = [0  0  0]
    [0  0 -1]
    [0  1  0]
```

For any point `p_L` in the left image, its correspondence `p_R` in the right image satisfies:

```
p_R^T * F * p_L = 0   →   y_R = y_L
```

The search space collapses from 2D to 1D: only horizontal disparity `d = x_L - x_R` is unknown.

### Implementation: Zero-Mask + Y-Weight Suppression

The line search is implemented as a toggleable feature (`STEREO_LINE_SEARCH`) with changes in three locations:

#### Location 1: Config Toggle

```python
# config.py
_C.STEREO_LINE_SEARCH = False
```

Enabled at runtime: `--opts STEREO_LINE_SEARCH True`

#### Location 2: Correlation Masking (corr_s)

```python
def corr_s(self, coords, indicies=None):
    # Compute full 2D correlation (unchanged)
    corr1 = altcorr.corr(self.gmap, self.pyramid_s[0], coords/1, ii1, jj1, 3)
    corr2 = altcorr.corr(self.gmap, self.pyramid_s[1], coords/4, ii1, jj1, 3)

    if self.cfg.STEREO_LINE_SEARCH:
        # Shape: (B, edges, x_off=7, y_off=7, P_h=3, P_w=3)
        center_y = corr1.shape[3] // 2   # = 3 (the zero-offset row)
        mask = torch.zeros_like(corr1)
        mask[:, :, :, center_y, :, :] = 1.0
        corr1 = corr1 * mask             # Keep only y_offset = 0
        corr2 = corr2 * mask

    return torch.stack([corr1, corr2], -1).view(1, len(ii), -1)
```

**Effect on correlation volume:**

```
Before masking (7x7):           After masking (7x1 effective):

 . . . . . . .                  0 0 0 0 0 0 0
 . . . . . . .                  0 0 0 0 0 0 0
 . . . . . . .                  0 0 0 0 0 0 0
 . . . X . . .      →           . . . X . . .    ← epipolar line (y=0)
 . . . . . . .                  0 0 0 0 0 0 0
 . . . . . . .                  0 0 0 0 0 0 0
 . . . . . . .                  0 0 0 0 0 0 0

 49 active values               7 active, 42 zeroed
```

Per scale: 7 x 9 = 63 nonzero values (out of 441)
Both scales: 126 nonzero (out of 882 GRU input values)

#### Location 3: Y-Weight Suppression (update)

```python
# After GRU produces delta_s and weight_s:

if self.cfg.STEREO_LINE_SEARCH:
    # Fix y-target to reprojected value (no GRU correction in y)
    target_s[..., 1] = coords_s[..., P//2, P//2, 1]

    # Zero y-weight so BA ignores y-residual entirely
    weight_s[..., 1] = 0.0
```

### Why No CUDA Kernel Changes

The BA kernel already processes x and y independently:

```cuda
for (int row = 0; row < 2; row++) {
    if (row == 0) {
        r = rx_s;
        w = mask_s * weight_s[n][0];   // x-disparity
    } else {
        r = ry_s;
        w = mask_s * weight_s[n][1];   // y-residual ← 0 when line search
    }
    // All accumulations below multiply by w
    // When w = 0, entire row contributes nothing
    atomicAdd(&B[...], w * J[i] * J[j]);   // 0
    atomicAdd(&v[...], w * r * J[i]);       // 0
    atomicAdd(&E[...], w * Jz * J[i]);      // 0
    atomicAdd(&C[k],   w * Jz * Jz);        // 0
    atomicAdd(&u[k],   w * r * Jz);          // 0
}
```

Setting `weight_s[..., 1] = 0` in Python naturally zeroes all y-contributions in the CUDA kernel.

### Data Flow Comparison

```
                    Baseline (2D)                    Line Search (1D)
                    =============                    ================

corr_s():
  altcorr.corr()    (B, E, 7, 7, 3, 3)              (B, E, 7, 7, 3, 3)
                     49 corr values/patch             49 corr values/patch
  mask               [no change]                      zero rows != center_y
                                                      7 nonzero, 42 zero
  flatten            (1, E, 882)                      (1, E, 882)

GRU:
  nn.Linear(882→384) all 882 active                   126 active, 756 zero
  output             delta_s (B,E,2)                  delta_s (B,E,2)
                     weight_s (B,E,2)                 weight_s (B,E,2)

update():
  target_s           coords + delta (x,y)             x: coords + delta_s
                                                      y: coords only (no delta)
  weight_s           (wx, wy) from GRU                (wx, 0.0)

BA kernel:
  x-row              w = mask * wx → Hessian          same (unchanged)
  y-row              w = mask * wy → Hessian          w = 0 → zero contribution
```

### Expected Benefits

| Aspect | Baseline (2D) | Line Search (1D) |
|--------|---------------|------------------|
| Correlation noise | 42 off-epipolar values are noise | Only on-epipolar signal |
| GRU signal-to-noise | Diluted by noisy inputs | Cleaner input |
| BA condition | Noisy y-residual in Hessian | Pure x-disparity only |
| Degrees of freedom | 2 per stereo edge | 1 per stereo edge |
| Failure mode | Y-offsets may dominate | Requires good rectification |

### When It Should Help

- Well-rectified stereo pairs (epipolar error < 0.5px)
- Horizontally repetitive textures (2D search has vertical ambiguity)
- Combined with IMU (IMU already constrains vertical, y-residual is redundant)

### When Baseline Might Be Better

- Poorly rectified images (residual vertical epipolar error > 1px)
- Very sparse edges (need every measurement)
- If the GRU has learned to use y-correlation as an implicit quality signal

---

## 10. Implementation Details

### Files Modified

| File | Lines | Change |
|------|-------|--------|
| `src/dpvo/config.py` | 1 | `STEREO_LINE_SEARCH = False` toggle |
| `src/dpvo/deio.py` | ~15 | Mask in `corr_s()`, suppress in `update()` |
| `src/dpvo/dvio.py` | ~15 | Mirror of deio.py changes |

### Toggle Mechanism

The feature uses `yacs` configuration with runtime override:

```bash
# Disabled (default)
python eval/evaluate_m3ed_eiv.py data.h5 --gt gt.txt

# Enabled
python eval/evaluate_m3ed_eiv.py data.h5 --gt gt.txt --opts STEREO_LINE_SEARCH True
```

No recompilation needed. No CUDA kernel changes. No network retraining.

### Diagnostic Output

Every 10 frames, weight statistics are printed:

```
# Baseline:
[Weights n=50] Mono: mean=0.234, max=0.891 | Stereo: mean=0.156, max=0.743 | Self-edges: 12

# Line Search:
[Weights n=50] Mono: mean=0.234, max=0.891 | Stereo: mean=0.189, max=0.812 | Self-edges: 12 [LINE_SEARCH]
```

When line search is active:
- Stereo statistics report **x-component only** (y is always 0)
- `[LINE_SEARCH]` tag marks the output
- Higher stereo mean weight = GRU is more confident (good sign)

---

## 11. Experimental Setup

### Dataset: M3ED

Multi-sensor, Multi-environment, Multi-platform Event Dataset:

- **20 sequences** across indoor, outdoor, day, night environments
- **Platforms**: Spot robot, Falcon drone, Car
- **Sensors**: Stereo Prophesee event cameras, OVC IMU, LiDAR (for GT)
- **Ground truth**: LiDAR-inertial odometry

### Benchmark Script

```bash
# Run all sequences with line search:
./run_m3ed_benchmark.sh

# Multiple trials:
./run_m3ed_benchmark.sh 3
```

### Evaluation Metric

- **ATE RMSE** (Absolute Trajectory Error, Root Mean Square Error)
- SE3 alignment with ground truth (no scale correction — stereo provides metric scale)
- Computed via the `evo` toolkit

### A/B Comparison

```bash
# Compare baseline vs line search on a single sequence:
./compare_line_search.sh data.h5 gt.txt --eval eiv
```

Produces side-by-side ATE, weight statistics, trajectory plots.

---

## Appendix A: Key Tensor Shapes

| Tensor | Shape | Description |
|--------|-------|-------------|
| Event voxel | `(1, 5, H, W)` | Input to encoder |
| fmap | `(1, 128, H/4, W/4)` | Matching features |
| gmap | `(1, M, 128, 3, 3)` | Patch templates |
| imap | `(1, M, 384, 1, 1)` | Context features |
| patches | `(1, M, 3, 3, 3)` | Coordinates + depth |
| coords | `(1, E, 2, 3, 3)` | Reprojected locations |
| corr (per level) | `(1, E, 7, 7, 3, 3)` | Correlation grid |
| corr (flattened) | `(1, E, 882)` | GRU input |
| delta | `(1, E, 2)` | Flow correction |
| weight | `(1, E, 2)` | Confidence |
| target | `(1, E, 2)` | Final measurement |
| B (Hessian) | `(6N, 6N)` | Pose-pose block |
| E (coupling) | `(6N, M)` | Pose-depth block |
| C (depth) | `(M,)` | Depth diagonal |
| extrinsic | `(7,)` | Stereo baseline |

## Appendix B: Correlation Kernel Detail

### Per-Thread Computation

```
Thread ID → (batch, edge, x_offset, y_offset, patch_u, patch_v)

1. Load patch template value:
   f1 = gmap[batch, kk[edge], :, patch_u, patch_v]     → (128,)

2. Compute target location:
   x_target = coords[edge, 0, patch_u, patch_v] + x_offset
   y_target = coords[edge, 1, patch_u, patch_v] + y_offset

3. Bilinear sample target feature:
   f2 = bilinear(fmap[batch, jj[edge]], x_target, y_target)  → (128,)

4. Dot product:
   corr[batch, edge, x_off, y_off, patch_u, patch_v] = f1 . f2
```

### Bilinear Interpolation (Post-Kernel)

```
Raw kernel output: (B, E, 8, 8, P, P)     — integer grid + 1
After bilinear:    (B, E, 7, 7, P, P)     — sub-pixel accuracy
After permute:     (B, E, 7, 7, P, P)     — x_off, y_off, P_h, P_w
```

The permute swaps x and y offset dimensions to match the convention where dim 2 = x_offset, dim 3 = y_offset.

## Appendix C: Export Instructions

This document is written in Markdown and can be exported to multiple formats:

```bash
# To PDF (via pandoc + LaTeX):
pandoc presentation.md -o presentation.pdf --pdf-engine=xelatex

# To PPTX (PowerPoint):
pandoc presentation.md -o presentation.pptx

# To HTML:
pandoc presentation.md -o presentation.html --standalone --toc

# To HTML slides (reveal.js):
pandoc presentation.md -o slides.html -t revealjs --standalone

# To LaTeX:
pandoc presentation.md -o presentation.tex
```

Alternatively, use **Marp** for slide-based presentation:
```bash
# Install: npm install -g @marp-team/marp-cli
marp presentation.md --pdf
marp presentation.md --pptx
```
