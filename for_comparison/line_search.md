# Stereo Epipolar Line Search

## Summary

A toggleable feature (`STEREO_LINE_SEARCH`) that constrains the stereo correlation search from 2D (7x7 grid) to 1D (horizontal epipolar line only). For rectified stereo pairs, the true correspondence lies on the same scanline, making the vertical search dimension pure noise.

## Motivation

In the baseline system, `corr_s()` computes a full 2D 7x7 correlation between left-camera anchor patches and the right-camera feature pyramid. After rectification, stereo correspondence is constrained to the horizontal epipolar line (same y-coordinate). The 6 off-epipolar rows (out of 7 total) in the correlation grid contribute noise rather than signal, which:

1. Dilutes the GRU's input — the `nn.Linear(882, 384)` layer must learn to ignore 378 noisy values
2. Can produce nonzero y-deltas that corrupt the stereo target
3. Adds a noisy y-residual to the BA Hessian, degrading the optimization

## What Changed

### Files Modified

| File | Location | Change |
|------|----------|--------|
| `src/dpvo/config.py:54` | Config definition | Added `STEREO_LINE_SEARCH = False` toggle |
| `src/dpvo/deio.py:424-431` | `corr_s()` method | Mask correlation to center y-row |
| `src/dpvo/deio.py:1000-1005` | `update()` method | Zero y-weight, fix y-target |
| `src/dpvo/deio.py:1016-1025` | Weight diagnostics | Report x-only stats when enabled |
| `src/dpvo/dvio.py:336-343` | `corr_s()` method | Same mask as deio.py |
| `src/dpvo/dvio.py:894-899` | `update()` method | Same y-suppression as deio.py |
| `src/dpvo/dvio.py:910-919` | Weight diagnostics | Same reporting change |

### 1. Correlation Masking (`corr_s`)

In both `deio.py` and `dvio.py`, after `altcorr.corr()` computes the full 2D correlation volume:

```python
if getattr(self.cfg, 'STEREO_LINE_SEARCH', False):
    # After altcorr permute: shape is (B, edges, x_off, y_off, P_h, P_w)
    # Keep only center y-row (epipolar line), zero out all other y-offsets
    center_y = corr1.shape[3] // 2  # = 3 for radius=3
    mask = torch.zeros_like(corr1)
    mask[:, :, :, center_y, :, :] = 1.0
    corr1 = corr1 * mask
    corr2 = corr2 * mask
```

This zeros out 42 of 49 correlation values per patch (at each scale), leaving only the 7 horizontal offsets on the epipolar line.

### 2. Y-Weight and Y-Target Suppression (`update`)

After the GRU produces `delta_s` and `weight_s`:

```python
if getattr(self.cfg, 'STEREO_LINE_SEARCH', False):
    # Keep reprojected y-coord (no delta correction in y)
    target_s[..., 1] = coords_s[..., self.P // 2, self.P // 2, 1]
    # Zero y-weight so BA ignores y-residual entirely
    weight_s[..., 1] = 0.0
```

- `target_s[..., 1]` is reset to the reprojected y-coordinate (ignoring GRU's y-delta)
- `weight_s[..., 1] = 0` makes the BA kernel's y-row a no-op

### 3. No CUDA Kernel Changes Needed

The BA kernel (`ba_cuda.cu:535-594`) processes stereo x and y independently:

```cuda
for (int row=0; row<2; row++) {
    // row 0: x-disparity, w = mask_s * weight_s[n][0]
    // row 1: y-residual,  w = mask_s * weight_s[n][1]  ← zero when line search on
    ...
    atomicAdd(&B[...], w * Jis[i] * Jis[j]);  // w=0 → no contribution
}
```

When `weight_s[n][1] = 0`, all Hessian/gradient contributions from the y-row vanish.

## How to Use

### Enable via config override

```bash
# DVIO (RGB+IMU):
python eval/evaluate_m3ed_i.py data.h5 --gt gt.txt --opts STEREO_LINE_SEARCH True

# DEIO (Event+IMU):
python eval/evaluate_m3ed_eiv.py data.h5 --gt gt.txt --opts STEREO_LINE_SEARCH True
```

### A/B Comparison Script

```bash
# DVIO:
./compare_line_search.sh data.h5 gt.txt --eval i

# DEIO:
./compare_line_search.sh data.h5 gt.txt --eval eiv

# With custom config and extra args:
./compare_line_search.sh data.h5 gt.txt --eval i config/default.yaml --stride 2
```

The script runs both modes on the same data, saves trajectories/plots/logs to a timestamped directory, and prints a side-by-side ATE comparison.

## Data Flow

```
                    Baseline (2D)                    Line Search (1D)
                    =============                    ================

corr_s():
  altcorr.corr()    (B, M, 7, 7, P, P)              (B, M, 7, 7, P, P)
                     49 values per patch              49 values per patch
  mask               [no change]                      zero rows != center_y
                                                      → 7 nonzero, 42 zero
  stack+reshape      (1, M, 882)                      (1, M, 882)

GRU input:
  nn.Linear(882→384) all 882 active                   504 active, 378 zero
  output             delta_s(B,M,2), weight_s(B,M,2)  same shape

update():
  target_s           coords_s + delta_s (x,y)         x: coords_s + delta_s
                                                       y: coords_s (no delta)
  weight_s           (wx, wy) from GRU                 (wx, 0.0)

BA kernel:
  x-row              w = mask * wx → Hessian/grad      same
  y-row              w = mask * wy → Hessian/grad      w = 0 → no contribution
```

## Expected Behavior

### When Line Search Should Help
- Well-rectified stereo (epipolar error < 0.5px)
- Scenes with horizontal repetitive texture
- With IMU (IMU already constrains vertical, y-residual is redundant noise)

### When Baseline Might Be Better
- Poorly rectified images (residual vertical epipolar error > 1px)
- Very sparse edge count (need every measurement)
- If the GRU has learned to use y-correlation as an implicit confidence signal

## Diagnostics

Every 10 frames, weight statistics are printed:

```
# Baseline:
[Weights n=50] Mono: mean=0.234, max=0.891 | Stereo: mean=0.156, max=0.743 | Self-edges: 12

# Line Search:
[Weights n=50] Mono: mean=0.234, max=0.891 | Stereo: mean=0.189, max=0.812 | Self-edges: 12 [LINE_SEARCH]
```

With line search, "Stereo" reports only the x-component mean/max. A higher stereo mean weight compared to baseline suggests the GRU is more confident (good sign).

## Related Bug Fixes (Same Session)

These bugs in `dvio.py` were fixed alongside the line search implementation:

- **Bug 9**: `init_pose_sigma` translation was [0.0001, 0.0001, 0.0001], too tight → changed to [0.001, 0.001, 0.001]
- **Bug 10**: Missing velocity priors in `set_prior()` → added `PriorFactorVector(V(i), ...)`
- **Bug 11**: `init_bias_sigma` too loose at [5.0, ...] → changed to [0.5, 0.5, 0.5, 0.05, 0.05, 0.05]
- **Bug 12**: DBA iterations was `range(2)` → changed to `range(5)` to match deio.py

See `memory/bugs_fixed.md` for the full list of bugs found and fixed.
