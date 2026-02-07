# Plan: Efficient 1D Horizontal Correlation Kernel for Stereo Line Search

## Problem

Current stereo line search computes a full 7x7 (49 values) 2D correlation per pyramid level,
then masks 42 of them to zero — keeping only the 7 horizontal center-row values. This is
wasteful: 86% of CUDA work is discarded.

## Constraint: GRU Input Size

The GRU's first linear layer is `nn.Linear(2 * 49 * p * p, dim)` = `nn.Linear(882, 384)`
(net.py:45). This is a **trained weight matrix** — we cannot change the input size without
retraining. Both mono and stereo use the same `self.network.update()`.

Therefore:
- **With radius=3**: Output 7 horizontal values, pad into 7x7 with zeros → identical to
  current masking, but 4x fewer CUDA thread launches (16 vs 64 per patch pixel per level).
- **With radius>3**: Would produce >7 values that don't fit in the 7x7 grid → requires
  GRU architecture change + retraining. (Future work.)

## Implementation Plan

### Step 1: CUDA Kernel (`correlation_kernel.cu`)

Add `corr_forward_kernel_1d`:
- Iterates over `B * M * H * W * Dx * Dy` threads where Dx=2R+2, **Dy=2** (not D*D)
- Dy=2 provides two vertical samples (floor(y) and floor(y)+1) for bilinear interpolation
- Horizontal search: `j1 = floor(x) + (jj - R)` for jj=0..Dx-1
- Vertical: `i1 = floor(y) + ii` for ii=0,1
- Same dot-product inner loop as existing kernel
- Output tensor shape: `[B, M, 2, Dx, H, W]` (vs `[B, M, D, D, H, W]` for 2D)

Add `corr_cuda_forward_1d` (C++ wrapper):
- Allocates `[B, M, 2, Dx, H, W]` output tensor
- Launches kernel with `B*M*H*W*Dx*2` threads
- Bilinear interpolation:
  ```
  out = (1-dx)(1-dy) * corr[:,:, 0, 0:-1] + (dx)(1-dy) * corr[:,:, 0, 1:]
      + (1-dx)(dy)   * corr[:,:, 1, 0:-1] + (dx)(dy)   * corr[:,:, 1, 1:]
  ```
- Returns `[B, M, 2R+1, H, W]` (the x-offsets with bilinear sub-pixel precision)

Add `corr_backward_kernel_1d` + `corr_cuda_backward_1d`:
- Same thread structure as forward (B*M*H*W*Dx*Dy)
- Gradient backprop through bilinear, then atomicAdd to fmap grads
- Needed for correctness even though DEIO inference doesn't backprop through correlation

### Step 2: C++ Bindings (`correlation.cpp`)

- Add forward declarations for `corr_cuda_forward_1d` and `corr_cuda_backward_1d`
- Add wrapper functions `corr_forward_1d` and `corr_backward_1d`
- Register in `PYBIND11_MODULE`: `m.def("forward_1d", ...)` and `m.def("backward_1d", ...)`

### Step 3: Python Interface (`correlation.py`)

Add `CorrLayer1D(torch.autograd.Function)`:
- forward: calls `cuda_corr.forward_1d(fmap1, fmap2, coords, ii, jj, radius)`
- backward: calls `cuda_corr.backward_1d(...)`

Add `corr_1d(fmap1, fmap2, coords, ii, jj, radius=3, dropout=1)`:
- Convenience function mirroring existing `corr()`
- Returns shape `[B, M, 2R+1, H, W]`

### Step 4: Package Export (`altcorr/__init__.py`)

- Export `corr_1d` alongside existing `corr` and `patchify`

### Step 5: DEIO Integration (`deio.py`)

Replace the mask approach in `corr_s()`:
```python
def corr_s(self, coords, indicies=None):
    ii, jj = indicies if indicies is not None else (self.pg.kk, self.pg.jj)
    ii1 = ii % (self.M * self.pmem)
    jj1 = jj % (self.mem)

    if getattr(self.cfg, 'STEREO_LINE_SEARCH', False):
        # Efficient 1D horizontal correlation — no wasted computation
        corr1_1d = altcorr.corr_1d(self.gmap, self.pyramid_s[0], coords / 1, ii1, jj1, 3)
        corr2_1d = altcorr.corr_1d(self.gmap, self.pyramid_s[1], coords / 4, ii1, jj1, 3)
        # corr1_1d shape: [B, edges, 7, 3, 3]  (x_offsets only)

        # Pad into [B, edges, 7, 7, 3, 3] for GRU compatibility (center y-row)
        R = 3
        D = 2*R + 1  # = 7
        B_sz = corr1_1d.shape[0]
        E = corr1_1d.shape[1]
        H, W = corr1_1d.shape[3], corr1_1d.shape[4]

        corr1 = torch.zeros(B_sz, E, D, D, H, W, device=corr1_1d.device, dtype=corr1_1d.dtype)
        corr1[:, :, :, R, :, :] = corr1_1d  # center y-row
        corr2 = torch.zeros(B_sz, E, D, D, H, W, device=corr2_1d.device, dtype=corr2_1d.dtype)
        corr2[:, :, :, R, :, :] = corr2_1d
    else:
        corr1 = altcorr.corr(self.gmap, self.pyramid_s[0], coords / 1, ii1, jj1, 3)
        corr2 = altcorr.corr(self.gmap, self.pyramid_s[1], coords / 4, ii1, jj1, 3)

    return torch.stack([corr1, corr2], -1).view(1, len(ii), -1)
```

### Step 6: DVIO Integration (`dvio.py`)

Same changes as deio.py — identical `corr_s()` pattern.

### Step 7: Rebuild

```bash
pip install -e .
```

No changes to setup.py needed — same source files.

## Performance Analysis

| | 2D (current mask) | 1D kernel |
|---|---|---|
| CUDA threads per corr | B*M*H*W*64 | B*M*H*W*16 |
| Ratio | 1.0× | **0.25×** (4× fewer) |
| Output tensor alloc | B*M*8*8*H*W | B*M*2*8*H*W |
| Memory ratio | 1.0× | **0.25×** |
| Result | identical | identical |

## Files Modified

1. `src/dpvo/altcorr/correlation_kernel.cu` — new 1D kernel + wrapper
2. `src/dpvo/altcorr/correlation.cpp` — new bindings
3. `src/dpvo/altcorr/correlation.py` — new CorrLayer1D + corr_1d
4. `src/dpvo/altcorr/__init__.py` — export corr_1d
5. `src/dpvo/deio.py` — use corr_1d in corr_s()
6. `src/dpvo/dvio.py` — use corr_1d in corr_s()

## Future: Option B (Wider Search, Requires Retraining)

To get 15-pixel search (radius=7), would need:
- Separate stereo GRU with `nn.Linear(2 * 15 * 9, 384)` = `nn.Linear(270, 384)`
- Or a variable-size input adapter layer
- Fine-tuning on stereo data
- This is NOT included in this PR — noted as future work
