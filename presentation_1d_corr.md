# Stereo Epipolar Line Search: Three-Mode Correlation Architecture

## From 2D Grid Search to Efficient 1D Horizontal Correlation

---

## 1. Motivation & Problem Statement

### The Stereo Geometry Constraint

In a rectified stereo camera system, the epipolar geometry reduces to a simple rule:

> **Corresponding points between left and right cameras lie on the same horizontal scanline.**

This means that for stereo matching, the vertical search dimension is theoretically unnecessary — it introduces noise without contributing useful information.

### The Original System: Full 2D Correlation

The baseline system (S-DEIO / S-DVIO) performs stereo matching using a **7x7 2D correlation grid** per patch pixel, per pyramid level. This searches in all directions equally:

```
   Search grid (radius=3, 7x7):

   . . . . . . .       <- y_offset = -3
   . . . . . . .       <- y_offset = -2
   . . . . . . .       <- y_offset = -1
   . . . X . . .       <- y_offset =  0  (epipolar line)
   . . . . . . .       <- y_offset = +1
   . . . . . . .       <- y_offset = +2
   . . . . . . .       <- y_offset = +3

   Each '.' = one correlation computation (dot product over 128-dim feature vector)
   Total: 49 dot products per patch pixel per pyramid level
```

**For stereo, only the center row matters.** The other 42 values (6 rows x 7 columns) are noise.

### The Question That Led to This Work

> "We are performing the search in a 7x7 manner but masking all areas except the relevant
> horizontal line. Instead of this, why not search directly along that line without
> computing the full 2D correlations?"

This led to the design and implementation of a **three-mode stereo correlation architecture**.

---

## 2. The Three Modes

### Overview

| Config Value | Mode Name | Description | CUDA Kernel | Computation |
|---|---|---|---|---|
| `"off"` | **2D Full** | Standard 7x7 correlation, no constraint | `corr_forward_kernel` | 49 dot products |
| `"mask"` | **2D Masked** | Full 7x7 computed, then masked to center row | `corr_forward_kernel` + Python mask | 49 dot products + mask |
| `"1d"` | **1D Efficient** | New kernel, only computes horizontal strip | `corr_forward_kernel_1d` | **16 dot products** |

Configuration via YAML or command line:
```yaml
STEREO_LINE_SEARCH: "off"    # or "mask" or "1d"
```
```bash
python eval/evaluate_m3ed_eiv.py data.h5 --opts STEREO_LINE_SEARCH mask
python eval/evaluate_m3ed_eiv.py data.h5 --opts STEREO_LINE_SEARCH 1d
```

---

## 3. Mode 1: "off" — Full 2D Correlation (Baseline)

### Behavior

The stereo correlation is computed identically to the monocular correlation. The CUDA kernel
`corr_forward_kernel` searches a (2R+1) x (2R+1) = 7x7 grid around the predicted correspondence point.

### Data Flow

```
coords_s = reproject_s()         # project patches from left to right camera
    |
    v
corr1 = altcorr.corr(gmap, pyramid_s[0], coords/1, ...)   # 1/8 scale, radius=3
corr2 = altcorr.corr(gmap, pyramid_s[1], coords/4, ...)   # 1/16 scale, radius=3
    |                                                        shape: [B, E, 7, 7, 3, 3]
    v
stack + flatten → [1, E, 882]   # fed to GRU
```

### Output Shape Breakdown

```
Per pyramid level:  [B, E, 7, 7, 3, 3]
                         |  |  |  |  |  |
                         |  |  |  |  |  +-- patch width (P=3)
                         |  |  |  |  +----- patch height (P=3)
                         |  |  |  +-------- y-offsets (7 = 2*3+1)
                         |  |  +----------- x-offsets (7 = 2*3+1)
                         |  +-------------- edges (patch-frame correspondences)
                         +----------------- batch

After stack([corr1, corr2], dim=-1):  [B, E, 7, 7, 3, 3, 2]
After .view(1, E, -1):               [1, E, 882]
                                            └── 7 * 7 * 3 * 3 * 2 = 882
```

### When to Use

- Default mode; no epipolar constraint applied
- Use when cameras are **not** rectified or extrinsics are uncertain

---

## 4. Mode 2: "mask" — 2D Correlation with Epipolar Masking

### Motivation

Apply the epipolar constraint without any CUDA kernel changes. This was the first implementation
approach — simple, safe, zero risk of breaking existing code.

### How It Works

1. Compute the **full 2D 7x7** correlation (same kernel as "off" mode)
2. Create a zero-mask tensor with 1.0 only at the center y-row
3. Element-wise multiply to zero all off-epipolar correlations

### Implementation (deio.py / dvio.py — `corr_s()`)

```python
elif ls_mode == 'mask':
    corr1 = altcorr.corr(self.gmap, self.pyramid_s[0], coords / 1, ii1, jj1, 3)
    corr2 = altcorr.corr(self.gmap, self.pyramid_s[1], coords / 4, ii1, jj1, 3)

    # Shape: (B, edges, x_off, y_off, P_h, P_w)
    center_y = corr1.shape[3] // 2     # = 3 for 7-wide grid
    mask = torch.zeros_like(corr1)
    mask[:, :, :, center_y, :, :] = 1.0
    corr1 = corr1 * mask
    corr2 = corr2 * mask
```

### Visual Representation

```
   Before masking (full 7x7):        After masking (center row only):

   c c c c c c c                     0 0 0 0 0 0 0
   c c c c c c c                     0 0 0 0 0 0 0
   c c c c c c c                     0 0 0 0 0 0 0
   c c c X c c c        -->          c c c X c c c     <- only this row survives
   c c c c c c c                     0 0 0 0 0 0 0
   c c c c c c c                     0 0 0 0 0 0 0
   c c c c c c c                     0 0 0 0 0 0 0

   49 values computed                 49 values computed, 42 zeroed
   49 dot products on GPU             49 dot products on GPU (wasted!)
```

### GRU Input

After masking, the 882-element vector has this structure:

```
[1, E, 882] where:

  Per level, per patch pixel (49 values):
    [ 0, 0, 0, 0, 0, 0, 0,     <- y=-3 (zeroed)
      0, 0, 0, 0, 0, 0, 0,     <- y=-2 (zeroed)
      0, 0, 0, 0, 0, 0, 0,     <- y=-1 (zeroed)
      c, c, c, C, c, c, c,     <- y= 0 (KEPT — epipolar line)
      0, 0, 0, 0, 0, 0, 0,     <- y=+1 (zeroed)
      0, 0, 0, 0, 0, 0, 0,     <- y=+2 (zeroed)
      0, 0, 0, 0, 0, 0, 0 ]    <- y=+3 (zeroed)

  42/49 = 85.7% of values are zero per level per patch pixel
```

### Pros & Cons

| Pros | Cons |
|---|---|
| No CUDA changes needed | Wastes 85.7% of GPU correlation work |
| Drop-in, fully tested | Allocates full 7x7 tensor then discards most |
| Same kernel, guaranteed correctness | Extra Python-side mask operation |

### When to Use

- When you want epipolar constraint without rebuilding CUDA extensions
- For validation / comparison against the 1D kernel

---

## 5. Mode 3: "1d" — Efficient 1D CUDA Kernel

### Core Idea

Instead of computing a 7x7 grid and masking, **only compute the values we actually need**:
- Horizontal: full search range (2R+2 integer offsets for bilinear -> 2R+1 sub-pixel values)
- Vertical: only 2 samples (floor(y) and floor(y)+1) — the minimum needed for bilinear interpolation

### Visual Comparison

```
   2D kernel (corr_forward_kernel):        1D kernel (corr_forward_kernel_1d):

   . . . . . . . .                         . . . . . . . .     <- row 0: floor(y)
   . . . . . . . .                         . . . . . . . .     <- row 1: floor(y)+1
   . . . . . . . .
   . . . . . . . .    (8x8 = 64)           (2x8 = 16 samples)
   . . . . . . . .
   . . . . . . . .                          After bilinear:
   . . . . . . . .                          c c c X c c c       <- 7 sub-pixel values
   . . . . . . . .
                                            4x fewer CUDA threads
   After bilinear:                          4x less memory
   c c c c c c c
   c c c c c c c
   c c c c c c c
   c c c X c c c      (7x7 = 49 values)
   c c c c c c c
   c c c c c c c
   c c c c c c c
```

---

## 6. CUDA Kernel Design — Deep Dive

### 6.1 Original 2D Kernel: `corr_forward_kernel`

**File:** `src/dpvo/altcorr/correlation_kernel.cu:194`

```cuda
template <typename scalar_t>
__global__ void corr_forward_kernel(int R, ...)
{
    const int D = 2*R + 2;    // diameter = 8 (for R=3)

    int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (n < B * M * H * W * D * D) {     // <-- D*D = 64 iterations
        const int jj = n % D; n /= D;    // horizontal index: 0..7
        const int ii = n % D; n /= D;    // vertical index:   0..7

        // Search position = predicted coord + offset
        const int i1 = floor(y) + (ii - R);   // vertical:   floor(y)-3 to floor(y)+4
        const int j1 = floor(x) + (jj - R);   // horizontal: floor(x)-3 to floor(x)+4

        // Dot product of 128-dim feature vectors
        scalar_t s = 0;
        for (int i=0; i<C; i+=8) {
            f1[8] = fmap1[...][i0][j0];   // source patch pixel
            f2[8] = fmap2[...][i1][j1];   // search position
            s += dot(f1, f2);
        }
        corr[n][m][ii][jj][i0][j0] = s;
    }
}
```

**Thread count:** `B * M * H * W * 64` (for R=3)
**Output tensor:** `[B, M, 8, 8, H, W]`

### 6.2 New 1D Kernel: `corr_forward_kernel_1d`

**File:** `src/dpvo/altcorr/correlation_kernel.cu:82`

```cuda
template <typename scalar_t>
__global__ void corr_forward_kernel_1d(int R, ...)
{
    const int Dx = 2*R + 2;   // horizontal diameter = 8
    const int Dy = 2;          // vertical: JUST 2 rows (for bilinear)

    int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (n < B * M * H * W * Dx * Dy) {     // <-- Dx*Dy = 16 (not 64!)
        const int jj = n % Dx; n /= Dx;    // horizontal index: 0..7
        const int ii = n % Dy; n /= Dy;    // vertical index:   0 or 1

        // Vertical: only floor(y) and floor(y)+1 (bilinear neighbors)
        const int i1 = floor(y) + ii;              // just 2 rows
        // Horizontal: full search range
        const int j1 = floor(x) + (jj - R);        // floor(x)-3 to floor(x)+4

        // Same dot product as 2D kernel
        scalar_t s = 0;
        for (int i=0; i<C; i+=8) {
            f1[8] = fmap1[...][i0][j0];
            f2[8] = fmap2[...][i1][j1];
            s += dot(f1, f2);
        }
        corr[n][m][ii][jj][i0][j0] = s;
    }
}
```

**Thread count:** `B * M * H * W * 16` (for R=3) -- **4x reduction**
**Output tensor:** `[B, M, 2, 8, H, W]` -- **4x smaller**

### 6.3 Key Difference: Thread Decomposition

```
2D kernel thread index decomposition (innermost → outermost):
    n → jj (0..D-1) → ii (0..D-1) → j0 → i0 → m → batch
    Total: B * M * H * W * D * D

1D kernel thread index decomposition:
    n → jj (0..Dx-1) → ii (0..Dy-1) → j0 → i0 → m → batch
                              ^
                        Only 0 or 1!
    Total: B * M * H * W * Dx * Dy = B * M * H * W * 8 * 2
```

### 6.4 Vertical Offset Comparison

| | 2D Kernel | 1D Kernel |
|---|---|---|
| Vertical offsets | `floor(y) + (ii - R)` for ii=0..7 | `floor(y) + ii` for ii=0,1 |
| Vertical positions | floor(y)-3, -2, -1, **0, +1**, +2, +3, +4 | **floor(y), floor(y)+1** |
| Purpose | Full 2D search | Minimum for bilinear interpolation |

---

## 7. Bilinear Interpolation — How the C++ Wrapper Differs

### 7.1 The Need for Bilinear Interpolation

Predicted coordinates (x, y) are floating-point, but the correlation kernel samples at integer positions. Bilinear interpolation combines 4 neighboring integer samples to get a sub-pixel correlation value.

For coordinates with sub-pixel offsets `dx = x - floor(x)` and `dy = y - floor(y)`:

```
value = (1-dx)(1-dy) * corr[floor_y, floor_x]
      + (dx)(1-dy)   * corr[floor_y, floor_x+1]
      + (1-dx)(dy)   * corr[floor_y+1, floor_x]
      + (dx)(dy)     * corr[floor_y+1, floor_x+1]
```

### 7.2 Bilinear in 2D Wrapper: `corr_cuda_forward`

**Input:** `[B, M, 8, 8, H, W]` (D=8 integer offsets in both axes)
**Output:** `[B, M, 7, 7, H, W]` (2R+1=7 sub-pixel values in both axes)

```cpp
// 4-corner bilinear over both axes
out  = (1-dx)(1-dy) * corr[:,:, 0:7, 0:7, :, :]
     + (dx)(1-dy)   * corr[:,:, 0:7, 1:8, :, :]
     + (1-dx)(dy)   * corr[:,:, 1:8, 0:7, :, :]
     + (dx)(dy)     * corr[:,:, 1:8, 1:8, :, :]

return out.permute({0,1,3,2,4,5})   // → [B, M, x_off, y_off, H, W]
```

### 7.3 Bilinear in 1D Wrapper: `corr_cuda_forward_1d`

**Input:** `[B, M, 2, 8, H, W]` (Dy=2 vertical, Dx=8 horizontal)
**Output:** `[B, M, 7, H, W]` (2R+1=7 horizontal sub-pixel values)

```cpp
// Same 4-corner bilinear, but vertical dim collapses (2 → 1):
out  = (1-dx)(1-dy) * corr[:,:, 0:1, 0:7, :, :]
     + (dx)(1-dy)   * corr[:,:, 0:1, 1:8, :, :]
     + (1-dx)(dy)   * corr[:,:, 1:2, 0:7, :, :]
     + (dx)(dy)     * corr[:,:, 1:2, 1:8, :, :]

// out shape: [B, M, 1, 7, H, W]
return out.squeeze(2)   // → [B, M, 7, H, W]
```

The vertical bilinear interpolation uses only 2 samples (Slice(0,1) and Slice(1,2)) which
collapse to a single row. This is **mathematically exact** — the same bilinear formula, just
applied to only the 2 rows we need instead of 8.

---

## 8. The GRU Compatibility Constraint

### The Problem

The GRU's correlation processing layer is a **trained weight matrix** with fixed input size:

```python
# net.py — Update class
self.corr = nn.Sequential(
    nn.Linear(2 * 49 * p * p, dim),    # input: 882, output: 384
    nn.ReLU(inplace=True),
    nn.Linear(dim, dim),               # 384 → 384
    nn.LayerNorm(dim, eps=1e-3),
    nn.ReLU(inplace=True),
    nn.Linear(dim, dim),               # 384 → 384
)
```

**Input size = `2 * 49 * 3 * 3 = 882`** — this is hard-coded in the trained weights.

```
882 = 2 (pyramid levels) × 49 (7×7 search grid) × 9 (3×3 patch)
```

The **same** `self.network.update()` is used for both mono and stereo GRU passes.
We cannot change the input size without retraining.

### The Solution: Zero-Padded Embedding

The 1D kernel returns `[B, E, 7, 3, 3]` per level — only 7 horizontal values per patch pixel.
We embed these into the expected `[B, E, 7, 7, 3, 3]` shape by placing them in the **center y-row** and filling the rest with zeros:

```python
if ls_mode == '1d':
    R = 3
    corr1_1d = altcorr.corr_1d(...)    # [B, E, 7, 3, 3]
    corr2_1d = altcorr.corr_1d(...)    # [B, E, 7, 3, 3]

    D = 2 * R + 1   # = 7
    pad_shape = [B, E, D, D, 3, 3]
    corr1 = torch.zeros(pad_shape, ...)
    corr2 = torch.zeros(pad_shape, ...)
    corr1[:, :, :, R, :, :] = corr1_1d    # insert at center y-row (index 3)
    corr2[:, :, :, R, :, :] = corr2_1d
```

After stacking and flattening, the GRU receives exactly 882 values — identical to the mask mode:

```
Padded structure (per level, per patch pixel):

  [ 0, 0, 0, 0, 0, 0, 0 ]    <- y=-3 (zero)
  [ 0, 0, 0, 0, 0, 0, 0 ]    <- y=-2 (zero)
  [ 0, 0, 0, 0, 0, 0, 0 ]    <- y=-1 (zero)
  [ c, c, c, C, c, c, c ]    <- y= 0 (from 1D kernel)
  [ 0, 0, 0, 0, 0, 0, 0 ]    <- y=+1 (zero)
  [ 0, 0, 0, 0, 0, 0, 0 ]    <- y=+2 (zero)
  [ 0, 0, 0, 0, 0, 0, 0 ]    <- y=+3 (zero)
```

This is **bit-for-bit identical** to the mask mode output, so the GRU produces exactly the same result.

---

## 9. The Weight & Target Suppression (Shared by mask and 1d)

Both line search modes (`mask` and `1d`) share the same post-GRU logic in the `update()` method:

```python
ls_mode = self._get_line_search_mode()
if ls_mode in ('mask', '1d'):
    # Don't apply GRU's y-delta to stereo target
    target_s[..., 1] = coords_s[..., self.P // 2, self.P // 2, 1]
    # Zero y-weight so BA ignores y-residual entirely
    weight_s[..., 1] = 0.0
```

### Why Both Are Needed

| Suppression | What it does | Why necessary |
|---|---|---|
| `target_s[...,1] = reprojected_y` | Prevents GRU from shifting target vertically | GRU might predict nonzero y-delta from zeros |
| `weight_s[...,1] = 0.0` | Tells BA to ignore y-residual completely | Even small y-residuals could bias pose estimate |

### Effect on Bundle Adjustment

In the CUDA BA kernel, each residual row is weighted:
```cuda
// ba_cuda.cu — simplified
for (int row = 0; row < 2; row++) {
    w = weight_s[n][row];    // row=0: x-weight, row=1: y-weight
    // When w=0, all Hessian/gradient contributions from this row vanish
    atomicAdd(&H[...], w * J[i] * J[j]);
    atomicAdd(&g[...], w * J[i] * r);
}
```

Setting `weight_s[...,1] = 0` makes the y-row a complete no-op in BA — no CUDA BA kernel changes needed.

---

## 10. Backward Pass (Gradient Computation)

### 10.1 Why a Backward Kernel Exists

Although DEIO/DVIO inference does not backpropagate through the correlation (weights are frozen), the backward kernel is implemented for:
- Completeness and correctness of the autograd graph
- Potential future use in fine-tuning with 1D correlation

### 10.2 Backward Kernel Design: `corr_backward_kernel_1d`

```cuda
template <typename scalar_t>
__global__ void corr_backward_kernel_1d(int R, ...)
{
    const int Dx = 2*R + 2;
    const int Dy = 2;

    if (n < B * M * H * W * Dx * Dy) {
        // Same index decomposition as forward
        const int i1 = floor(y) + ii;       // just 2 rows
        const int j1 = floor(x) + (jj - R); // full horizontal

        const scalar_t g = corr_grad[n][m][ii][jj][i0][j0];

        // Distribute gradient to both feature maps
        atomicAdd(&fmap1_grad[...][i0][j0], g * fmap2[...][i1][j1]);
        atomicAdd(&fmap2_grad[...][i1][j1], g * fmap1[...][i0][j0]);
    }
}
```

### 10.3 Backward Bilinear (C++ Wrapper)

The gradient flows backward through bilinear interpolation:

```
Input grad:  [B, M, 2R+1, H, W]   (from GRU backward)
    |
    v  unsqueeze → [B, M, 1, 2R+1, H, W]
    |
    v  distribute through 4 bilinear corners → [B, M, 2, Dx, H, W]
    |
    v  CUDA backward kernel → fmap1_grad, fmap2_grad
```

---

## 11. The Python Binding Stack

### Layer 1: CUDA Kernels (`correlation_kernel.cu`)
```
corr_forward_kernel_1d()   → raw CUDA computation
corr_backward_kernel_1d()  → raw CUDA gradient

corr_cuda_forward_1d()     → C++ wrapper: allocate tensors + bilinear
corr_cuda_backward_1d()    → C++ wrapper: reverse bilinear + launch kernel
```

### Layer 2: C++ Bindings (`correlation.cpp`)
```cpp
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward",      &corr_forward,      "CORR forward (2D)");
    m.def("backward",     &corr_backward,     "CORR backward (2D)");
    m.def("forward_1d",   &corr_forward_1d,   "CORR forward (1D horizontal)");
    m.def("backward_1d",  &corr_backward_1d,  "CORR backward (1D horizontal)");
    m.def("patchify_forward",  ...);
    m.def("patchify_backward", ...);
}
```

### Layer 3: PyTorch Autograd (`correlation.py`)
```python
class CorrLayer(torch.autograd.Function):     # existing 2D
    forward:  cuda_corr.forward(...)
    backward: cuda_corr.backward(...)

class CorrLayer1D(torch.autograd.Function):   # NEW 1D
    forward:  cuda_corr.forward_1d(...)
    backward: cuda_corr.backward_1d(...)

def corr(...)    → CorrLayer.apply(...)        # returns [B, M, 7, 7, H, W]
def corr_1d(...) → CorrLayer1D.apply(...)      # returns [B, M, 7, H, W]
```

### Layer 4: Package Export (`__init__.py`)
```python
from .correlation import corr, corr_1d, patchify
```

### Layer 5: Application Logic (`deio.py` / `dvio.py`)
```python
ls_mode = self._get_line_search_mode()

if ls_mode == '1d':
    corr1_1d = altcorr.corr_1d(...)     # efficient kernel
    # pad to [B, E, 7, 7, 3, 3]
elif ls_mode == 'mask':
    corr1 = altcorr.corr(...)           # full 2D kernel
    corr1 = corr1 * mask                # mask in Python
else:
    corr1 = altcorr.corr(...)           # full 2D, no constraint
```

---

## 12. Configuration & Backward Compatibility

### Config Definition (`config.py`)

```python
# Stereo line search mode for stereo correlation:
#   "off"  — full 2D correlation (default, no epipolar constraint)
#   "mask" — compute full 2D correlation then mask to horizontal center row
#   "1d"   — efficient 1D CUDA kernel, computes only the horizontal strip
_C.STEREO_LINE_SEARCH = "off"
```

### Mode Normalization Helper

Both `deio.py` and `dvio.py` include a helper that handles backward compatibility with the
old boolean config:

```python
def _get_line_search_mode(self):
    val = getattr(self.cfg, 'STEREO_LINE_SEARCH', 'off')
    if val is True or val == 'True':
        return 'mask'       # True → mask (backward compat)
    if val is False or val == 'False':
        return 'off'        # False → off (backward compat)
    return str(val).lower() # "off", "mask", or "1d"
```

| Old Config | New Equivalent |
|---|---|
| `STEREO_LINE_SEARCH: True` | `"mask"` |
| `STEREO_LINE_SEARCH: False` | `"off"` |

---

## 13. Performance Analysis

### CUDA Thread Count Comparison (per corr_s call, R=3)

Let `N = B * M * H * W` (batch x edges x patch_height x patch_width).

| Mode | Kernel threads | Ratio |
|---|---|---|
| `"off"` | N * 64 | 1.0x |
| `"mask"` | N * 64 + Python mask op | ~1.0x (+ overhead) |
| `"1d"` | N * **16** | **0.25x** |

### GPU Memory Comparison

| Mode | Kernel output tensor | Python tensors |
|---|---|---|
| `"off"` | `[B, M, 8, 8, H, W]` | — |
| `"mask"` | `[B, M, 8, 8, H, W]` | + mask tensor + masked output |
| `"1d"` | `[B, M, 2, 8, H, W]` | + zero-padded `[B, M, 7, 7, H, W]` |

The 1D kernel allocates a **4x smaller** intermediate tensor on GPU.

### Theoretical Speedup for Stereo Correlation

The stereo correlation (`corr_s`) is called once per update iteration. With R=3:

```
"off" / "mask":  49 dot products per patch pixel per level × 2 levels = 98 dot products
"1d":             7 dot products per patch pixel per level × 2 levels = 14 dot products
                  + 2 extra for vertical bilinear = 16 total

Computation reduction: 16/64 = 75% fewer CUDA operations
```

Note: the stereo correlation is one of several steps in the pipeline (reproject, corr, corr_s,
GRU x2, BA). The overall wall-clock speedup depends on what fraction of time is spent in
stereo correlation specifically.

### Result Equivalence

| Comparison | Match? |
|---|---|
| `"mask"` vs `"1d"` output to GRU | **Bit-for-bit identical** |
| `"mask"` vs `"1d"` GRU output (delta, weight) | **Identical** (same input) |
| `"mask"` vs `"1d"` BA result | **Identical** (same weights/targets) |
| `"mask"` vs `"1d"` trajectory | **Identical** (deterministic pipeline) |

---

## 14. Complete File Change Summary

| File | Changes |
|---|---|
| `src/dpvo/altcorr/correlation_kernel.cu` | +110 lines: `corr_forward_kernel_1d`, `corr_backward_kernel_1d`, `corr_cuda_forward_1d`, `corr_cuda_backward_1d` |
| `src/dpvo/altcorr/correlation.cpp` | +18 lines: forward declarations + wrappers + pybind11 for `forward_1d`/`backward_1d` |
| `src/dpvo/altcorr/correlation.py` | +35 lines: `CorrLayer1D` class + `corr_1d()` function |
| `src/dpvo/altcorr/__init__.py` | +1 import: `corr_1d` |
| `src/dpvo/config.py` | Changed `STEREO_LINE_SEARCH` from `False` (bool) to `"off"` (str enum) |
| `src/dpvo/deio.py` | Replaced `corr_s()` with 3-way branch + `_get_line_search_mode()` helper |
| `src/dpvo/dvio.py` | Same changes as `deio.py` |
| `run_m3ed_benchmark.sh` | `True` → `mask` |
| `compare_line_search.sh` | `True` → `mask`, `False` → `off` |

---

## 15. Diagram: Full Data Flow Comparison

### Mode "off" (2D Full)

```
patches (left) ──reproject_s()──> coords_s [B,E,2,3,3]
                                      |
gmap [B,N,128,3,3]                    |
pyramid_s[0] [B,F,128,H/8,W/8]       v
pyramid_s[1] [B,F,128,H/16,W/16]   altcorr.corr()  ← 2D CUDA kernel (D*D=64 threads)
                                      |
                                      v
                              corr1 [B,E,7,7,3,3]     ← full 2D, all 49 values
                              corr2 [B,E,7,7,3,3]
                                      |
                                      v
                              stack + flatten → [1,E,882]
                                      |
                                      v
                              GRU (Update.forward)
                                      |
                              ┌───────┴───────┐
                              v               v
                         delta_s [B,E,2]  weight_s [B,E,2]
                              |               |
                              v               v
                         target_s         weight_s
                              |               |
                              └───────┬───────┘
                                      v
                                 Bundle Adjustment
```

### Mode "mask" (2D + Mask)

```
                                      ...
                                      v
                              altcorr.corr()  ← same 2D CUDA kernel (64 threads)
                                      |
                                      v
                              corr1 [B,E,7,7,3,3]     ← full 2D
                                      |
                                      v
                              mask = zeros_like(corr1)
                              mask[:,:,:,3,:,:] = 1.0
                              corr1 = corr1 * mask     ← 42/49 values zeroed
                                      |
                                      v
                              stack + flatten → [1,E,882]  (85.7% zeros)
                                      |
                                      v
                              GRU (same network)
                                      |
                              ┌───────┴───────┐
                              v               v
                         delta_s          weight_s
                              |               |
                              v               v
                    target_s[...,1] = reprojected_y   ← suppress y-delta
                    weight_s[...,1] = 0.0             ← suppress y-weight
                              |               |
                              └───────┬───────┘
                                      v
                                 Bundle Adjustment (y-row is no-op)
```

### Mode "1d" (Efficient 1D Kernel)

```
                                      ...
                                      v
                              altcorr.corr_1d()  ← NEW 1D CUDA kernel (16 threads)
                                      |
                                      v
                              corr1_1d [B,E,7,3,3]     ← only horizontal values
                                      |
                                      v
                              corr1 = zeros [B,E,7,7,3,3]
                              corr1[:,:,:,3,:,:] = corr1_1d  ← embed in center row
                                      |
                                      v
                              stack + flatten → [1,E,882]  (identical to mask mode)
                                      |
                                      v
                              GRU (same network, same result)
                                      |
                              ┌───────┴───────┐
                              v               v
                         delta_s          weight_s
                              |               |
                              v               v
                    target_s[...,1] = reprojected_y   ← same suppression
                    weight_s[...,1] = 0.0
                              |               |
                              └───────┬───────┘
                                      v
                                 Bundle Adjustment (identical)
```

---

## 16. Future Work: Wider 1D Search

### The Limitation of Current Approach

With radius=3, both `mask` and `1d` modes search 7 horizontal pixels (offsets -3 to +3).
The 1D kernel architecture naturally supports larger radii (e.g., radius=7 → 15 pixels),
but the **GRU input size constraint** (882 = 2 x 49 x 9) prevents wider search without
retraining.

### What Would Be Needed for 15-Pixel Search

1. **Separate stereo GRU** with `nn.Linear(2 * 15 * 9, 384)` = `nn.Linear(270, 384)`
   instead of `nn.Linear(882, 384)`
2. **Fine-tuning** on stereo data to learn the new correlation layout
3. The 1D CUDA kernel already supports arbitrary radius — only the Python integration
   and network architecture need to change

### Potential Architecture

```python
# Hypothetical future network modification
class Update(nn.Module):
    def __init__(self, p, dim=DIM, stereo_search_width=None):
        ...
        if stereo_search_width:
            # Separate stereo correlation encoder
            self.corr_stereo = nn.Sequential(
                nn.Linear(2 * stereo_search_width * p * p, dim),
                ...
            )
        else:
            self.corr_stereo = self.corr   # share with mono
```

---

## Appendix A: Tensor Shape Reference

### Correlation Output Shapes

| Stage | "off" | "mask" | "1d" |
|---|---|---|---|
| CUDA kernel raw | `[B,M,8,8,H,W]` | `[B,M,8,8,H,W]` | `[B,M,2,8,H,W]` |
| After bilinear | `[B,M,7,7,H,W]` | `[B,M,7,7,H,W]` | `[B,M,7,H,W]` |
| After mask/pad | — | `[B,M,7,7,H,W]` | `[B,M,7,7,H,W]` |
| After stack+flat | `[1,E,882]` | `[1,E,882]` | `[1,E,882]` |

Where: B=1, M=edges, H=3, W=3 (patch size), E=total edges.

### GRU Input Decomposition (882 values)

```
882 = 7 (x_off) × 7 (y_off) × 3 (patch_h) × 3 (patch_w) × 2 (pyramid levels)

For "mask" and "1d" modes:
  Non-zero: 7 (x_off) × 1 (center y) × 3 × 3 × 2 = 126 values (14.3%)
  Zero:     7 (x_off) × 6 (other y)  × 3 × 3 × 2 = 756 values (85.7%)
```

---

## Appendix B: Build & Usage

### Building the CUDA Extension

```bash
pip install -e .
```

This compiles `correlation_kernel.cu` (containing both 2D and 1D kernels) and
`correlation.cpp` (containing both sets of bindings) into the `cuda_corr` Python module.

### Running Each Mode

```bash
# Mode "off": standard 2D correlation
python eval/evaluate_m3ed_eiv.py data.h5 --gt gt.txt --opts STEREO_LINE_SEARCH off

# Mode "mask": 2D correlation + Python masking
python eval/evaluate_m3ed_eiv.py data.h5 --gt gt.txt --opts STEREO_LINE_SEARCH mask

# Mode "1d": efficient 1D CUDA kernel
python eval/evaluate_m3ed_eiv.py data.h5 --gt gt.txt --opts STEREO_LINE_SEARCH 1d
```

### Diagnostic Output

When `n % 10 == 0`, the system prints weight diagnostics with mode tag:

```
[Weights n=50] Mono: mean=0.412, max=0.891 | Stereo: mean=0.387, max=0.823 | Self-edges: 80
[Weights n=50] Mono: mean=0.412, max=0.891 | Stereo: mean=0.352, max=0.798 | Self-edges: 80 [LINE_SEARCH=mask]
[Weights n=50] Mono: mean=0.412, max=0.891 | Stereo: mean=0.352, max=0.798 | Self-edges: 80 [LINE_SEARCH=1d]
```

Note: `mask` and `1d` modes produce **identical** stereo weight values (same GRU input).

---

## Appendix C: Export Instructions

This document is written in Markdown. To export:

```bash
# PDF via pandoc + LaTeX
pandoc presentation_1d_corr.md -o presentation_1d_corr.pdf --pdf-engine=xelatex

# PowerPoint via pandoc
pandoc presentation_1d_corr.md -o presentation_1d_corr.pptx

# HTML slides via marp
npx @marp-team/marp-cli presentation_1d_corr.md --html -o presentation_1d_corr.html
```
