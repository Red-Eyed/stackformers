# positional

Positional encodings applied to Q and K tensors inside attention — not to the residual stream.

`RotaryEmbedding1D` is the standard choice. It supports YaRN context extension via `RoPE1DConfig(yarn=YaRNConfig(...))`. `RotaryEmbedding2D` takes two coordinates per token (a grid's row/col, or a point's x/y — the two axes are treated symmetrically, so the order is yours to pick as long as it is consistent) and splits the head dimension between them. `NoPosEncoding` is a null object for cross-attention paths that need no positional information.

## `base` is for grids. `RotaryEmbeddingND` is for continuous coordinates.

RoPE's shortest wavelength is fixed at 2π coordinate units, and `base` only stretches the long end of the band range. So `base` lands the ladder correctly only when tokens sit *one unit apart* — true for text, true for a patch grid, meaningless for scattered continuous coordinates. Positions normalised to `[0, 1]` leave every band longer than the whole domain, so the encoding barely rotates and carries almost no signal; and `base=10000` on a 14×14 patch grid leaves 14 of 16 bands frozen.

`RotaryEmbeddingND` (`RoPENDConfig`) drops `base` entirely and builds the ladder from the two numbers that actually mean something, in any number of dimensions. Both ends are the same rule — **a half turn over the scale in question, `ω = π / scale`**:

- `r_min` — the finest separation the model must resolve. Turned through π on the fastest band, so the shortest wavelength is `2·r_min`: the Nyquist limit, past which distinct offsets alias onto the same rotation. Measure it as a low percentile of the nearest-neighbour distance.
- `r_max` — the domain diameter. Attention sees *signed* offsets, spanning `[−r_max, +r_max]` — a width of `2·r_max`, not `r_max` — so the slowest band is given a half turn over that full width. It cannot wrap, which leaves it monotone in the offset: a coarse ramp the model reads as displacement. Measure it as a high percentile of the pairwise distance distribution.

Each bound accepts a shared scalar or a tuple with one entry per axis, in the order
of `abs_positions`. The bounds can use different forms. For example, `r_min=0.5`
and `r_max=(32.0, 2048.0)` share the finest separation and calibrate the domain
separately on each axis. Rescaling an axis and its bounds together preserves its
rotations.

The default axial frequencies require `dim_head` to be divisible by `2 * coords`
and at least `4 * coords`, giving each axis at least two bands to span its range.

**Centre your coordinates.** Not for invariance — RoPE is translation-invariant exactly, since the query and key rotations cancel into `ω·(pᵢ − pⱼ)`. It is for float32: the angle is `ω·p`, and coordinates far from the origin push it into the hundreds of radians and spend the mantissa before the cosine is taken. A 1e5 offset costs three orders of magnitude of accuracy. This cannot be done inside the module — cross-attention must subtract the *same* constant from query and key positions, and the module sees them separately — so subtract the centroid at the input boundary.

**RoPE encodes direction, not just distance.** It is not rotation invariant, by design: it gives the model the relative *offset*, which is strictly more information than the distance. Where the global frame is arbitrary, train with rotation augmentation. Buying exact rotation invariance in the architecture costs either an O(n²) attention bias (see `attention/RelativeDistanceBias`, which OOMs past a few thousand nodes) or a canonicalisation of the input frame, which is inherently discontinuous — a near-isotropic point set flips frames under a 1% perturbation.

The `PosEncoding` protocol exposes two methods — `forward_padded` and `forward_packed` — so callers (which already know their layout) pick the right path directly without internal dispatch. All implementations share the same computation via layout-agnostic helpers, since positional encoding is a per-token operation that does not depend on sequence boundaries.

## Compass frequencies

Choose learnable [Compass-RoPE](https://proceedings.mlr.press/v306/min26f.html)
frequencies through `RoPENDConfig`.

```python
from stackformers import CompassFrequencies, RoPENDConfig

config = RoPENDConfig(
    dim_head=64,
    coords=2,
    r_min=1.0,
    r_max=128.0,
    frequencies=CompassFrequencies(heads=8),
)
rope = config.build()
```

Compass initializes the radial ladder from the shared coordinate bounds. It learns
a radius and angle per rotary pair and head, then mixes those polar frequencies
with a unitary DFT within each head. Compass requires two coordinates with a shared
physical scale, so tuple bounds must resolve to the same range on both axes. Query
and key tensors must both use the configured head count. Instantiate one encoding
per layer to learn independent frequencies across layers.

### Equations and verification

Min, Wang, and Zhao introduce the polar frequency in Equation 10 and the position
phase in Equation 11. Section 5.2 and Appendix F define the unitary DFT over the
rotary pairs within each head. [Compass-RoPE, ICML 2026](https://proceedings.mlr.press/v306/min26f.html) ·
[Paper PDF, Section 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/min26f/min26f.pdf#page=5) ·
[Appendix F](https://raw.githubusercontent.com/mlresearch/v306/main/assets/min26f/min26f.pdf#page=16)

For each head, form $z_m=\rho_m e^{i\phi_m}$ and compute $\widetilde{z}=Fz$, with
$F_{uv}=e^{-2\pi iuv/M}/\sqrt{M}$ for $M$ rotary pairs. Writing $F=C+iS$ and
$z=x+iy$ gives the two real outputs $Cx-Sy$ and $Sx+Cy$. The implementation uses
these real operations to export the DFT with standard tensor operators.

For a position $p=(p_x,p_y)$ and a mixed frequency $\widetilde{z}=a+ib$, the dot
product gives the phase in Equation 11.

$$
\theta(p)=p_x a+p_y b=\|p\|\,|\widetilde{z}|\cos(\arg p-\arg\widetilde{z}).
$$

Then $R(\theta(p_q))^\top R(\theta(p_k))=R(\theta(p_k-p_q))$, so a shared origin shift
cancels in attention scores by the same rotation identity used in
[RoFormer by Su et al.](https://arxiv.org/abs/2104.09864). The implementation uses the supplied Cartesian
positions and the unperturbed radius in this identity. Algorithm 1 centers patch
grid coordinates and adds a small radial epsilon for polar conversion.

The [Compass tests](../../tests/positional/test_compass_rope.py) use
`torch.fft.fft(norm="ortho")`, the polar cosine formula, and complex rotations as
an independent reference. They check signed radii, packed and padded outputs,
and recover the full relative-position score matrix directly from key minus query
coordinates. They also check gradients and checkpoint loading.

## Adding a new encoding

Encodings implement `PosEncoding` structurally. Add a config with a `kind` discriminator and a
`build()` method that constructs the encoding, then include the config in `PosEncodingConfig`.
`build_pos_encoding(config)` delegates to that method.
