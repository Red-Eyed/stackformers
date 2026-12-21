# Positional encodings

Positional encodings rotate projected query and key vectors inside attention.
They consume supplied physical coordinates; they do not reconstruct coordinates
from token order or integer grid indices. Query and key coordinates must use a
shared frame and units, including in cross-attention.

## Calibrated continuous coordinates

`RotaryEmbeddingND` supports arbitrary coordinate counts and nonuniform spacing.
`RotaryEmbedding2D` is its two-coordinate specialization and uses exactly the same
frequency and rotation implementation. Both use calibrated `r_min` and `r_max`
bounds; the old base-based 2D path has been removed.

```python
from stackformers import RoPE2DConfig, RoPENDConfig

nd = RoPENDConfig(
    dim_head=24,
    coords=2,
    r_min=(0.5, 2.0),
    r_max=(32.0, 2048.0),
)
spatial = RoPE2DConfig(
    dim_head=24,
    r_min=(0.5, 2.0),
    r_max=(32.0, 2048.0),
)
```

These are illustrative scales, not defaults. Tuple entries follow the coordinate
axis order in `abs_positions`. Each positive finite minimum describes the finest
physical separation to resolve on its axis. The corresponding maximum describes
the largest physical offset to distinguish, and must exceed that minimum.
Scalars explicitly share a scale across axes; either bound can be scalar or a
tuple. Tuple lengths must match the coordinate count. No bounds are estimated
from a window or changed during forward execution.

Every axis gets a geometric frequency ladder from `pi/r_min` to
`pi/(2*r_max)`. `dim_head` must be divisible by `2*coords` and provide at least two
bands per axis (`dim_head >= 4*coords`). The buffer has shape `[coords,bands]` for
both scalar and tuple configuration. Scalar shorthand broadcasts at construction;
there is no separate legacy frequency path.

No position centering or normalization happens inside the module. Using a common
origin near the data reduces floating point phase error. Rotations encode signed
relative offsets in each axis; they are translation invariant in exact arithmetic
and intentionally retain direction rather than enforcing rotation invariance.
Axis-specific scales permit different physical ranges and coordinate units.

`RotaryEmbedding1D` retains its existing text-oriented base/YaRN configuration.
`NoPosEncoding` remains the null object for components that do not use positions.

## Cross-attention coordinates

Cross-attention rotates each query at its query coordinate and each key at its
source coordinate. Learned query feature vectors do not provide those physical
coordinates automatically. Query anchors must be defined before computing
attention; attention-weighted output positions cannot define the same scores
without a circular dependency.

The `PosEncoding` protocol exposes `forward_padded` and `forward_packed`. Layout
adapters delegate to the same rotary computation and existing attention backends.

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
