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

## Extending

Add new mathematical encodings as separate protocol implementations and register
their discriminated configurations in the positional factory. Shared coordinate
calibration belongs in the common configuration base; 2D remains a specialization
of the ND implementation.
