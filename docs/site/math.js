// Pure numerical models for the documentation; no PyTorch runtime is required.
export function packingStats(lengths) {
  const max = Math.max(...lengths);
  const offsets = [0];
  for (const length of lengths) offsets.push(offsets.at(-1) + length);
  const tokens = offsets.at(-1);
  const padded = lengths.length * max;
  const validPairs = lengths.reduce((sum, length) => sum + length ** 2, 0);
  return { max, offsets, tokens, padded, validPairs, paddedPairs: padded * max };
}

export function ropeSimilarity(position, scales, frequency, directions) {
  const [x, y] = position;
  const [rx, ry] = scales;
  return directions.reduce((sum, angle) => {
    const phase = frequency * (x / rx * Math.cos(angle) + y / ry * Math.sin(angle));
    return sum + Math.cos(phase);
  }, 0) / directions.length;
}

export const axialDirections = [0, 0, Math.PI / 2, Math.PI / 2];
export const directionalDirections = Array.from({ length: 4 }, (_, i) => i * Math.PI / 4);

export function headDivisors(queryHeads) {
  return Array.from({ length: queryHeads }, (_, i) => i + 1)
    .filter(heads => queryHeads % heads === 0);
}

export function headGroups(queryHeads, kvHeads) {
  if (!headDivisors(queryHeads).includes(kvHeads)) {
    throw new RangeError("K/V heads must divide query heads.");
  }
  const count = queryHeads / kvHeads;
  return Array.from({ length: kvHeads }, (_, group) =>
    Array.from({ length: count }, (_, i) => group * count + i)
  );
}

// Abramowitz & Stegun 7.1.26: maximum absolute error about 1.5e-7.
export function erf(x) {
  if (x === 0) return 0;
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const polynomial = (((((1.061405429 * t - 1.453152027) * t)
    + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
  return Math.sign(x) * (1 - polynomial * Math.exp(-x * x));
}

export function sigmoid(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const exp = Math.exp(x);
  return exp / (1 + exp);
}

export function depthRead(logits, values) {
  const max = Math.max(...logits);
  const exp = logits.map(logit => Math.exp(logit - max));
  const sum = exp.reduce((a, b) => a + b, 0);
  const weights = exp.map(value => value / sum);
  const readout = weights.reduce((result, weight, i) => result + weight * values[i], 0);
  return { weights, readout };
}

export function vectorNorms(values, epsilon = 1e-5) {
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const meanSquare = vector => vector.reduce((a, b) => a + b ** 2, 0) / vector.length;
  const centered = values.map(value => value - mean);
  const rms = Math.sqrt(meanSquare(values) + epsilon);
  const std = Math.sqrt(meanSquare(centered) + epsilon);
  return {
    layer: centered.map(value => value / std),
    rms: values.map(value => value / rms),
  };
}
