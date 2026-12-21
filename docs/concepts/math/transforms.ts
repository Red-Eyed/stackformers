// Abramowitz & Stegun 7.1.26, with maximum absolute error about 1.5e-7.
export function erf(x: number): number {
  if (x === 0) return 0
  const t = 1 / (1 + 0.3275911 * Math.abs(x))
  const polynomial = (((((1.061405429 * t - 1.453152027) * t)
    + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
  return Math.sign(x) * (1 - polynomial * Math.exp(-x * x))
}

export function sigmoid(x: number): number {
  if (x >= 0) return 1 / (1 + Math.exp(-x))
  const exp = Math.exp(x)
  return exp / (1 + exp)
}

export function vectorNorms(values: readonly number[], epsilon = 1e-5) {
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length
  const meanSquare = (vector: readonly number[]) =>
    vector.reduce((sum, value) => sum + value ** 2, 0) / vector.length
  const centered = values.map(value => value - mean)
  const rms = Math.sqrt(meanSquare(values) + epsilon)
  const std = Math.sqrt(meanSquare(centered) + epsilon)
  return {
    layer: centered.map(value => value / std),
    rms: values.map(value => value / rms),
  }
}
