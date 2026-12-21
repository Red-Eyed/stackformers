export function headDivisors(queryHeads: number) {
  return Array.from({ length: queryHeads }, (_, index) => index + 1)
    .filter(heads => queryHeads % heads === 0)
}

export function headGroups(queryHeads: number, kvHeads: number) {
  if (!headDivisors(queryHeads).includes(kvHeads)) {
    throw new RangeError('K/V heads must divide query heads.')
  }
  const count = queryHeads / kvHeads
  return Array.from({ length: kvHeads }, (_, group) =>
    Array.from({ length: count }, (_, index) => group * count + index),
  )
}

export type Mask = 'bidirectional' | 'causal' | 'window' | 'causal window'

export function visible(query: number, key: number, validKeys: number, mask: Mask, radius: number) {
  return key < validKeys
    && (!(mask === 'causal' || mask === 'causal window') || key <= query)
    && (!(mask === 'window' || mask === 'causal window') || Math.abs(key - query) <= radius)
}

export function softmax(logits: readonly number[]) {
  const max = Math.max(...logits)
  const exponents = logits.map(logit => Math.exp(logit - max))
  const mass = exponents.reduce((sum, value) => sum + value, 0)
  return exponents.map(value => value / mass)
}

export function depthRead(logits: readonly number[], values: readonly number[]) {
  const weights = softmax(logits)
  const readout = weights.reduce((sum, weight, index) => sum + weight * values[index], 0)
  return { weights, readout }
}
