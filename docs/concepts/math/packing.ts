export function packingStats(lengths: readonly number[]) {
  const max = Math.max(...lengths)
  let tokens = 0
  const offsets = [0]
  for (const length of lengths) {
    tokens += length
    offsets.push(tokens)
  }
  const padded = lengths.length * max
  const validPairs = lengths.reduce((sum, length) => sum + length ** 2, 0)
  return { max, offsets, tokens, padded, validPairs, paddedPairs: padded * max }
}
