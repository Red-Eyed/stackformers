export type Point2d = readonly [number, number]

export const axialDirections = [0, 0, Math.PI / 2, Math.PI / 2]
export const directionalDirections = Array.from({ length: 4 }, (_, index) => index * Math.PI / 4)

export function ropeSimilarity(
  position: Point2d,
  scales: Point2d,
  frequency: number,
  directions: readonly number[],
) {
  const [x, y] = position
  const [rx, ry] = scales
  const sum = directions.reduce((total, angle) => {
    const phase = frequency * (x / rx * Math.cos(angle) + y / ry * Math.sin(angle))
    return total + Math.cos(phase)
  }, 0)
  return sum / directions.length
}
