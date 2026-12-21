<script setup lang="ts">
import { ref, watchEffect } from 'vue'

const props = defineProps<{
  label: string
  extent: readonly [number, number]
  yRange: readonly [number, number]
  curves: readonly { name: string; color: string; evaluate: (x: number) => number }[]
}>()

const canvas = ref<HTMLCanvasElement>()
watchEffect(() => {
  const surface = canvas.value
  const context = surface?.getContext('2d')
  if (!surface || !context) return

  const { width, height } = surface
  const [minX, maxX] = props.extent
  const [minY, maxY] = props.yRange
  const inset = 42
  const px = (x: number) => inset + (x - minX) / (maxX - minX) * (width - 2 * inset)
  const py = (y: number) => height - inset - (y - minY) / (maxY - minY) * (height - 2 * inset)

  context.fillStyle = '#132738'
  context.fillRect(0, 0, width, height)
  context.strokeStyle = '#7892a1'
  context.lineWidth = 1
  context.beginPath()
  context.moveTo(px(minX), py(0))
  context.lineTo(px(maxX), py(0))
  context.moveTo(px(0), py(minY))
  context.lineTo(px(0), py(maxY))
  context.stroke()

  context.font = '16px system-ui'
  context.fillStyle = '#dfebf1'
  for (const x of [minX, 0, maxX]) context.fillText(String(x), px(x) - 6, height - 16)
  for (const y of [minY, maxY]) context.fillText(String(y), 8, py(y) + 5)

  for (const curve of props.curves) {
    context.strokeStyle = curve.color
    context.lineWidth = 3
    context.beginPath()
    context.moveTo(px(minX), py(curve.evaluate(minX)))
    for (let index = 1; index <= 160; index++) {
      const x = minX + index / 160 * (maxX - minX)
      context.lineTo(px(x), py(curve.evaluate(x)))
    }
    context.stroke()
  }
})
</script>

<template>
  <canvas ref="canvas" width="480" height="260" role="img" :aria-label="label">{{ label }}</canvas>
</template>
