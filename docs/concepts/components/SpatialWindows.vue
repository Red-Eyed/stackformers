<script setup lang="ts">
import { computed, ref } from 'vue'
import DemoSlider from './DemoSlider.vue'
import TensorGrid from './TensorGrid.vue'

const props = defineProps<{ kind: 'windows' | 'pooling' }>()
const height = ref(3)
const width = ref(5)
const windowHeight = ref(2)
const windowWidth = ref(3)
const outputHeight = ref(1)
const outputWidth = ref(1)
const rows = computed(() => Math.ceil(height.value / windowHeight.value))
const columns = computed(() => Math.ceil(width.value / windowWidth.value))
const alignedHeight = computed(() => rows.value * windowHeight.value)
const alignedWidth = computed(() => columns.value * windowWidth.value)
const resultHeight = computed(() => rows.value * outputHeight.value)
const resultWidth = computed(() => columns.value * outputWidth.value)

function windowCells(blockHeight: number, blockWidth: number, pooling: boolean) {
  const stride = columns.value * blockWidth
  return Array.from({ length: rows.value * blockHeight * stride }, (_, index) => {
    const row = Math.floor(index / stride)
    const column = index % stride
    const windowRow = Math.floor(row / blockHeight)
    const windowColumn = Math.floor(column / blockWidth)
    const window = windowRow * columns.value + windowColumn + 1
    const padded = !pooling && (row >= height.value || column >= width.value)
    return {
      text: padded ? '·' : window,
      tone: padded ? 'muted' as const
        : (windowRow + windowColumn) % 2 === 0 ? 'active' as const : 'alternate' as const,
    }
  })
}

const source = computed(() => windowCells(windowHeight.value, windowWidth.value, false))
const pooled = computed(() => windowCells(outputHeight.value, outputWidth.value, props.kind === 'pooling'))
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <DemoSlider v-model="height" label="Grid height" :min="1" :max="6" />
      <DemoSlider v-model="width" label="Grid width" :min="1" :max="6" />
      <DemoSlider v-model="windowHeight" label="Window height" :min="1" :max="3" />
      <DemoSlider v-model="windowWidth" label="Window width" :min="1" :max="3" />
      <template v-if="kind === 'pooling'">
        <DemoSlider v-model="outputHeight" label="Query rows per window" :min="1" :max="2" />
        <DemoSlider v-model="outputWidth" label="Query columns per window" :min="1" :max="2" />
      </template>
    </div>
    <strong>Aligned source grid</strong>
    <TensorGrid :columns="alignedWidth" :cells="source"
      :label="alignedHeight + ' by ' + alignedWidth + ' aligned grid with ' + rows * columns + ' windows'" />
    <p class="demo-caption">Numbers identify windows. Dots are alignment slots.</p>
    <template v-if="kind === 'pooling'">
      <strong>Output query grid</strong>
      <TensorGrid :columns="resultWidth" :cells="pooled"
        :label="resultHeight + ' by ' + resultWidth + ' output positions, grouped by source window'" />
    </template>
    <p class="demo-summary" aria-live="polite">
      {{ rows * columns }} source windows · Aligned {{ alignedHeight }} × {{ alignedWidth }}.
      <template v-if="kind === 'pooling'">Output {{ resultHeight }} × {{ resultWidth }}.</template>
    </p>
  </div>
</template>
