<script setup lang="ts">
import { computed, ref } from 'vue'
import DemoSlider from './DemoSlider.vue'
import TensorGrid from './TensorGrid.vue'

const directions = [[1, 0], [0, 1], [-1, 0], [0, -1]]
const quarterTurns = ref(0)
const radius = ref(2)
const axis = [-3, -2, -1, 0, 1, 2, 3]
const offset = computed(() => directions[quarterTurns.value].map(value => radius.value * value))
const distance = computed(() => Math.hypot(...offset.value))

const cells = computed(() => axis.toReversed().flatMap(row => axis.map(column => {
  const point = column === offset.value[0] && row === offset.value[1]
  const origin = column === 0 && row === 0
  return {
    text: point ? 'K' : origin ? 'Q' : '·',
    tone: point ? 'strong' as const : origin ? 'active' as const : 'muted' as const,
  }
})))
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <DemoSlider v-model="radius" label="Distance from query" :min="1" :max="3" />
      <DemoSlider v-model="quarterTurns" label="Quarter turns" :min="0" :max="3" />
    </div>
    <TensorGrid :columns="axis.length" :cells="cells" :label="'Query at origin, key at ' + offset.join(', ')" />
    <p class="demo-summary" aria-live="polite">
      Displacement ({{ offset.join(', ') }}) · Distance {{ distance.toFixed(1) }}
    </p>
  </div>
</template>
