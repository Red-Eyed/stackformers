<script setup lang="ts">
import { computed, ref } from 'vue'
import { axialDirections, directionalDirections, ropeSimilarity } from '../math/position.ts'
import DemoSlider from './DemoSlider.vue'
import TensorGrid from './TensorGrid.vue'

const props = defineProps<{ comparison?: 'directional' }>()
const frequency = ref(1)
const scaleX = ref(1)
const scaleY = ref(1)
const x = ref(2)
const y = ref(1)
const axis = [-3, -2, -1, 0, 1, 2, 3]
const fields = computed(() => [
  { name: 'Axial', directions: axialDirections },
  ...(props.comparison === 'directional' ? [{ name: 'Directional toy model', directions: directionalDirections }] : []),
].map(({ name, directions }) => {
  const score = ropeSimilarity([x.value, y.value], [scaleX.value, scaleY.value], frequency.value, directions)
  const cells = axis.toReversed().flatMap(row => axis.map(column => {
    const value = ropeSimilarity([column, row], [scaleX.value, scaleY.value], frequency.value, directions)
    const selected = x.value === column && y.value === row
    return { text: selected ? '●' : value.toFixed(1),
      tone: selected ? 'strong' as const : value >= 0 ? 'active' as const : 'alternate' as const }
  }))
  return { name, score, cells }
}))
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <DemoSlider v-model="x" label="Δx" :min="-3" :max="3" />
      <DemoSlider v-model="y" label="Δy" :min="-3" :max="3" />
      <DemoSlider v-model="frequency" label="Frequency" :min="0.2" :max="2" :step="0.1" />
      <DemoSlider v-model="scaleX" label="X coordinate scale" :min="0.5" :max="3" :step="0.5" />
      <DemoSlider v-model="scaleY" label="Y coordinate scale" :min="0.5" :max="3" :step="0.5" />
    </div>
    <template v-for="field in fields" :key="field.name">
      <strong>{{ field.name }}</strong>
      <TensorGrid :columns="axis.length" :cells="field.cells"
        :label="field.name + ' similarity field with center at zero displacement'" />
      <p class="demo-summary" aria-live="polite">
        {{ field.name }} similarity at ({{ x }}, {{ y }}) = {{ field.score.toFixed(3) }}
      </p>
    </template>
    <p class="demo-caption">The center is (0, 0). X increases rightward and Y increases upward.</p>
  </div>
</template>
