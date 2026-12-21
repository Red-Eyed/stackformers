<script setup lang="ts">
import { computed, ref } from 'vue'
import { vectorNorms } from '../math/transforms.ts'
import DemoSlider from './DemoSlider.vue'

const offset = ref(0)
const input = computed(() => [-2, -1, 1, 2].map(value => value + offset.value))
const vectors = computed(() => {
  const { layer, rms } = vectorNorms(input.value)
  return [
    { name: 'Input', values: input.value },
    { name: 'LayerNorm', values: layer },
    { name: 'RMSNorm', values: rms },
  ]
})
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <DemoSlider v-model="offset" label="Shared offset" :min="-4" :max="4" :step="0.5" />
    </div>
    <table>
      <thead><tr><th>Vector</th><th v-for="column in 4" :key="column">x{{ column }}</th></tr></thead>
      <tbody>
        <tr v-for="vector in vectors" :key="vector.name">
          <th scope="row">{{ vector.name }}</th>
          <td v-for="(value, index) in vector.values" :key="index">{{ value.toFixed(2) }}</td>
        </tr>
      </tbody>
    </table>
    <p class="demo-caption">The learned scale is fixed at 1 and the LayerNorm bias at 0.</p>
  </div>
</template>
