<script setup lang="ts">
import { computed, ref } from 'vue'
import TensorGrid from './TensorGrid.vue'

const order = ref<'row' | 'morton'>('morton')
const selected = ref(1)
const cells = computed(() => Array.from({ length: 16 }, (_, index) => {
  const row = Math.floor(index / 4)
  const column = index % 4
  const window = 2 * Math.floor(row / 2) + Math.floor(column / 2)
  const offset = order.value === 'row' ? index : 4 * window + 2 * (row % 2) + column % 2
  return { text: offset, tone: window === selected.value - 1 ? 'strong' as const : 'muted' as const }
}))
const offsets = computed(() => cells.value.filter(cell => cell.tone === 'strong').map(cell => cell.text))
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <label>Storage order
        <select v-model="order">
          <option value="row">Row-major</option>
          <option value="morton">Morton</option>
        </select>
      </label>
      <label>Highlight window
        <select v-model.number="selected">
          <option v-for="value in 4" :key="value" :value="value">{{ value }}</option>
        </select>
      </label>
    </div>
    <TensorGrid :columns="4" :cells="cells"
      :label="order + ' storage order, selected window offsets ' + offsets.join(', ')" />
    <p class="demo-summary" aria-live="polite">Selected window's flat offsets: {{ offsets.join(', ') }}.</p>
  </div>
</template>
