<script setup lang="ts">
import { computed, ref } from 'vue'
import { visible, type Mask } from '../math/attention.ts'
import DemoSlider from './DemoSlider.vue'
import TensorGrid from './TensorGrid.vue'

const size = 5
const mask = ref<Mask>('causal')
const validKeys = ref(size)
const radius = ref(1)
const rows = computed(() => Array.from({ length: size }, (_, query) =>
  Array.from({ length: size }, (_, key) => visible(query, key, validKeys.value, mask.value, radius.value)),
))
const cells = computed(() => rows.value.flat().map(allowed => ({
  text: allowed ? '✓' : '·',
  tone: allowed ? 'active' as const : 'muted' as const,
})))
const rowCounts = computed(() => rows.value.map(row => row.filter(Boolean).length))
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <label>Visibility
        <select v-model="mask">
          <option>bidirectional</option>
          <option>causal</option>
          <option>window</option>
          <option>causal window</option>
        </select>
      </label>
      <DemoSlider v-model="validKeys" label="Valid keys" :min="1" :max="size" />
      <DemoSlider v-if="mask.includes('window')" v-model="radius" label="Window radius" :min="0" :max="size - 1" />
    </div>
    <TensorGrid :columns="size" :cells="cells" :label="'Allowed keys by query: ' + rowCounts.join(', ')" />
    <p class="demo-caption">Queries are rows and keys are columns. A check means the query may read that key.</p>
    <p class="demo-summary" aria-live="polite">{{ rowCounts.reduce((sum, count) => sum + count, 0) }} visible pairs</p>
  </div>
</template>
