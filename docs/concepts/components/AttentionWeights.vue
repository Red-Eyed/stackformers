<script setup lang="ts">
import { computed, ref } from 'vue'
import { softmax } from '../math/attention.ts'
import DemoSlider from './DemoSlider.vue'

const props = defineProps<{ kind: 'self' | 'cross' }>()
const logits = ref([1, 0, -1])
const weights = computed(() => softmax(logits.value))
const values = [2, 4, 8]
const output = computed(() => weights.value.reduce((sum, weight, index) => sum + weight * values[index], 0))
const keys = computed(() => props.kind === 'self' ? ['A', 'B', 'C'] : ['source A', 'source B', 'source C'])
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <DemoSlider v-for="(key, index) in keys" :key="key" v-model="logits[index]"
        :label="'Score for ' + key" :min="-3" :max="3" :step="0.5" />
    </div>
    <div v-for="(key, index) in keys" :key="key">
      <div>{{ key }} · value {{ values[index] }} · weight {{ (100 * weights[index]).toFixed(1) }}%</div>
      <div class="demo-bar" aria-hidden="true">
        <span :style="{ width: 100 * weights[index] + '%' }" />
      </div>
    </div>
    <p class="demo-summary" aria-live="polite">Weighted output = {{ output.toFixed(2) }}</p>
  </div>
</template>
