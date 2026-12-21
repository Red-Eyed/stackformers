<script setup lang="ts">
import { computed, ref } from 'vue'
import { depthRead } from '../math/attention.ts'
import DemoSlider from './DemoSlider.vue'

const names = ['Input', 'Branch 1', 'Branch 2']
const values = [-1, 0.5, 2]
const logits = ref([0, 1, 2])
const result = computed(() => depthRead(logits.value, values))
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <DemoSlider v-for="(name, index) in names" :key="name" v-model="logits[index]"
        :label="name + ' logit'" :min="-4" :max="4" :step="0.5" />
    </div>
    <div v-for="(name, index) in names" :key="name">
      <div>{{ name }} ({{ values[index] }}) · {{ (100 * result.weights[index]).toFixed(1) }}%</div>
      <div class="demo-bar" aria-hidden="true"><span :style="{ width: 100 * result.weights[index] + '%' }" /></div>
    </div>
    <p class="demo-summary" aria-live="polite">Weighted readout = {{ result.readout.toFixed(3) }}</p>
  </div>
</template>
