<script setup lang="ts">
import { computed, ref } from 'vue'
import TensorGrid from './TensorGrid.vue'

const tokens = ['A', 'B', 'C', 'D', 'E']
const selected = ref(['B', 'D'])
const clean = tokens.map(text => ({ text }))
const corrupted = computed(() => tokens.map(token => selected.value.includes(token)
  ? { text: 'MASK', tone: 'strong' as const }
  : { text: token }))
const targets = computed(() => tokens.filter(token => selected.value.includes(token)))
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <label v-for="token in tokens" :key="token">
        Mask {{ token }}
        <input v-model="selected" type="checkbox" :value="token">
      </label>
    </div>
    <strong>Clean input for the returned encoder output</strong>
    <TensorGrid :columns="tokens.length" :cells="clean" label="Clean tokens A, B, C, D, E" />
    <strong>Corrupted input for the reconstruction pass</strong>
    <TensorGrid :columns="tokens.length" :cells="corrupted"
      :label="'Corrupted tokens: ' + corrupted.map(cell => cell.text).join(', ')" />
    <p class="demo-summary" aria-live="polite">Reconstruction targets: {{ targets.join(', ') || 'none' }}.</p>
  </div>
</template>
