<script setup lang="ts">
import { computed, ref } from 'vue'
import { sigmoid } from '../math/transforms.ts'
import DemoSlider from './DemoSlider.vue'

const props = defineProps<{ kind: 'sink' | 'gate' }>()
const logit = ref(0)
const lse = ref(2)
const multiplier = computed(() => sigmoid(props.kind === 'sink' ? lse.value - logit.value : logit.value))
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <DemoSlider v-if="kind === 'sink'" v-model="lse" label="Log-sum-exp of real logits" :min="-4" :max="4" :step="0.25" />
      <DemoSlider v-model="logit" :label="kind === 'sink' ? 'Sink logit' : 'Gate logit'" :min="-4" :max="4" :step="0.25" />
    </div>
    <div class="demo-bar" aria-hidden="true"><span :style="{ width: 100 * multiplier + '%' }" /></div>
    <p class="demo-summary" aria-live="polite">{{ (100 * multiplier).toFixed(1) }}% of the unmodulated output</p>
  </div>
</template>
