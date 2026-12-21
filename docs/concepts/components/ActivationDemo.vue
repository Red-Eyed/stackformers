<script setup lang="ts">
import { computed, ref } from 'vue'
import { erf, sigmoid } from '../math/transforms.ts'
import CurvePlot from './CurvePlot.vue'
import DemoSlider from './DemoSlider.vue'

const props = defineProps<{ kind: 'ffn' | 'dyt-derf' }>()
const x = ref(1)
const alpha = ref(1)
const beta = ref(0)
const activation = ref<'SwiGLU' | 'GEGLU' | 'HardSwishGLU' | 'GELU' | 'ReLU²'>('SwiGLU')
const gelu = (value: number) =>
  value * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (value + 0.044715 * value ** 3))) / 2
const activations = {
  SwiGLU: (value: number) => value * sigmoid(value),
  GEGLU: gelu,
  HardSwishGLU: (value: number) => value * Math.min(6, Math.max(value + 3, 0)) / 6,
  GELU: gelu,
  'ReLU²': (value: number) => Math.max(value, 0) ** 2,
}
const curves = computed(() => props.kind === 'ffn'
  ? [{ name: activation.value, color: '#83def0', evaluate: activations[activation.value] }]
  : [
    { name: 'DyT', color: '#83def0', evaluate: (value: number) => Math.tanh(alpha.value * value) },
    { name: 'Derf', color: '#ffba83', evaluate: (value: number) => erf(alpha.value * value + beta.value) },
  ])
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <label v-if="kind === 'ffn'">Activation
        <select v-model="activation">
          <option v-for="name in Object.keys(activations)" :key="name">{{ name }}</option>
        </select>
      </label>
      <template v-else>
        <DemoSlider v-model="alpha" label="Scale α" :min="0.1" :max="2" :step="0.1" />
        <DemoSlider v-model="beta" label="Shift β (Derf)" :min="-2" :max="2" :step="0.1" />
      </template>
      <DemoSlider v-model="x" label="Input x" :min="-3" :max="3" :step="0.1" />
    </div>
    <CurvePlot :label="curves.map(curve => curve.name).join(' and ') + ' activation values versus input'"
      :extent="[-3, 3]" :y-range="kind === 'ffn' ? (activation === 'ReLU²' ? [-1, 9] : [-1, 3]) : [-1.2, 1.2]"
      :curves="curves" />
    <p class="demo-summary" aria-live="polite">
      {{ curves.map(curve => curve.name + '(' + x + ') = ' + curve.evaluate(x).toFixed(3)).join(' · ') }}
    </p>
    <p v-if="kind === 'ffn'" class="demo-caption">For a GLU, the plotted branch is the activation applied to the gate;
      multiply it by the other projection to get the gated hidden value.</p>
    <p v-else class="demo-caption">DyT is blue and Derf is orange. Learned output scales and offsets are omitted.</p>
  </div>
</template>
