<script setup lang="ts">
import { computed, ref } from 'vue'
import { packingStats } from '../math/packing.ts'
import DemoSlider from './DemoSlider.vue'
import TensorGrid from './TensorGrid.vue'

const lengths = ref([3, 1, 2])
const names = ['A', 'B', 'C']
const tones = ['active', 'strong', 'alternate'] as const
const stats = computed(() => packingStats(lengths.value))

function sequenceCells(width: (length: number) => number) {
  return lengths.value.flatMap((length, row) =>
    Array.from({ length: width(length) }, (_, token) => token < length
      ? { text: names[row], tone: tones[row] }
      : { text: '·', tone: 'muted' as const }),
  )
}

const padded = computed(() => sequenceCells(() => stats.value.max))
const packed = computed(() => sequenceCells(length => length))
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <DemoSlider v-for="(name, index) in names" :key="name" v-model="lengths[index]"
        :label="'Sequence ' + name" :min="1" :max="6" />
    </div>
    <strong>Padded</strong>
    <TensorGrid :label="'Padded sequence lengths ' + lengths.join(', ')" :columns="stats.max" :cells="padded" />
    <strong>Packed</strong>
    <TensorGrid :label="'Packed sequence lengths ' + lengths.join(', ')" :columns="stats.tokens" :cells="packed" />
    <p class="demo-summary" aria-live="polite">
      {{ stats.tokens }} of {{ stats.padded }} slots are valid.
      <code>cu_seqlens = [{{ stats.offsets.join(', ') }}]</code>
    </p>
    <p class="demo-caption">{{ stats.validPairs }} same-sequence score pairs versus {{ stats.paddedPairs }}
      dense score positions, assuming unrestricted self-attention.</p>
    <button type="button" @click="lengths = [3, 1, 2]">Reset</button>
  </div>
</template>
