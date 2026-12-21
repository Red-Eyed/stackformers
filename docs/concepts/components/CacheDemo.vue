<script setup lang="ts">
import { computed, ref } from 'vue'
import TensorGrid from './TensorGrid.vue'

const capacity = 5
const strategy = ref<'growing' | 'fixed'>('fixed')
const length = ref(0)
const slots = computed(() => strategy.value === 'fixed' ? capacity : length.value)
const cells = computed(() => Array.from({ length: slots.value }, (_, index) => ({
  text: index < length.value ? 'T' + index : '·',
  tone: index === length.value - 1 ? 'strong' as const
    : index < length.value ? 'active' as const : 'muted' as const,
})))
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <label>Cache layout
        <select v-model="strategy">
          <option value="fixed">Fixed capacity</option>
          <option value="growing">Growing</option>
        </select>
      </label>
    </div>
    <TensorGrid v-if="slots > 0" :columns="slots" :cells="cells"
      :label="length + ' valid token slots out of ' + slots" />
    <p class="demo-summary" aria-live="polite">
      {{ length }} of {{ slots }} slots valid.
      {{ length ? 'The latest query can read T0–T' + (length - 1) + '.' : 'The cache is empty.' }}
    </p>
    <p v-if="length === capacity" class="demo-caption">
      {{ strategy === 'fixed' ? 'The fixed cache is full.' : 'End of the five-token walkthrough.' }}
    </p>
    <button type="button" :disabled="length === capacity" @click="length++">Decode one token</button>
    <button type="button" @click="length = 0">Reset</button>
  </div>
</template>
