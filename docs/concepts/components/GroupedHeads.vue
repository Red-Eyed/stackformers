<script setup lang="ts">
import { computed, ref } from 'vue'
import { headDivisors, headGroups } from '../math/attention.ts'

const query = ref(8)
const kv = ref(2)
const divisors = computed(() => headDivisors(query.value))
const groups = computed(() => headGroups(query.value, kv.value))

function setQuery(event: Event) {
  const heads = Number((event.currentTarget as HTMLSelectElement).value)
  if (!headDivisors(heads).includes(kv.value)) kv.value = heads
  query.value = heads
}

function reset() {
  query.value = 8
  kv.value = 2
}
</script>

<template>
  <div class="demo">
    <div class="demo-controls">
      <label>Query heads
        <select :value="query" @change="setQuery">
          <option v-for="heads in [4, 8, 12, 16]" :key="heads" :value="heads">{{ heads }}</option>
        </select>
      </label>
      <label>K/V heads
        <select v-model.number="kv">
          <option v-for="heads in divisors" :key="heads" :value="heads">{{ heads }}</option>
        </select>
      </label>
    </div>
    <ol class="demo-flow">
      <li v-for="(heads, index) in groups" :key="index">
        <span class="step">{{ heads.map(head => 'Q' + (head + 1)).join(' · ') }} → KV{{ index + 1 }}</span>
      </li>
    </ol>
    <p class="demo-summary" aria-live="polite">
      {{ query / kv }} queries per K/V head. K/V head count is {{ kv }} of {{ query }} versus MHA.
    </p>
    <button type="button" @click="reset">Reset</button>
  </div>
</template>
