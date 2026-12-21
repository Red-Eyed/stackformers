<script setup lang="ts">
const model = defineModel<number>({ required: true })
defineProps<{ label: string; min: number; max: number; step?: number }>()
</script>

<template>
  <label>
    <span>{{ label }} <output>{{ model }}</output></span>
    <input v-model.number="model" type="range" :aria-label="label" :min="min" :max="max" :step="step">
  </label>
</template>
