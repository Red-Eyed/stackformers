<script setup lang="ts">
defineProps<{ label: string; steps: readonly string[] }>()
</script>

<template>
  <div class="demo">
    <strong>{{ label }}</strong>
    <ol class="demo-flow">
      <li v-for="(step, index) in steps" :key="index">
        <span v-if="index > 0" aria-hidden="true">→</span>
        <span class="step">{{ step }}</span>
      </li>
    </ol>
  </div>
</template>
