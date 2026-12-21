<script setup lang="ts">
defineProps<{
  label: string
  columns: number
  cells: readonly { text: string | number; tone?: 'active' | 'muted' | 'strong' | 'alternate' }[]
}>()
</script>

<template>
  <div class="demo-grid" role="img" :aria-label="label" :style="{ '--columns': columns }">
    <span
      v-for="(cell, index) in cells"
      :key="index"
      class="demo-cell"
      :data-tone="cell.tone"
      aria-hidden="true"
    >{{ cell.text }}</span>
  </div>
</template>
