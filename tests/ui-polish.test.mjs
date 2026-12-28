import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { KEY_PHONE_WIDTH, initialKeyCollapsed } from '../composables/mapKey.ts'

const read = (p) => readFileSync(new URL(`../${p}`, import.meta.url), 'utf8')

test('map key starts collapsed on a phone unless the user chose otherwise', () => {
  assert.equal(initialKeyCollapsed(null, 390), true)
  assert.equal(initialKeyCollapsed(null, KEY_PHONE_WIDTH), false)
  assert.equal(initialKeyCollapsed(null, 1440), false)
  // A saved choice wins either way.
  assert.equal(initialKeyCollapsed('0', 390), false)
  assert.equal(initialKeyCollapsed('1', 1440), true)
})

test('map share text names Nexstrata, not the repo', () => {
  const src = read('components/MushroomMap.vue')
  assert.doesNotMatch(src, /: data-map`/)
  assert.match(src, /· Nexstrata`/)
})

test('map keeps its first view (Colorado default, saved or shared) instead of fitting to the whole US', () => {
  const src = read('components/MushroomMap.vue')
  assert.match(src, /setView\(\[39\.5, -105\.7\], 7\)/)
  // Chunks drawn while loading must not fit either, so suppression starts before the load.
  const pre = src.indexOf('setFittedOnce(true)\n    setSuppressFit(true)\n    try {\n      const chunked = await loadProgressive')
  assert.ok(pre > 0, 'fit is suppressed before the progressive load starts')
  const i = src.indexOf('setSuppressFit(true)\n      renderPoints(filteredData.value)')
  assert.ok(i > pre, 'and for the first full draw')
})

test('pages have their own titles and sign-in wording is consistent', () => {
  for (const [page, title] of [['dashboard', 'Dashboard'], ['login', 'Sign in'], ['map', 'Map'], ['charts', 'Charts'], ['data', 'Data'], ['model', 'Models']]) {
    assert.match(read(`pages/${page}.vue`), new RegExp(`useHead\\(\\{ title: '${title} · Nexstrata' \\}\\)`), page)
  }
  for (const page of ['terms', 'privacy']) assert.doesNotMatch(read(`pages/${page}.vue`), /· data-map/)
  assert.doesNotMatch(read('pages/dashboard.vue'), />Log in</)
})

test('layer notes are clamped in the list but readable in full on hover', () => {
  assert.match(read('components/LayerManager.vue'), /class="lm-note" :title="o\.note"/)
})
