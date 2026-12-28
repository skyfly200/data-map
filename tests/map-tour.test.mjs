import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { tourKeyAction } from '../composables/tourKeys.ts'

const src = readFileSync(new URL('../components/MapTour.vue', import.meta.url), 'utf8')

test('map tour: Escape closes it at any step (ISSUE-8)', () => {
  assert.equal(tourKeyAction('Escape', 0, 7), 'close')
  assert.equal(tourKeyAction('Escape', 6, 7), 'close')
  assert.equal(tourKeyAction('Esc', 3, 7), 'close')
})

test('map tour: arrow keys page through the steps and stop at the ends', () => {
  assert.equal(tourKeyAction('ArrowRight', 0, 7), 'next')
  assert.equal(tourKeyAction('ArrowRight', 6, 7), null)
  assert.equal(tourKeyAction('ArrowLeft', 0, 7), null)
  assert.equal(tourKeyAction('ArrowLeft', 3, 7), 'back')
  assert.equal(tourKeyAction('Enter', 3, 7), null)
})

test('map tour: listens for keys while mounted and moves focus into the card', () => {
  assert.match(src, /addEventListener\('keydown', onKey\)/)
  assert.match(src, /removeEventListener\('keydown', onKey\)/)
  assert.match(src, /ref="primaryBtn"/)
  assert.match(src, /returnFocus\?\.focus/)
})
