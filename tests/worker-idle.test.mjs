// The worker sits idle when nothing is queued: the backstop asks the queue
// before waking the background worker, and the background worker starts itself
// again only after it has dealt with a job.

import { test } from 'node:test'
import assert from 'node:assert/strict'
import { hasWaitingJob } from '../netlify/lib/job-queue.mjs'
import { startNextRun } from '../netlify/lib/worker-poke.mjs'

/** A stand-in for the Supabase client: one ee_jobs query answering `result`. */
function fakeClient(result, seen = {}) {
  const chain = {
    select(cols) { seen.select = cols; return chain },
    or(filter) { seen.or = filter; return chain },
    limit(n) { seen.limit = n; return typeof result === 'function' ? result() : Promise.resolve(result) },
  }
  return { from(table) { seen.table = table; return chain } }
}

test('hasWaitingJob is false for an empty queue', async () => {
  const seen = {}
  assert.equal(await hasWaitingJob(fakeClient({ data: [], error: null }, seen)), false)
  assert.equal(seen.table, 'ee_jobs')
  assert.equal(seen.limit, 1)
  assert.match(seen.or, /status\.eq\.queued/)
  assert.match(seen.or, /status\.eq\.running,locked_at\.lt\./)
})

test('hasWaitingJob is true when a job is queued or reclaimable', async () => {
  assert.equal(await hasWaitingJob(fakeClient({ data: [{ id: 'j1' }], error: null })), true)
})

test('hasWaitingJob answers yes when the database cannot be asked', async () => {
  assert.equal(await hasWaitingJob(fakeClient({ data: null, error: { message: 'down' } })), true)
  assert.equal(await hasWaitingJob(fakeClient(() => Promise.reject(new Error('network')))), true)
})

test('hasWaitingJob is false with no database configured', async () => {
  assert.equal(await hasWaitingJob(null), false)
})

test('startNextRun posts to the background worker with the secret', async () => {
  let call
  const status = await startNextRun('https://example.test/.netlify/functions/ee-worker-background', {
    secret: 's3cret',
    fetchImpl: async (url, init) => { call = { url: String(url), init }; return { status: 202 } },
  })
  assert.equal(status, 202)
  assert.equal(call.url, 'https://example.test/.netlify/functions/ee-worker-background')
  assert.equal(call.init.method, 'POST')
  assert.equal(call.init.headers['x-worker-secret'], 's3cret')
})

test('startNextRun does nothing without a secret, and reports a failed request as 0', async () => {
  let called = false
  assert.equal(await startNextRun('https://example.test/', { secret: '', fetchImpl: async () => { called = true } }), 0)
  assert.equal(called, false)
  assert.equal(await startNextRun('https://example.test/', { secret: 'x', fetchImpl: async () => { throw new Error('boom') } }), 0)
})
