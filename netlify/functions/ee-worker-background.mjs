// Netlify background function: runs one queued job with a 15-minute ceiling.
// The `-background` suffix makes Netlify answer the caller 202 at once and keep
// running. Reached by the submit-time poke, by ee-worker's scheduled backstop
// when it finds a job waiting, by itself (see below), or by an admin. All but
// the admin carry WORKER_POKE_SECRET.
//
// When it has dealt with a job it starts itself again, so a queue of jobs, or a
// long job that pauses at a checkpoint, runs through without waiting for the
// backstop. A run that finds nothing queued ends the chain, so a quiet site
// makes no calls at all.

import { requireAdmin } from '../lib/auth.mjs'
import { runOneJob } from '../lib/worker-run.mjs'
import { startNextRun } from '../lib/worker-poke.mjs'

export default async function handler(request) {
  const pokeSecret = process.env.WORKER_POKE_SECRET
  const poked = Boolean(pokeSecret) && request.headers.get('x-worker-secret') === pokeSecret
  if (!poked) {
    const auth = await requireAdmin(request)
    if (!auth.ok) return auth.response
  }
  // Background functions stop at 15 minutes; new requests stop at 9 so one in
  // flight still has time to return before the job checkpoints.
  const response = await runOneJob({ budgetMs: 9 * 60 * 1000, limitMs: 15 * 60 * 1000 })

  let claimed = null
  try { claimed = (await response.clone().json())?.claimed ?? null } catch { /* not JSON: nothing to chain */ }
  if (claimed) {
    const status = await startNextRun(request.url)
    if (status !== 202) console.warn(`[ee-worker-background] next run not started (${status}); the backstop will pick up anything left`)
  }
  return response
}
