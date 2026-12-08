/**
 * Start the worker now rather than waiting for the scheduled backstop.
 *
 * Fire-and-forget: the request is started and then abandoned after a moment, so
 * the caller returns immediately while the worker keeps running server-side (an
 * aborted client fetch does not stop the invocation it already triggered). It
 * needs WORKER_POKE_SECRET set; without it the worker only takes the cron and an
 * admin, so this is a no-op and the job waits for the backstop (every 15 minutes).
 */
export function pokeWorker(request) {
  const secret = process.env.WORKER_POKE_SECRET
  if (!secret) return
  try {
    // Netlify will not route a URL to a scheduled function, so there the poke
    // goes to the background variant; on Vercel ee-worker is a plain route.
    const name = process.env.VERCEL ? 'ee-worker' : 'ee-worker-background'
    const url = new URL(`/.netlify/functions/${name}`, request.url)
    const controller = new AbortController()
    // Long enough to hand the request off, short enough not to hold up the caller.
    const timer = setTimeout(() => controller.abort(), 500)
    fetch(url, { method: 'POST', headers: { 'x-worker-secret': secret }, signal: controller.signal })
      .catch(() => { /* the cron backstop covers a dropped poke */ })
      .finally(() => clearTimeout(timer))
  } catch { /* a poke that cannot even be built is not worth failing over */ }
}

/**
 * Start the background worker again and wait until Netlify has accepted it.
 *
 * The background worker calls this when it has finished with a job, so the next
 * queued job, or the rest of a job that paused at a checkpoint, starts at once
 * instead of waiting for the backstop. It is awaited, unlike pokeWorker,
 * because a function may be frozen the moment it returns. Answers the status
 * Netlify gave (202 when accepted), or 0 when the request failed or there is no
 * secret to send.
 */
export async function startNextRun(requestUrl, {
  secret = process.env.WORKER_POKE_SECRET, fetchImpl = fetch, timeoutMs = 5000,
} = {}) {
  if (!secret) return 0
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const url = new URL('/.netlify/functions/ee-worker-background', requestUrl)
    const res = await fetchImpl(url, { method: 'POST', headers: { 'x-worker-secret': secret }, signal: controller.signal })
    return res.status
  } catch {
    return 0
  } finally {
    clearTimeout(timer)
  }
}
