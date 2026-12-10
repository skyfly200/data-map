// The job queue, as rows in Postgres.
//
// Earth Engine work does not fit inside a request. An interactive sample is
// seconds to a minute, a job over a few thousand points is minutes, and neither
// is something to hold an HTTP connection open for. So submitting a job writes
// a row, a worker claims it and reports progress into the same row, and the
// member's browser watches that row. Nothing is held in memory between
// requests, which is what makes it survive a function cold start.
//
// The claim is the part worth being careful about: two workers must never run
// one job, or FRMS pays twice for the same result. See claimNextJob.

import { adminClient } from './auth.mjs'
import { hasCredential } from './ee-credentials.mjs'
import { estimateUnits, summariseUsage, checkQuota, checkAccessQuota } from './quotas.mjs'
import { AccessSpecError, findCoveringRegion, listRegions, normaliseAccessSpec } from './access-regions.mjs'
import { effectiveTier } from './tiers.mjs'
import { normaliseGbifSpec } from './gbif-bulk.mjs'
import { STAGES, normaliseSpec, progressPlan } from './ee-pipeline.mjs'
import { estimateModelUnits, modelPlan } from './maxent.mjs'
import { explainEmpty } from './job-source.mjs'

/** A job left running longer than this is assumed dead and may be reclaimed. */
export const STALE_LOCK_MS = 15 * 60 * 1000

export class QueueError extends Error {
  constructor(message, { status = 400, code = '' } = {}) {
    super(message)
    this.status = status
    this.code = code
  }
}

function db() {
  const client = adminClient()
  if (!client) throw new QueueError('The job queue needs Supabase to be configured.', { status: 503 })
  return client
}

/**
 * How many points and dates a spec will touch.
 *
 * Needed before the job runs, to price it. For a dataset source the count is
 * known; for a bounding box it has to be estimated from the observations
 * already loaded, which is what `counter` provides.
 */
export async function measureSpec(spec, counter) {
  const measured = await counter(spec)
  return {
    points: Math.max(0, Number(measured?.points) || 0),
    dates: Math.max(1, Number(measured?.dates) || 1),
    // What each filter removed, when the counter knows. Carried through so an
    // empty selection can be refused with the reason it was empty rather than
    // with a guess at it.
    breakdown: measured?.breakdown || null,
  }
}

/**
 * Check a spec's source without queueing anything: the dry run behind the
 * source step's live check. The refusals here are the ones submitJob would
 * give about the area itself (malformed, empty, more points than the member
 * may sample), so the page can show them before the member moves on. Quota
 * that depends on what else they have running is left to submission.
 */
export async function checkSource({ profile, spec: rawSpec, counter }) {
  const spec = normaliseSpec(rawSpec)
  const { points, dates, breakdown } = await measureSpec(spec, counter)
  if (!points) throw new QueueError(explainEmpty(spec.source, breakdown), { code: 'empty_source' })
  const verdict = checkQuota({ profile, points })
  if (!verdict.ok && verdict.code === 'too_many_points') {
    throw new QueueError(verdict.message, { status: 403, code: verdict.code })
  }
  return { points, dates }
}

/**
 * Submit a job, or explain why not.
 *
 * The order matters: normalise first so a malformed spec is refused before it
 * costs a database read, then measure, then check the quota, then insert. The
 * quota check reads the profile fresh rather than trusting the token's tier —
 * this is a path that spends money, and a token can be up to an hour stale.
 */
export async function submitJob({ user, profile, spec: rawSpec, counter }) {
  if (rawSpec?.kind === 'access_ingest') return submitAccessJob({ user, profile, spec: rawSpec })
  if (rawSpec?.kind === 'gbif_ingest') return submitGbifJob({ user, profile, spec: rawSpec })
  const spec = normaliseSpec(rawSpec)
  const client = db()

  const { points, dates, breakdown } = await measureSpec(spec, counter)
  // Named, not guessed. An area with nothing in it, a date range before the
  // data starts and a taxon the dataset does not carry are three different
  // mistakes with three different fixes, and the old message described the
  // first one whichever had actually happened.
  if (!points) throw new QueueError(explainEmpty(spec.source, breakdown))

  const estimate = spec.kind === 'model'
    ? estimateModelUnits({ points, predictors: spec.predictors, background: spec.background })
    : estimateUnits({ points, dates, stages: spec.stages }, STAGES)

  // Everything this member has run, for the daily count, the month's spend and
  // how many jobs they already have in flight.
  const { data: history } = await client
    .from('ee_jobs')
    .select('status, created_at, cost_units, estimated_units')
    .eq('user_id', user.id)
    // A calendar month back covers every window the quota rules look at.
    .gte('created_at', new Date(Date.now() - 32 * 86400000).toISOString())

  const usage = summariseUsage(history || [], new Date(), profile?.quota_reset_at)
  const ownProject = await hasCredential(client, user.id)
  const verdict = checkQuota({ profile, usage, running: usage.running, estimate, points, ownProject })
  if (!verdict.ok) throw new QueueError(verdict.message, { status: 403, code: verdict.code })

  const { data, error } = await client.from('ee_jobs').insert({
    user_id: user.id,
    kind: spec.kind,
    // A flag only; the credential itself is looked up by the worker from the owner.
    params: { ...spec, points, dates, ...(ownProject ? { own_project: true } : {}) },
    title: spec.title || null,
    estimated_units: estimate,
    status: 'queued',
  }).select().single()

  if (error) throw new QueueError(`Could not queue that job: ${error.message}`, { status: 500 })
  return { job: data, estimate, points, dates, remaining: verdict.remaining }
}

/**
 * Queue a region load (access_ingest). Same queue and checkQuota as other jobs,
 * plus the access cost model (area cap, monthly region count). Already-loaded
 * regions are refused unless an admin passes force.
 */
export async function submitAccessJob({ user, profile, spec: rawSpec, client = db() }) {
  let spec
  try { spec = normaliseAccessSpec(rawSpec) } catch (err) {
    if (err instanceof AccessSpecError) throw new QueueError(err.message)
    throw err
  }
  const admin = effectiveTier(profile) === 'admin'
  if (!(admin && spec.force)) {
    const covering = findCoveringRegion(await listRegions(client), spec.bbox)
    if (covering) {
      throw new QueueError(`That area is already loaded (region "${covering.name}").`, { status: 409, code: 'region_loaded' })
    }
  }
  const { data: history } = await client.from('ee_jobs')
    .select('kind, status, created_at, cost_units, estimated_units')
    .eq('user_id', user.id)
    .gte('created_at', new Date(Date.now() - 32 * 86400000).toISOString())
  const verdict = checkAccessQuota({ profile, history: history || [], bbox: spec.bbox })
  if (!verdict.ok) throw new QueueError(verdict.message, { status: 403, code: verdict.code })
  if (!admin) spec.force = false

  const { data, error } = await client.from('ee_jobs').insert({
    user_id: user.id, kind: 'access_ingest', params: spec, title: spec.title,
    estimated_units: verdict.estimate, status: 'queued',
  }).select().single()
  if (error) throw new QueueError(`Could not queue that job: ${error.message}`, { status: 500 })
  return { job: data, estimate: verdict.estimate, remaining: verdict.remaining }
}

/**
 * Queue a GBIF fungi load into observations.geojson (gbif_ingest). Admins only:
 * it rewrites the shared dataset. No Earth Engine, so it costs no units.
 */
export async function submitGbifJob({ user, profile, spec: rawSpec, client = db() }) {
  if (effectiveTier(profile) !== 'admin') throw new QueueError('That is an administrator action.', { status: 403 })
  let spec
  try { spec = normaliseGbifSpec(rawSpec) } catch (err) { throw new QueueError(err.message) }
  const { data, error } = await client.from('ee_jobs').insert({
    user_id: user.id, kind: 'gbif_ingest', params: spec, title: spec.title,
    estimated_units: 0, status: 'queued',
  }).select().single()
  if (error) throw new QueueError(`Could not queue that job: ${error.message}`, { status: 500 })
  return { job: data, estimate: 0 }
}

/**
 * Take the oldest queued job, exclusively.
 *
 * The update is conditional on the row still being queued, and Postgres
 * serialises the two writers, so of two workers reaching for the same row
 * exactly one gets a row back and the other gets nothing and moves on. Doing
 * this as a read followed by a write would let both think they had won.
 *
 * A job whose lock has gone stale is reclaimed the same way: a worker that died
 * mid-job would otherwise leave it running forever. It is retried once. A run
 * that dies twice is almost always one that cannot finish inside the function's
 * time limit, and re-running it again would only leave it showing "running"
 * forever while spending quota each time, so it is failed with that reason.
 */
/**
 * Is there a job the worker would claim: one queued, or one still marked
 * running on a lock that has expired (its worker died)?
 *
 * The scheduled backstop asks this before waking the background worker, so a
 * quiet queue costs one small query and no second function call. When the
 * database cannot be asked it answers yes, so a glitch never strands a job.
 */
export async function hasWaitingJob(client = adminClient()) {
  if (!client) return false
  const staleBefore = new Date(Date.now() - STALE_LOCK_MS).toISOString()
  try {
    const { data, error } = await client
      .from('ee_jobs')
      .select('id')
      .or(`status.eq.queued,and(status.eq.running,locked_at.lt.${staleBefore})`)
      .limit(1)
    if (error) return true
    return (data || []).length > 0
  } catch {
    return true
  }
}

export async function claimNextJob(workerId) {
  const client = db()
  const staleBefore = new Date(Date.now() - STALE_LOCK_MS).toISOString()

  const { data: candidates } = await client
    .from('ee_jobs')
    .select('id, status, locked_at, params')
    .or(`status.eq.queued,and(status.eq.running,locked_at.lt.${staleBefore})`)
    .order('created_at', { ascending: true })
    .limit(5)

  for (const candidate of candidates || []) {
    const decision = reclaimDecision(candidate)
    if (decision.fail) {
      // Guarded like a claim, so a worker that is in fact still alive and has
      // just reported is not failed underneath itself.
      await client.from('ee_jobs').update({
        status: 'failed',
        error: decision.fail,
        finished_at: new Date().toISOString(),
        locked_by: null,
      }).eq('id', candidate.id).eq('status', 'running').lt('locked_at', staleBefore)
      continue
    }
    // A job continuing from a checkpoint keeps its bar where it was.
    const continuing = Boolean(candidate.params?.checkpoint_path)
    const query = client.from('ee_jobs')
      .update({
        status: 'running',
        params: { ...(candidate.params || {}), attempts: decision.attempt },
        locked_by: workerId,
        locked_at: new Date().toISOString(),
        ...(continuing ? { message: 'Continuing…' } : {
          started_at: new Date().toISOString(),
          progress: 0,
          stage: null,
          message: 'Starting…',
        }),
      })
      .eq('id', candidate.id)

    // The condition that makes the claim exclusive: still queued, or still
    // holding a lock that has expired.
    const guarded = candidate.status === 'queued'
      ? query.eq('status', 'queued')
      : query.eq('status', 'running').lt('locked_at', staleBefore)

    const { data } = await guarded.select().maybeSingle()
    if (data) return data
    // Lost the race for this one; try the next candidate.
  }
  return null
}

/** Runs a job may have before a stalled one is failed rather than retried. */
export const MAX_ATTEMPTS = 2

export const STALLED_JOB_ERROR = 'The worker stopped before this job finished, twice. '
  + 'That usually means it ran past the time limit for one run. '
  + 'Try fewer observations or fewer stages, or split the area.'

/**
 * What to do with a claim candidate: claim it as attempt N, or fail it.
 * A queued job starts at attempt 1; a stale running job is the next attempt,
 * unless it has already had MAX_ATTEMPTS.
 */
export function reclaimDecision(candidate) {
  const prior = Math.max(0, Number(candidate?.params?.attempts) || 0)
  if (candidate?.status !== 'running') return { attempt: 1 }
  // A job claimed before attempts were counted has had at least one run.
  const runs = Math.max(1, prior)
  if (runs >= MAX_ATTEMPTS) return { fail: STALLED_JOB_ERROR }
  return { attempt: runs + 1 }
}

/** Write progress back to the row the member is watching. */
export async function reportProgress(jobId, { fraction, stage, message }) {
  const client = adminClient()
  if (!client) return
  await client.from('ee_jobs').update({
    progress: Math.min(1, Math.max(0, Number(fraction) || 0)),
    stage: stage || null,
    message: message || null,
    // Refreshed on every report so a long stage does not look like a dead
    // worker to the stale-lock sweep above.
    locked_at: new Date().toISOString(),
  }).eq('id', jobId)
}

export async function finishJob(jobId, { resultPath, meta, costUnits }) {
  const client = db()
  const { error } = await client.from('ee_jobs').update({
    status: 'succeeded',
    progress: 1,
    stage: 'done',
    message: null,
    result_path: resultPath,
    result_meta: meta || null,
    cost_units: costUnits ?? 0,
    finished_at: new Date().toISOString(),
    locked_by: null,
  }).eq('id', jobId)
  if (error) throw new QueueError(error.message, { status: 500 })
}

export async function failJob(jobId, error, { costUnits = 0 } = {}) {
  const client = adminClient()
  if (!client) return
  await client.from('ee_jobs').update({
    status: 'failed',
    // What actually went wrong, trimmed: an Earth Engine stack trace in a UI
    // helps nobody, and the first line is nearly always the useful part.
    error: String(error?.message || error).slice(0, 500),
    // Charged for what it managed to spend before failing. Earth Engine billed
    // those requests whether or not the job produced anything.
    cost_units: costUnits,
    finished_at: new Date().toISOString(),
    locked_by: null,
  }).eq('id', jobId)
}

/** Continuations one job may have; past this it is failed, not requeued. */
export const MAX_CONTINUATIONS = 40

export const NO_PROGRESS_ERROR = 'This job could not finish a single step within one run of the worker, '
  + 'so it was stopped rather than retried forever. Try fewer observations or fewer stages.'

/** How much of the work a checkpoint covers: stages finished plus dates sampled. */
export function checkpointProgress(checkpoint) {
  if (!checkpoint) return 0
  const dates = Object.values(checkpoint.datesDone || {})
    .reduce((n, list) => n + (Array.isArray(list) ? list.length : 0), 0)
  return (checkpoint.stagesDone || []).length + dates
}

/**
 * After a run paused at its time budget: continue, or fail because the run
 * made no headway (a single step bigger than a run would loop forever) or the
 * job has already been continued too often.
 */
export function continuationDecision(params, checkpoint) {
  const progress = checkpointProgress(checkpoint)
  const before = Number(params?.checkpoint_progress) || 0
  const continuations = (Number(params?.continuations) || 0) + 1
  if (progress <= before) return { fail: NO_PROGRESS_ERROR }
  if (continuations > MAX_CONTINUATIONS) return { fail: NO_PROGRESS_ERROR }
  return { progress, continuations }
}

/**
 * Put a running job back in the queue to continue from a checkpoint. Guarded
 * on 'running', so a job cancelled meanwhile stays cancelled.
 */
export async function requeueJob(jobId, { params, message }) {
  const client = db()
  const { error } = await client.from('ee_jobs').update({
    status: 'queued',
    params,
    message,
    locked_by: null,
  }).eq('id', jobId).eq('status', 'running')
  if (error) throw new QueueError(error.message, { status: 500 })
}

/** Was this job cancelled while it was running? Checked between stages. */
export async function isCancelled(jobId) {
  const client = adminClient()
  if (!client) return false
  const { data } = await client.from('ee_jobs').select('status').eq('id', jobId).maybeSingle()
  return data?.status === 'cancelled'
}

/**
 * The viewer a job should be resolved as: the member who submitted it.
 *
 * The worker holds the service role and no session, so without this it would
 * resolve a dataset source as nobody in particular — which, against a service
 * client that row-level security does not apply to, means as everybody. The
 * tier is read fresh rather than taken from the job, because a job can sit in
 * the queue longer than a membership lasts, and a dataset shared with members
 * should stop being readable when the membership does.
 */
export async function ownerViewer(job) {
  const client = adminClient()
  if (!client || !job?.user_id) return { userId: job?.user_id || null, tier: 'free' }
  const { data } = await client
    .from('profiles').select('tier, member_until').eq('user_id', job.user_id).maybeSingle()
  return { userId: job.user_id, tier: effectiveTier(data) }
}

/** A member's jobs, newest first. */
export async function listJobs(userId, { limit = 50, all = false, archived = false } = {}) {
  const client = db()
  let query = client.from('ee_jobs')
    .select('id, user_id, kind, title, params, status, progress, stage, message, '
      + 'estimated_units, cost_units, result_path, result_meta, error, created_at, started_at, finished_at, archived_at')
    .order('created_at', { ascending: false })
    .limit(Math.min(200, Math.max(1, limit)))
  if (!all) query = query.eq('user_id', userId)
  if (archived) {
    query = query.not('archived_at', 'is', null)
  } else {
    query = query.is('archived_at', null)
  }
  const { data, error } = await query
  if (error) throw new QueueError(error.message, { status: 500 })
  return data || []
}

/** The plan a job will follow, for the progress bar and the cost estimate. */
export function planFor(job) {
  const spec = job?.params || {}
  if (spec.kind === 'model') return modelPlan()
  return progressPlan(spec.stages || [], { points: spec.points || 0, dates: spec.dates || 1 })
}
