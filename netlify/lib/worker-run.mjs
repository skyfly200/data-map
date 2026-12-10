// Claim one queued job and run it to completion. Shared by ee-worker (the
// scheduled entry point, and the whole worker on Vercel) and
// ee-worker-background (Netlify, where scheduled functions stop at 30 seconds
// but background functions run for 15 minutes).
//
// One job per call on purpose: Earth Engine throttles a pile-up of concurrent
// requests, and scripts/ee_enrich.py found that the throttled failures show up
// as silently empty columns rather than as errors.

import { adminClient } from './auth.mjs'
import {
  claimNextJob, continuationDecision, failJob, finishJob, isCancelled, ownerViewer, planFor,
  reportProgress, requeueJob,
} from './job-queue.mjs'
import { explainEmpty, explainSelection, loadSource } from './job-source.mjs'
import { loadBaseline } from './baseline.mjs'
import { runModel, runPipeline, setActiveCredential } from './ee-runner.mjs'
import { loadCredential } from './ee-credentials.mjs'
import { readJson, uploadJson } from './datasets-store.mjs'
import { DATASETS_BUCKET, serviceClient } from './supabase-storage.mjs'
import { clusterFeatures } from './cluster.mjs'
import { persistModelContributions } from './model-persist.mjs'
import { notifyJobSettled } from './notify.mjs'
import { logCronRun } from './cron-jobs.mjs'
import { runAccessIngest } from './access-regions.mjs'
import { runGbifIngest } from './gbif-bulk.mjs'
import { resolveDataset } from './dataset-access.mjs'
import { describeStages } from './ee-pipeline.mjs'

const json = (body, status = 200) => new Response(JSON.stringify(body), {
  status, headers: { 'content-type': 'application/json' },
})

// Progress is written to the database, and a job over many dates would
// otherwise write hundreds of times. Only report when the bar has visibly
// moved, or when the stage changes.
// A report at least once a minute regardless, so a slow stage still refreshes
// locked_at and the page does not mistake it for a dead worker.
function throttled(jobId) {
  let lastFraction = -1
  let lastStage = null
  let lastAt = 0
  return async ({ fraction, stage, message }) => {
    const quiet = Date.now() - lastAt < 60_000
    if (stage === lastStage && fraction - lastFraction < 0.01 && fraction < 1 && quiet) return
    lastFraction = fraction
    lastStage = stage
    lastAt = Date.now()
    await reportProgress(jobId, { fraction, stage, message })
  }
}

/** Where a paused enrich job keeps its progress between runs. */
const checkpointPath = (job) => `jobs/${job.user_id}/${job.id}.checkpoint.json`

async function readCheckpoint(path) {
  const client = serviceClient()
  if (!client || !path) return null
  try {
    const { data, error } = await client.storage.from(DATASETS_BUCKET).download(path)
    if (error || !data) return null
    return JSON.parse(await data.text())
  } catch {
    return null
  }
}

async function removeCheckpoint(path) {
  const client = serviceClient()
  if (!client || !path) return
  try { await client.storage.from(DATASETS_BUCKET).remove([path]) } catch { /* best-effort */ }
}

/**
 * Run one queued job.
 *
 * `budgetMs` is how long this invocation may start new Earth Engine requests
 * for an enrich job, leaving headroom under the platform's own limit for the
 * request in flight and the write-back. A job that is not done by then saves a
 * checkpoint and goes back in the queue, and the next run continues it (the
 * background worker starts that run itself; see ee-worker-background).
 *
 * `limitMs` is when the platform kills the invocation. No Earth Engine request
 * is waited on past a few seconds before it, so a slow request pauses the job
 * instead of the function dying silently with the job still 'running'.
 * `inlineNote`, when set, says this run is in the 30-second scheduled function
 * rather than the background worker, and is added to a no-progress failure.
 */
export async function runOneJob({ budgetMs = 9 * 60 * 1000, limitMs = 0, inlineNote = '' } = {}) {
  const workerId = `${process.env.AWS_LAMBDA_LOG_STREAM_NAME || 'worker'}-${Date.now()}`
  const t0 = Date.now()
  const job = await claimNextJob(workerId)
  if (!job) return json({ ok: true, claimed: null, message: 'Nothing queued.' })

  const spec = job.params || {}
  let spent = 0
  const _jobStart = Date.now()
  console.log(`[ee-worker] starting job ${job.id} (kind: ${spec.kind || 'enrich'})`)

  try {
    // Region load: no Earth Engine, no observations source. Stops starting new
    // tiles ~40s before the 300s cap (the Vercel/inline ceiling); re-running continues (upserts are idempotent).
    if (spec.kind === 'access_ingest') {
      const onProgress = throttled(job.id)
      const result = await runAccessIngest({
        client: adminClient(), spec, userId: job.user_id, onProgress, deadlineMs: _jobStart + 250_000,
      })
      spent = job.estimated_units || 0
      await finishJob(job.id, { resultPath: null, costUnits: spent, meta: result })
      await notifyJobSettled({ ...job, status: 'succeeded', result_meta: result })
      await logCronRun(adminClient(), { jobId: 'ee-worker', status: 'ok', durationMs: Date.now() - t0, details: { jobId: job.id, kind: 'access_ingest', ...result } })
      return json({ ok: true, claimed: job.id, access: result })
    }

    // GBIF fungi into observations.geojson: no Earth Engine either. Same
    // deadline as a region load; past it nothing is written.
    if (spec.kind === 'gbif_ingest') {
      const result = await runGbifIngest({
        spec, readJson, uploadJson, fetchImpl: fetch, deadlineMs: _jobStart + 250_000, onProgress: throttled(job.id),
      })
      await finishJob(job.id, { resultPath: null, costUnits: 0, meta: result })
      await notifyJobSettled({ ...job, status: 'succeeded', result_meta: result })
      await logCronRun(adminClient(), { jobId: 'ee-worker', status: 'ok', durationMs: Date.now() - t0, details: { jobId: job.id, kind: 'gbif_ingest', added: result.added, written: result.written } })
      return json({ ok: true, claimed: job.id, gbif: result })
    }

    // A job queued on the member's own project must run there. If the credential
    // has since been revoked, fail rather than fall back to the shared account:
    // its quota check skipped the shared monthly cap.
    if (spec.own_project) {
      const credential = await loadCredential(adminClient(), job.user_id)
      if (!credential) throw new Error('This job was queued on your own Earth Engine project, but that credential is no longer stored. Add it again and resubmit.')
      setActiveCredential(credential)
    } else {
      setActiveCredential(null)
    }
    // Resolved as the member who submitted it, not as the worker. The worker's
    // client is the service role, which row-level security does not apply to,
    // so a dataset source has to be checked here or not at all — and the check
    // is re-run rather than trusted from submission time, because a job can
    // outlive the access that queued it.
    const features = await loadSource(spec.source, {
      client: adminClient(),
      viewer: await ownerViewer(job),
    })
    const allFeatures = features
    const filteredFeatures = spec.preciseOnly
      ? features.filter((f) => f.properties?.location_precision === 'precise')
      : features
    if (spec.preciseOnly && filteredFeatures.length < allFeatures.length) {
      console.log(`[ee-worker] precise_only: kept ${filteredFeatures.length}/${allFeatures.length} features`)
    }
    const usedFeatures = filteredFeatures.length ? filteredFeatures : features

    if (!usedFeatures.length) {
      let msg
      if (spec.source?.type === 'dataset') {
        msg = `Dataset "${spec.source.slug}" exists but contains no observations.`
      } else {
        const baseline = await loadBaseline()
        const breakdown = explainSelection(baseline?.features || [], spec.source)
        msg = explainEmpty(spec.source, {
          total: (baseline?.features || []).length,
          inBounds: breakdown.inBounds,
          inDates: breakdown.inDates,
        })
      }
      throw new Error(msg)
    }

    // Cancelling is a member writing to their own row; the worker notices here
    // and between stages rather than being interrupted.
    if (await isCancelled(job.id)) return json({ ok: true, claimed: job.id, cancelled: true })

    const onProgress = throttled(job.id)

    // A model job produces a raster — a fitted suitability surface — not a table
    // of sampled points. Its result is a tile template stored in result_meta;
    // there is no GeoJSON file to write.
    if (spec.kind === 'model') {
      const { template, meta } = await runModel({ spec, features: usedFeatures, onProgress })
      spent = job.estimated_units || 0
      await finishJob(job.id, { resultPath: null, costUnits: spent, meta: { ...meta, template } })
      try { await persistModelContributions(adminClient(), job.id, meta) } catch { /* best-effort */ }
      // The member has almost certainly left the page by now; let them know.
      await notifyJobSettled({ ...job, status: 'succeeded', result_meta: { ...meta, template } })
      console.log(`[ee-worker] model job ${job.id} succeeded in ${Date.now() - _jobStart}ms (presences: ${meta.presences})`)
      await logCronRun(adminClient(), { jobId: 'ee-worker', status: 'ok', durationMs: Date.now() - t0, details: { jobId: job.id, kind: 'model', presences: meta.presences } })
      return json({ ok: true, claimed: job.id, model: true, presences: meta.presences })
    }

    const plan = planFor(job)
    const checkpoint = await readCheckpoint(spec.checkpoint_path)
    const result = await runPipeline({
      spec, features, plan, onProgress, checkpoint, deadline: _jobStart + budgetMs,
      // Room under the kill for the checkpoint upload and the requeue.
      hardDeadline: limitMs ? t0 + limitMs - 5_000 : 0,
    })

    if (result.paused) {
      const decision = continuationDecision(spec, result.checkpoint)
      if (decision.fail) throw new Error(inlineNote ? `${decision.fail} ${inlineNote}` : decision.fail)
      const path = checkpointPath(job)
      await uploadJson(path, result.checkpoint, 'application/json')
      await requeueJob(job.id, {
        params: {
          ...spec,
          checkpoint_path: path,
          checkpoint_progress: decision.progress,
          continuations: decision.continuations,
        },
        message: 'Continuing in the next run…',
      })
      console.log(`[ee-worker] job ${job.id} paused in ${result.stage} after ${Date.now() - _jobStart}ms; requeued`)
      return json({ ok: true, claimed: job.id, paused: true, stage: result.stage })
    }
    spent = job.estimated_units || 0

    // Re-cluster using enriched columns so spatial groups reflect environmental
    // similarity rather than just proximity.
    const enriched = clusterFeatures(result.features)

    // Written under the job id, so a result is always traceable to the run that
    // produced it and two jobs cannot overwrite each other.
    const resultPath = `jobs/${job.user_id}/${job.id}.geojson`
    await uploadJson(resultPath, { type: 'FeatureCollection', features: enriched })

    // When the source was a saved dataset, write the enriched version back so the
    // map and any future model job read enriched data rather than the raw import.
    // The file is the row's own path, and only a fetched species file: a dataset
    // slug is not a file name, and writing to species/<slug> could replace an
    // unrelated shared file. Uploads and job results keep their raw copy.
    if (spec.source?.type === 'dataset' && spec.source?.slug) {
      try {
        const row = await resolveDataset({
          client: adminClient(), slug: spec.source.slug, viewer: await ownerViewer(job),
        })
        if (row.owner_id === job.user_id && String(row.path || '').startsWith('species/')) {
          await uploadJson(row.path, { type: 'FeatureCollection', features: enriched })
        }
      } catch (e) {
        console.warn(`[ee-worker] dataset write-back skipped for ${spec.source.slug}:`, String(e))
      }
    }

    const meta = {
      features: result.features.length,
      sampled: result.sampled,
      bands: result.bands,
      stages: spec.stages,
      // Each step's name, source and columns, so a dataset saved from this job
      // can show how it was enriched without knowing the current catalogue.
      steps: describeStages(spec.stages),
      skipped: result.skipped,
    }
    await finishJob(job.id, { resultPath, costUnits: spent, meta })
    await removeCheckpoint(spec.checkpoint_path)
    await notifyJobSettled({ ...job, status: 'succeeded', result_meta: meta })
    console.log(`[ee-worker] job ${job.id} succeeded in ${Date.now() - _jobStart}ms (features: ${result.features.length})`)
    await logCronRun(adminClient(), { jobId: 'ee-worker', status: 'ok', durationMs: Date.now() - t0, details: { jobId: job.id, kind: 'enrich', features: result.features.length, inline: Boolean(inlineNote) } })
    return json({ ok: true, claimed: job.id, features: result.features.length })
  } catch (err) {
    // Charged for what it spent before breaking: Earth Engine billed those
    // requests whether or not anything came back.
    console.error(`[ee-worker] job ${job.id} failed after ${Date.now() - _jobStart}ms:`, err?.message || err)
    await failJob(job.id, err, { costUnits: spent })
    await removeCheckpoint(spec.checkpoint_path)
    await notifyJobSettled({ ...job, status: 'failed', error: String(err?.message || err) })
    await logCronRun(adminClient(), { jobId: 'ee-worker', status: 'error', durationMs: Date.now() - t0, details: { jobId: job.id, error: String(err?.message || err), inline: Boolean(inlineNote) } })
    return json({ ok: false, claimed: job.id, error: String(err.message || err) }, 200)
  } finally {
    setActiveCredential(null)
  }
}

