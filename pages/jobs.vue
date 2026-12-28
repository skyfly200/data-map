<template>
  <div class="jobs">
    <div class="head">
      <div>
        <h2>Enrich &amp; Model</h2>
        <p class="sub">
          Add terrain, climate, and vegetation data to your observations (enrichment), then
          optionally train a habitat suitability model. Jobs run on the server — you can leave
          this page and come back.
        </p>
      </div>
      <!-- Inside ClientOnly with everything else that depends on the session:
           the server has no token to read a tier from, so rendering this during
           SSR guarantees a hydration mismatch. -->
      <ClientOnly>
        <span v-if="membership.configured && membership.isMember.value"
              class="tier-badge" :class="membership.tier.value">
          {{ membership.label.value }}
        </span>
      </ClientOnly>
    </div>

    <ClientOnly>
      <!-- Signed out, or dues not paid: say which, and what to do about it.
           With no Supabase at all there are no accounts to be a member of and
           the app is open, so the form is shown rather than a gate nobody can
           get past. -->
      <div v-if="membership.configured && !membership.isAuthed.value" class="gate">
        <p>Pipeline jobs are a membership benefit.</p>
        <NuxtLink to="/login" class="btn primary">Sign in</NuxtLink>
      </div>

      <div v-else-if="membership.configured && !membership.isMember.value" class="gate">
        <p v-if="lapsed">
          Your membership lapsed on {{ fmtDate(membership.lapsesAt.value) }}. Renew it to run jobs.
        </p>
        <p v-else>Running pipeline jobs is a benefit of Front Range Mycological Society membership.</p>
        <!-- A tier change only reaches the browser at the next token refresh,
             so someone who has just paid would otherwise see this and think it
             had not worked. -->
        <button class="btn" :disabled="rechecking" @click="recheck">
          {{ rechecking ? 'Checking…' : 'Just joined? Check again' }}
        </button>
      </div>

      <template v-else>
        <!-- ── Submit ─────────────────────────────────────────────────── -->
        <section class="panel">
          <div class="workflow-hint">
            <NuxtLink to="/data" class="step">1. Add observations</NuxtLink>
            <span class="step-arrow">→</span>
            <span class="step active">2. Enrich with environment data</span>
            <span class="step-arrow">→</span>
            <NuxtLink to="/modeling/maxent" class="step">3. Train habitat model</NuxtLink>
          </div>

          <h3>New job</h3>

          <div class="row">
            <label>What to do</label>
            <div class="sources">
              <label class="pick">
                <input v-model="form.jobKind" type="radio" value="enrich" />
                <span>Add environment data to observations</span>
              </label>
              <label class="pick">
                <input v-model="form.jobKind" type="radio" value="model" />
                <span>Train a suitability model</span>
              </label>
              <label class="pick">
                <input v-model="form.jobKind" type="radio" value="enrich_model" />
                <span>Add environment data, then model automatically</span>
              </label>
            </div>
          </div>
          <p v-if="form.jobKind === 'enrich'" class="hint">
            Samples terrain, climate, and vegetation values at each observation point.
            The result is a richer dataset you can analyze or use to train a habitat model.
          </p>
          <p v-if="form.jobKind === 'model'" class="hint">
            Trains a MaxEnt habitat suitability model from an already-enriched dataset and
            draws a suitability surface across the region. Requires a dataset that has
            already been enriched — use "Add environment data" first if you haven't yet.
          </p>
          <p v-else-if="form.jobKind === 'enrich_model'" class="hint">
            Enriches observations with environment layers, then automatically trains a
            suitability model. The best predictors are selected automatically.
          </p>

          <div class="row">
            <label for="job-title">Name</label>
            <input id="job-title" v-model="form.title" type="text" placeholder="Autumn foray, Front Range" />
          </div>

          <!-- Running a job over a previous job's output is what makes these
               compose: enrich a set, save it, enrich the result differently. -->
          <div class="row">
            <label>Observations</label>
            <div class="sources">
              <label class="pick">
                <input v-model="form.sourceType" type="radio" value="bbox" />
                <span>Filter by area &amp; date</span>
              </label>
              <label class="pick" :class="{ disabled: !sourceChoices.length }">
                <input v-model="form.sourceType" type="radio" value="dataset"
                       :disabled="!sourceChoices.length" />
                <span>Use a saved dataset</span>
              </label>
              <label class="pick">
                <input v-model="form.sourceType" type="radio" value="ee_asset" />
                <span>Import from Earth Engine</span>
              </label>
            </div>
          </div>

          <template v-if="form.sourceType === 'ee_asset'">
            <div class="row">
              <label for="ee-asset-path">Asset path</label>
              <input id="ee-asset-path" v-model="form.assetPath" type="text"
                     placeholder="users/username/my-collection  or  projects/my-project/assets/…" />
            </div>
            <p class="hint">
              The asset ID shown in the Earth Engine Code Editor under Assets. Must be a FeatureCollection or Table.
            </p>
            <div class="row two">
              <label class="stack">
                <span>Name (optional)</span>
                <input v-model="form.assetTitle" type="text" placeholder="My EE Dataset" />
              </label>
              <label class="stack">
                <span>Visibility</span>
                <select v-model="form.assetVisibility">
                  <option v-for="v in datasetsApi.visibilities" :key="v" :value="v">
                    {{ VISIBILITY_LABELS[v] }}
                  </option>
                </select>
              </label>
            </div>
          </template>

          <template v-if="form.sourceType === 'dataset'">
            <div class="row">
              <label for="job-dataset">Dataset</label>
              <select id="job-dataset" v-model="form.datasetSlug">
                <option value="" disabled>Choose one…</option>
                <option v-for="d in sourceChoices" :key="d.id" :value="d.slug">
                  {{ d.title }}{{ d.feature_count ? ` · ${d.feature_count.toLocaleString()} points` : '' }}
                </option>
              </select>
            </div>
            <p class="hint">
              The dataset's own points and dates are used as they are. Area,
              dates and taxon do not apply — those chose the points in the first
              place.
            </p>
          </template>

          <template v-else>
            <div class="row">
              <label>Area</label>
              <div class="bbox">
                <label class="mini">N <input v-model.number="form.north" type="number" step="0.1" /></label>
                <label class="mini">S <input v-model.number="form.south" type="number" step="0.1" /></label>
                <label class="mini">W <input v-model.number="form.west" type="number" step="0.1" /></label>
                <label class="mini">E <input v-model.number="form.east" type="number" step="0.1" /></label>
              </div>
            </div>
            <p class="hint">
              <button class="linkish" @click="useMapView">Use the current map view</button>
            </p>

            <div class="row two">
              <label class="stack">
                <span>From</span>
                <input v-model="form.dateFrom" type="date" />
              </label>
              <label class="stack">
                <span>To</span>
                <input v-model="form.dateTo" type="date" />
              </label>
            </div>

            <!-- Picked from what the dataset carries, rather than typed.
                 Free text is how somebody asks for a genus a dataset has no
                 column for and is told their area is empty. -->
            <div class="row">
              <label for="job-taxon">Taxon</label>
              <div class="taxon-field">
                <select id="job-taxon" v-model="taxonChoice">
                  <option value="">Any — every observation in the area</option>
                  <optgroup v-for="rank in datasetRanks" :key="rank.key" :label="rank.label">
                    <option v-for="t in rank.taxa.slice(0, TAXON_CAP)" :key="`${rank.key}:${t.name}`"
                            :value="t.name">
                      {{ t.name }} ({{ t.count.toLocaleString() }})
                    </option>
                  </optgroup>
                  <option value="__custom">Custom…</option>
                </select>
                <input v-if="taxonChoice === '__custom'" v-model="form.taxon" type="text"
                       class="taxon-custom" placeholder="A genus, family or order" />
              </div>
            </div>
            <p v-if="taxonNote" class="hint" :class="{ warn: taxonUnknown }">{{ taxonNote }}</p>
          </template>

          <div v-if="form.jobKind === 'model'" class="row">
            <label>Environment variables</label>
            <div class="stages">
              <label v-for="p in predictorList" :key="p.key" class="stage">
                <input type="checkbox" :value="p.key" v-model="form.predictors" />
                <span><strong>{{ p.label }}</strong></span>
              </label>
            </div>
          </div>

          <template v-else-if="form.jobKind === 'enrich_model'">
            <div class="row steps">
              <label>Enrichment steps</label>
              <EnrichStepPicker v-model="form.stages" />
            </div>
            <div class="row">
              <label>Region</label>
              <div class="bbox">
                <label class="mini">N <input v-model.number="form.modelNorth" type="number" step="0.1" /></label>
                <label class="mini">S <input v-model.number="form.modelSouth" type="number" step="0.1" /></label>
                <label class="mini">W <input v-model.number="form.modelWest" type="number" step="0.1" /></label>
                <label class="mini">E <input v-model.number="form.modelEast" type="number" step="0.1" /></label>
              </div>
            </div>
            <p class="hint">
              The model will auto-select the best predictors from the enriched columns
              via a scout run, then project suitability across this region.
            </p>
          </template>

          <div v-else class="row steps">
            <label>Enrichment steps</label>
            <EnrichStepPicker v-model="form.stages" />
          </div>

          <div v-if="form.jobKind === 'model'" class="row">
            <label>Options</label>
            <label class="pick">
              <input type="checkbox" v-model="form.autoOptimize" />
              <span>Auto-select predictors (scout model)</span>
            </label>
          </div>

          <p v-if="submitError" class="msg error">{{ submitError }}</p>
          <p v-if="submitNote" class="msg ok">{{ submitNote }}</p>

          <div class="actions">
            <button class="btn primary" :disabled="jobsApi.submitting.value || !canSubmit"
                    @click="onSubmit">
              {{ jobsApi.submitting.value ? 'Starting…' : (form.jobKind === 'model' ? 'Train model' : form.jobKind === 'enrich_model' ? 'Enrich & model' : 'Start enrichment') }}
            </button>
            <span v-if="form.jobKind === 'model' && form.predictors.length < MIN_PREDICTORS" class="hint">
              Pick at least {{ MIN_PREDICTORS }} environment variables.
            </span>
            <span v-else-if="form.jobKind !== 'model' && !form.stages.length" class="hint">Pick at least one enrichment step.</span>
            <span v-if="pendingAutoModel.enrichJobId" class="hint ok">
              Enrichment queued — model will submit automatically when it completes.
            </span>
            <span v-else-if="form.sourceType === 'dataset' && !form.datasetSlug" class="hint">
              Choose a dataset.
            </span>
            <span v-else-if="form.sourceType === 'ee_asset' && !form.assetPath" class="hint">
              Enter an Earth Engine asset path.
            </span>
          </div>
        </section>

        <!-- ── The queue ──────────────────────────────────────────────── -->
        <section class="panel">
          <div class="panel-head">
            <h3>Your jobs</h3>
            <div class="head-actions">
              <button class="linkish" :disabled="jobsApi.loading.value" @click="jobsApi.refresh()">Refresh</button>
              <button v-if="archivableJobs.length" class="linkish muted" :disabled="archiving" @click="onArchiveAll">
                {{ archiving ? 'Archiving…' : `Archive all (${archivableJobs.length})` }}
              </button>
            </div>
          </div>

          <p v-if="jobsApi.error.value" class="msg error">{{ jobsApi.error.value }}</p>
          <p v-else-if="!jobsApi.jobs.value.length" class="msg">Nothing submitted yet.</p>

          <ul v-else class="job-list">
            <li v-for="job in jobsApi.jobs.value" :key="job.id" class="job" :class="job.status">
              <div class="job-top">
                <span class="status" :class="job.status">{{ statusLabel(job) }}</span>
                <strong class="job-name">{{ job.title || describe(job) }}</strong>
                <span class="when">{{ fmtWhen(job.created_at) }}</span>
              </div>

              <p v-if="isModel(job)" class="job-meta">
                {{ (job.result_meta?.presences || job.params?.points || 0).toLocaleString() }} presences ·
                {{ (job.params?.predictors || []).length }} predictors ·
                {{ job.cost_units || job.estimated_units || 0 }} units
                <template v-if="job.status === 'succeeded'"> · <span class="cv" :class="cvGrade(job)">{{ cvNote(job) }}</span></template>
              </p>
              <p v-else class="job-meta">
                {{ (job.params?.points || 0).toLocaleString() }} points ·
                {{ (job.params?.stages || []).length }} layers ·
                {{ job.cost_units || job.estimated_units || 0 }} units
              </p>

              <!-- Progress is written by the worker as each stage advances, so
                   a ten-minute job visibly moves rather than looking stuck. -->
              <div v-if="running(job)" class="bar" :aria-label="`${Math.round(job.progress * 100)}%`">
                <div class="fill" :style="{ width: `${Math.max(2, job.progress * 100)}%` }"></div>
                <span class="bar-text">{{ job.message || 'Working…' }} {{ Math.round(job.progress * 100) }}%</span>
              </div>

              <p v-if="job.status === 'failed'" class="msg error">{{ job.error }}</p>

              <p v-if="job.status === 'succeeded' && skippedNote(job)" class="msg warn">
                {{ skippedNote(job) }}
              </p>

              <!-- One main action per state, shown; the rest wait behind ⋯ so a
                   page of finished jobs is not a wall of buttons. Export stays
                   out because its panel is itself a menu, and a menu inside a
                   menu is one you cannot close on a phone. -->
              <div class="job-actions">
                <template v-if="job.status === 'succeeded' && isModel(job)">
                  <button class="btn small primary" :disabled="opening === job.id" @click="openModelOnMap(job)">
                    {{ opening === job.id ? 'Loading…' : 'View suitability on map' }}
                  </button>
                  <ModelExportMenu :region="job.result_meta?.region || job.params?.region || null"
                                   :get-url="(scale) => jobsApi.modelDownloadUrl(job, scale)" />
                  <span v-if="modelAge(job)" class="saved-as">Fitted {{ modelAge(job) }}</span>
                </template>
                <template v-else-if="job.status === 'succeeded'">
                  <button class="btn small primary"
                          :disabled="opening === job.id" @click="openOnMap(job)">
                    {{ opening === job.id ? 'Loading…' : 'Open on map' }}
                  </button>
                  <!-- Fetched on demand, so opening the menu on a page of
                       finished jobs does not download every one of them. -->
                  <ExportMenu :source="() => jobsApi.fetchResult(job)"
                              :total="job.result_meta?.features || job.params?.points || 0"
                              :name="job.title || 'job result'"
                              subtitle="enriched by this job" />
                  <span v-if="savedFrom(job)" class="saved-as">
                    Saved as <strong>{{ savedFrom(job).title }}</strong>
                  </span>
                </template>
                <button v-if="running(job)" class="btn small" @click="jobsApi.cancel(job.id)">Cancel</button>
                <ActionMenu v-if="!running(job)" class="end" :title="`More for ${job.title || 'this job'}`">
                  <template v-if="job.status === 'succeeded' && !isModel(job)">
                    <button class="mi" :disabled="opening === job.id" @click="openOnCharts(job)">Open on charts</button>
                    <button v-if="!savedFrom(job)" class="mi" @click="startSave(job)">Save as dataset…</button>
                    <hr class="mi-sep" />
                  </template>
                  <button class="mi" @click="onArchiveJob(job)">Archive</button>
                </ActionMenu>
              </div>

              <!-- Naming it is the whole step, so it is one field and a button
                   rather than a dialog. Visibility defaults to private and is
                   only offered as a change from that. -->
              <div v-if="saving.job === job.id" class="save-form">
                <label class="stack">
                  <span>Name this dataset</span>
                  <input v-model="saving.title" type="text" placeholder="Autumn 2026, enriched"
                         @keyup.enter="confirmSave" />
                </label>
                <label class="stack">
                  <span>Who can use it</span>
                  <select v-model="saving.visibility">
                    <option v-for="v in datasetsApi.visibilities" :key="v" :value="v">
                      {{ VISIBILITY_LABELS[v] }}
                    </option>
                  </select>
                </label>
                <div class="actions">
                  <button class="btn small primary" :disabled="saving.busy || !saving.title.trim()"
                          @click="confirmSave">
                    {{ saving.busy ? 'Saving…' : 'Save' }}
                  </button>
                  <button class="btn small" @click="saving.job = ''">Cancel</button>
                </div>
                <p v-if="saving.error" class="msg error">{{ saving.error }}</p>
              </div>
            </li>
          </ul>
        </section>

        <!-- ── Archive ───────────────────────────────────────────────── -->
        <section class="panel archive-panel">
          <button class="archive-toggle" @click="toggleArchive">
            <span class="toggle-icon">{{ showArchive ? '▾' : '▸' }}</span>
            Archive
            <span v-if="archivedJobs.length" class="archive-count">{{ archivedJobs.length }}</span>
          </button>
          <div v-if="showArchive" class="archive-body">
            <p v-if="archiveLoading" class="msg">Loading…</p>
            <p v-else-if="!archivedJobs.length" class="msg muted">No archived jobs yet.</p>
            <ul v-else class="job-list">
              <li v-for="job in archivedJobs" :key="job.id" class="job archived">
                <div class="job-top">
                  <span class="status" :class="job.status">{{ statusLabel(job) }}</span>
                  <strong class="job-name">{{ job.title || describe(job) }}</strong>
                  <span class="when">{{ fmtWhen(job.created_at) }}</span>
                </div>
                <p v-if="isModel(job)" class="job-meta">
                  {{ (job.result_meta?.presences || job.params?.points || 0).toLocaleString() }} presences ·
                  {{ (job.params?.predictors || []).length }} predictors ·
                  {{ job.cost_units || job.estimated_units || 0 }} units
                </p>
                <p v-else class="job-meta">
                  {{ (job.params?.points || 0).toLocaleString() }} points ·
                  {{ (job.params?.stages || []).length }} layers ·
                  {{ job.cost_units || job.estimated_units || 0 }} units
                </p>
                <div class="job-actions">
                  <button class="btn small" @click="onUnarchive(job)">Restore</button>
                </div>
              </li>
            </ul>
          </div>
        </section>

        <!-- ── Saved datasets ─────────────────────────────────────────── -->
        <section class="panel">
          <div class="panel-head">
            <h3>Your datasets</h3>
            <button class="linkish" :disabled="datasetsApi.loading.value"
                    @click="datasetsApi.refresh()">Refresh</button>
          </div>

          <div class="job-actions">
            <input type="file" accept=".csv,.json,.geojson,text/csv,application/geo+json,application/json"
                   :disabled="uploading" @change="onUploadFile" />
            <span class="when">{{ uploading ? 'Uploading…' : 'Upload your own observations (CSV or GeoJSON, max 3 MB)' }}</span>
          </div>
          <p v-if="uploadMsg" class="msg">{{ uploadMsg }}</p>

          <p v-if="datasetsApi.error.value" class="msg error">{{ datasetsApi.error.value }}</p>
          <p v-else-if="!datasetsApi.datasets.value.length" class="msg">
            No saved datasets yet. When a job finishes, you can save its results as a
            dataset and re-use it as the starting point for another job.
          </p>

          <ul v-else class="ds-list">
            <li v-for="d in datasetsApi.datasets.value" :key="d.id" class="ds">
              <div class="ds-top">
                <NuxtLink :to="`/datasets/${encodeURIComponent(d.slug)}`" class="ds-title">{{ d.title }}</NuxtLink>
                <span class="vis-badge" :class="d.visibility">{{ VISIBILITY_LABELS[d.visibility] }}</span>
                <span class="when">{{ fmtWhen(d.created_at) }}</span>
              </div>
              <p class="ds-meta">
                <code>{{ d.slug }}</code>
                <template v-if="d.feature_count"> · {{ d.feature_count.toLocaleString() }} points</template>
              </p>
              <div class="job-actions">
                <button class="btn small primary" @click="router.push(`/map?dataset=${encodeURIComponent(d.slug)}`)">Open on map</button>
                <!-- Read through the datasets function rather than from
                     storage, so a dataset shared with this member exports the
                     same way one of their own does. -->
                <ExportMenu :source="() => datasetsApi.fetchGeojson(d.slug)"
                            :total="d.feature_count || 0" :name="d.title" />
                <ActionMenu class="end" :title="`More for ${d.title}`">
                  <button class="mi" @click="useAsSource(d)">Run a job on it</button>
                  <button class="mi" @click="openDatasetOnCharts(d)">Open on charts</button>
                  <NuxtLink :to="`/datasets/${encodeURIComponent(d.slug)}`" class="mi">Details</NuxtLink>
                  <hr class="mi-sep" />
                  <div class="mi-label">Who can use it</div>
                  <button v-for="v in datasetsApi.visibilities" :key="v" class="mi"
                          :class="{ on: d.visibility === v }" :aria-pressed="d.visibility === v"
                          @click="d.visibility !== v && setVisibility(d, v)">
                    {{ VISIBILITY_LABELS[v] }}
                  </button>
                  <hr class="mi-sep" />
                  <button class="mi danger" @click="removeDataset(d)">Delete…</button>
                </ActionMenu>
              </div>
            </li>
          </ul>
        </section>

        <!-- ── Notifications ──────────────────────────────────────────────
             A job runs after this tab is closed, so this is how a member hears
             it finished. Each channel only shows once the deployment has it
             configured. -->
        <section v-if="notify.emailAvailable.value || notify.pushAvailable.value" class="panel">
          <h3>Notifications</h3>
          <p class="sub">Tell me when a job finishes, so you don't have to keep this page open.</p>

          <label v-if="notify.emailAvailable.value" class="notif-row">
            <input type="checkbox" :checked="notify.emailOn.value" :disabled="notify.busy.value"
                   @change="notify.setEmail($event.target.checked)" />
            <span><strong>Email me</strong> at my account address when a job finishes or fails.</span>
          </label>

          <label v-if="notify.pushAvailable.value" class="notif-row">
            <input type="checkbox" :checked="notify.pushOn.value" :disabled="notify.busy.value"
                   @change="$event.target.checked ? notify.enablePush() : notify.disablePush()" />
            <span><strong>Push a notification</strong> to this browser when a job settles.</span>
          </label>

          <p v-if="notify.error.value" class="msg error">{{ notify.error.value }}</p>
        </section>
      </template>
    </ClientOnly>
  </div>
</template>

<script setup lang="ts">
import { computed, reactive, ref, watch, onMounted } from 'vue'
import { STAGES } from '~/netlify/lib/ee-pipeline.mjs'
import {
  MAXENT_PREDICTORS, PREDICTOR_KEYS, DEFAULT_PREDICTORS, MIN_PREDICTORS,
} from '~/netlify/lib/maxent.mjs'
import { VISIBILITY_LABELS } from '~/composables/useDatasets'
import { countForTaxon, datasetHasTaxon } from '~/netlify/lib/dataset-taxa.mjs'
useHead({ title: 'Jobs · Nexstrata' })

const membership = useMembership()
const jobsApi = useEeJobs()
const datasetsApi = useDatasets()

const uploading = ref(false)
const uploadMsg = ref('')
async function onUploadFile(ev: Event) {
  const input = ev.target as HTMLInputElement
  const file = input.files?.[0]
  if (!file) return
  uploading.value = true
  uploadMsg.value = ''
  try {
    const { dataset, skipped } = await datasetsApi.importFile(file)
    uploadMsg.value = `Saved "${dataset.title}" (${(dataset.feature_count || 0).toLocaleString()} points)${skipped ? `; ${skipped} rows skipped` : ''}.`
  } catch (e: any) {
    uploadMsg.value = e?.message || 'Upload failed.'
  } finally {
    uploading.value = false
    input.value = ''
  }
}
const { addInlineDataset } = useObservations()
const modelOverlay = useModelOverlay()
const notify = usePushNotifications()
const router = useRouter()
const route = useRoute()

const enrichSteps = useEnrichSteps()
// The predictors a suitability model may use — the registry's labels, no Earth
// Engine builders, so this is safe on the client.
const predictorList = PREDICTOR_KEYS.map((key) => ({ key, label: MAXENT_PREDICTORS[key].label }))

/** A model job carries a suitability template rather than a feature collection. */
const isModel = (job) => job?.params?.kind === 'model' || Boolean(job?.result_meta?.template)

// ─── The taxon field ─────────────────────────────────────────────────────────
// Offered from the dataset in the browser, which is the dataset a bbox job is
// matched against. That is what makes the list trustworthy: every name in it
// selects records, because it was counted from the records it selects.

/** Per rank, so one runaway rank cannot make the list unusable. */
const TAXON_CAP = 150

/**
 * The taxa the baseline carries, from the server.
 *
 * Not computed from the dataset in the browser: this page does not load it, and
 * loading fifty megabytes of GeoJSON to populate a dropdown is not a trade worth
 * making. The server counts the same baseline a bbox job is matched against,
 * which is what makes a name in this list one that selects records.
 */
const datasetRanks = ref([])
const datasetTotal = ref(0)
onMounted(async () => {
  try {
    const res = await fetch('/.netlify/functions/observations?summary=taxa')
    const body = await res.json()
    if (body?.ok) {
      datasetRanks.value = (body.ranks || []).map((r) => ({
        ...r,
        taxa: [...(r.taxa || [])].sort((a, b) => a.name.localeCompare(b.name)),
      }))
      datasetTotal.value = body.total || 0
    }
  } catch {
    // The field falls back to being free text, which is what it was. Worse
    // than the picker and better than a page that will not render.
  }
})

/**
 * What the dropdown is set to: '' for any, '__custom' for the free-text box, or
 * a name from the dataset.
 *
 * Kept beside form.taxon rather than being it, because "custom" is a state of
 * the control and not a taxon. Writing through to form.taxon is what the rest
 * of the page and the request actually read.
 */
// "Custom" needs a state of its own. Derived only from form.taxon, choosing it
// while a known name was in the box read straight back as that name, the select
// snapped shut and the text field never appeared.
const taxonCustom = ref(false)

const taxonChoice = computed({
  get: () => {
    if (taxonCustom.value) return '__custom'
    if (!form.taxon) return ''
    // A name the dataset does not carry puts the control in custom mode on its
    // own, so a taxon restored from a previous job is still editable.
    return datasetHasTaxon(datasetRanks.value, form.taxon) ? form.taxon : '__custom'
  },
  set: (v) => {
    if (v === '__custom') { taxonCustom.value = true; return }
    taxonCustom.value = false
    form.taxon = v
  },
})

const taxonCount = computed(() => countForTaxon(datasetRanks.value, form.taxon))
// A name the dataset does not carry is the failure this field exists to
// prevent, so it is said before the job is queued rather than after.
const taxonUnknown = computed(() => Boolean(form.taxon.trim()) && !taxonCount.value)
const taxonNote = computed(() => {
  if (!form.taxon.trim()) return ''
  if (taxonUnknown.value) {
    return `Nothing in the loaded dataset matches "${form.taxon.trim()}", so this job would `
      + 'select no observations. Pick a name from the list, or clear it to enrich the whole area.'
  }
  return `${taxonCount.value.toLocaleString()} observations in the dataset carry that name, `
    + 'before the area and dates narrow it.'
})

const form = reactive({
  title: '',
  jobKind: 'enrich',
  sourceType: 'bbox',
  datasetSlug: '',
  assetPath: '',
  assetTitle: '',
  assetVisibility: 'private',
  north: 40.5, south: 39.2, west: -106.2, east: -104.8,
  // Separate region bounds for the model surface in enrich_model mode.
  modelNorth: 40.5, modelSouth: 39.2, modelWest: -106.2, modelEast: -104.8,
  dateFrom: '', dateTo: '', taxon: '',
  // The member's own default set, or the standard one.
  stages: [...enrichSteps.myDefault.value],
  predictors: [...DEFAULT_PREDICTORS],
  autoOptimize: true,
})

// Tracks a pending auto-model submission: after an enrich_model enrich job
// succeeds, the saved dataset is used as source for a model job with autoOptimize.
const pendingAutoModel = reactive<{ enrichJobId: string; modelSpec: Record<string, any> | null }>({ enrichJobId: '', modelSpec: null })

/** Datasets this member may run a job over: their own, plus anything shared. */
const sourceChoices = computed(() => datasetsApi.available.value)

const canSubmit = computed(() => {
  // A model needs its predictors; enrich and enrich_model need layers.
  if (form.jobKind === 'model') {
    if (form.predictors.length < MIN_PREDICTORS) return false
  } else if (!form.stages.length) {
    return false
  }
  if (form.sourceType === 'dataset') return Boolean(form.datasetSlug)
  if (form.sourceType === 'ee_asset') return Boolean(form.assetPath && form.assetPath.trim())
  return true
})

const submitError = ref('')
const submitNote = ref('')
const opening = ref('')
const rechecking = ref(false)

const lapsed = computed(() => {
  const at = membership.lapsesAt.value
  return at && at < new Date()
})

const running = (job) => job.status === 'queued' || job.status === 'running'

function statusLabel(job) {
  if (job.status === 'queued') return 'Queued'
  if (job.status === 'running') return 'Running'
  if (job.status === 'succeeded') return 'Done'
  if (job.status === 'cancelled') return 'Cancelled'
  return 'Failed'
}

function describe(job) {
  const p = job.params || {}
  const where = p.source?.type === 'dataset' ? p.source.slug : 'area'
  if (isModel(job)) return `Suitability from ${p.predictors?.length || 0} predictors over ${where}`
  return `${p.stages?.length || 0} layers over ${where}`
}

/** The cross-validation score of a finished model, read for the member. */
function cvNote(job) {
  const cv = job.result_meta?.cv
  if (!cv) return 'not scored (too few presences)'
  return `AUC ${cv.auc.toFixed(2)} (${cv.grade}, ${cv.folds}-fold spatial CV ±${cv.sd.toFixed(2)})`
}

/** A class for colouring the score by how trustworthy it is. */
function cvGrade(job) {
  return job.result_meta?.cv?.grade || 'none'
}

/** How long ago a model's surface was fitted, since its map id will not last. */
function modelAge(job) {
  const at = job.result_meta?.mintedAt
  if (!at) return ''
  const d = new Date(at)
  if (!Number.isFinite(d.getTime())) return ''
  const hours = Math.floor((Date.now() - d.getTime()) / 3600000)
  if (hours < 1) return 'just now'
  if (hours < 24) return `${hours}h ago`
  return `${Math.floor(hours / 24)}d ago`
}

/** How much of a finished job came back thin, if any did. */
function skippedNote(job) {
  const skipped = job.result_meta?.skipped || {}
  const entries = Object.entries(skipped)
  if (!entries.length) return ''
  const which = entries.map(([k, n]) => `${STAGES[k]?.label || k} (${n} points)`).join(', ')
  return `Some samples were skipped after repeated Earth Engine failures: ${which}. `
    + 'Running the job again fills only the gaps.'
}

const fmtDate = (d) => (d ? d.toLocaleDateString() : '')
const fmtWhen = (iso) => {
  const d = new Date(iso)
  return Number.isFinite(d.getTime()) ? d.toLocaleString() : ''
}

/** Copy the map's current viewport into the area fields. */
function useMapView() {
  try {
    const saved = JSON.parse(localStorage.getItem('map-last-view') || 'null')
    if (!saved?.bounds) { submitError.value = 'Open the map first, then come back.'; return }
    Object.assign(form, {
      north: Number(saved.bounds.north.toFixed(3)),
      south: Number(saved.bounds.south.toFixed(3)),
      east: Number(saved.bounds.east.toFixed(3)),
      west: Number(saved.bounds.west.toFixed(3)),
    })
    submitError.value = ''
  } catch {
    submitError.value = 'Could not read the map view.'
  }
}

async function recheck() {
  rechecking.value = true
  try { await membership.refreshSession() } finally { rechecking.value = false }
}

async function onSubmit() {
  submitError.value = ''
  submitNote.value = ''
  try {
    // A dataset already is a set of points with dates; the area, date and
    // taxon fields chose points in the first place and mean nothing applied to
    // one. Sending them anyway would look like a filter that did nothing.
    let source
    if (form.sourceType === 'dataset') {
      source = { type: 'dataset', slug: form.datasetSlug }
    } else if (form.sourceType === 'ee_asset') {
      // Import the EE asset first, then use it as the source
      const importedDataset = await datasetsApi.importAsset(form.assetPath, {
        title: form.assetTitle || undefined,
        visibility: form.assetVisibility,
      })
      source = { type: 'dataset', slug: importedDataset.slug }
    } else {
      source = {
        type: 'bbox',
        bounds: { north: form.north, south: form.south, east: form.east, west: form.west },
        dateFrom: form.dateFrom || null,
        dateTo: form.dateTo || null,
        taxon: form.taxon || '',
      }
    }

    let spec
    if (form.jobKind === 'model') {
      spec = {
        kind: 'model',
        title: form.title,
        predictors: form.predictors,
        autoOptimize: form.autoOptimize || undefined,
        // No region: the worker derives the projection area from the presence
        // extent (boundsOfPoints), so training and rendering are independent.
        source,
      }
    } else if (form.jobKind === 'enrich_model') {
      // Phase 1: submit the enrich job. The model job is submitted automatically
      // in the jobs watcher when enrichment completes and its dataset is saved.
      spec = {
        kind: 'enrich',
        title: form.title,
        stages: form.stages,
        source,
      }
      // Store the model spec so the watcher can submit it once the dataset exists.
      pendingAutoModel.enrichJobId = '__pending__'
      pendingAutoModel.modelSpec = {
        kind: 'model',
        title: `${form.title} — model`,
        // autoOptimize always on for the auto-model path: the scout pass selects
        // the best predictors from whatever was enriched.
        autoOptimize: true,
        region: { north: form.modelNorth, south: form.modelSouth,
                  west: form.modelWest, east: form.modelEast },
      }
    } else {
      spec = {
        kind: 'enrich',
        title: form.title,
        stages: form.stages,
        source,
      }
    }

    const result = await jobsApi.submit(spec)
    if (form.jobKind === 'enrich_model') {
      // Now that we have the real job ID, update the pending tracker.
      pendingAutoModel.enrichJobId = result.job?.id || result.id || ''
      submitNote.value = `Enrich queued: ${result.points.toLocaleString()} points. `
        + `Model will submit automatically when it completes.`
    } else {
      const what = form.jobKind === 'model' ? 'presences' : 'points'
      submitNote.value = `Queued: ${result.points.toLocaleString()} ${what}, about `
        + `${result.estimate} units. ${result.remaining} left this month.`
    }
  } catch (e) {
    submitError.value = e.message
  }
}

/**
 * Load a finished result and show it.
 *
 * It becomes a dataset like any other, so the map, the charts and the phenology
 * panel all read it without knowing it came from a job.
 */
async function openOnMap(job) {
  opening.value = job.id
  submitError.value = ''
  try {
    const geojson = await jobsApi.fetchResult(job)
    const count = geojson?.features?.length || 0
    addInlineDataset({
      id: `job-${job.id}`,
      label: `${job.title || 'Pipeline job'} (${count})`,
      path: `mem:job-${job.id}`,
    }, geojson)
    router.push('/map')
  } catch (e) {
    submitError.value = e.message
  } finally {
    opening.value = ''
  }
}

/**
 * Hand a finished model's suitability surface to the map.
 *
 * Navigate to the map with this model's suitability surface enabled.
 * The map's Layer Manager entry for this model config mints the tile URL lazily.
 */
function openModelOnMap(job) {
  const configId = job.params?.config_id
  if (!configId) { submitError.value = 'No model config linked to this job.'; return }
  modelOverlay.open({ configId, label: job.title || 'Suitability' })
  router.push('/map')
}

// ── Saving a result as a dataset ─────────────────────────────────────────────

const saving = reactive({ job: '', title: '', visibility: 'private', busy: false, error: '' })

/** The dataset a job was already saved as, if it was. */
const savedFrom = (job) => datasetsApi.datasets.value.find((d) => d.job_id === job.id) || null

function startSave(job) {
  saving.job = job.id
  saving.title = job.title || describe(job)
  // Private unless they change it here. The server defaults the same way, so
  // this field is showing the default rather than deciding it.
  saving.visibility = 'private'
  saving.error = ''
}

async function confirmSave() {
  const job = jobsApi.jobs.value.find((j) => j.id === saving.job)
  if (!job || !saving.title.trim()) return
  saving.busy = true
  saving.error = ''
  try {
    await datasetsApi.saveJob(job, { title: saving.title.trim(), visibility: saving.visibility })
    await datasetsApi.refreshAvailable()
    saving.job = ''
  } catch (e) {
    saving.error = e.message
  } finally {
    saving.busy = false
  }
}

async function setVisibility(dataset, visibility) {
  if (visibility === dataset.visibility) return
  try {
    await datasetsApi.update(dataset.id, { visibility })
    await datasetsApi.refreshAvailable()
  } catch (e) {
    datasetsApi.error.value = e.message
  }
}

async function removeDataset(dataset) {
  if (!confirm(`Delete "${dataset.title}"? The job result itself is kept.`)) return
  try {
    await datasetsApi.remove(dataset.id)
    await datasetsApi.refreshAvailable()
    if (form.datasetSlug === dataset.slug) form.datasetSlug = ''
  } catch (e) {
    datasetsApi.error.value = e.message
  }
}

/** Point the form at this dataset and scroll back up to it. */
function useAsSource(dataset) {
  form.sourceType = 'dataset'
  form.datasetSlug = dataset.slug
  if (import.meta.client) window.scrollTo({ top: 0, behavior: 'smooth' })
}

// When a named enrich job transitions to succeeded, save it as a Dataset
// automatically — the member named it at submission, so no extra step needed.
// Also runs on first load (prev is undefined) to catch jobs that completed
// before this page was opened.
watch(jobsApi.jobs, (curr, prev) => {
  for (const job of curr) {
    // The enrich half of an enrich-and-model run ended without a result, so
    // there is nothing to model; drop the pending hint rather than show it forever.
    if ((job.status === 'failed' || job.status === 'cancelled')
        && job.id === pendingAutoModel.enrichJobId) {
      pendingAutoModel.enrichJobId = ''
      pendingAutoModel.modelSpec = null
      submitNote.value = ''
      submitError.value = `Enrichment ${job.status}, so no model was started.`
    }
    if (job.status !== 'succeeded' || isModel(job) || !job.title?.trim()) continue
    if (savedFrom(job)) continue
    const was = prev?.find((j) => j.id === job.id)
    // Save if: job just finished (was pending/running), OR first load (no prev).
    if (!prev || (was && was.status !== 'succeeded')) {
      const saved = datasetsApi.saveJob(job, { title: job.title.trim() }).catch(() => null)
      // If this is the enrich phase of an enrich_model workflow, submit the
      // model job once the dataset has been saved and its slug is known.
      if (pendingAutoModel.enrichJobId && job.id === pendingAutoModel.enrichJobId
          && pendingAutoModel.modelSpec) {
        const modelSpec = { ...pendingAutoModel.modelSpec }
        pendingAutoModel.enrichJobId = ''
        pendingAutoModel.modelSpec = null
        saved.then((dataset) => {
          if (!dataset?.slug) return
          jobsApi.submit({ ...modelSpec, source: { type: 'dataset', slug: dataset.slug } })
            .then(() => { submitNote.value = 'Model job queued from enriched dataset.' })
            .catch((e) => { submitError.value = `Auto-model failed: ${e.message}` })
        })
      }
    }
  }
})

async function openOnCharts(job) {
  opening.value = job.id
  submitError.value = ''
  try {
    const geojson = await jobsApi.fetchResult(job)
    const count = geojson?.features?.length || 0
    addInlineDataset({
      id: `job-${job.id}`,
      label: `${job.title || 'Pipeline job'} (${count})`,
      path: `mem:job-${job.id}`,
    }, geojson)
    router.push('/charts')
  } catch (e) {
    submitError.value = e.message
  } finally {
    opening.value = ''
  }
}

async function openDatasetOnCharts(dataset) {
  try {
    const geojson = await datasetsApi.fetchGeojson(dataset.slug)
    const count = geojson?.features?.length || 0
    addInlineDataset({
      id: `dataset-${dataset.id}`,
      label: `${dataset.title} (${count})`,
      path: `mem:dataset-${dataset.id}`,
    }, geojson)
    router.push(`/charts?dataset=${encodeURIComponent(dataset.slug)}`)
  } catch (e) {
    datasetsApi.error.value = e.message
  }
}

// ─── Archive ─────────────────────────────────────────────────────────────────
const SETTLED_STATUSES = new Set(['succeeded', 'failed', 'cancelled'])
const archivableJobs = computed(() => jobsApi.jobs.value.filter(j => SETTLED_STATUSES.has(j.status)))
const archiving = ref(false)
const showArchive = ref(false)
const archiveLoading = ref(false)
const archivedJobs = ref<any[]>([])

async function onArchiveJob(job: any) {
  await jobsApi.archive(job.id)
}

async function onArchiveAll() {
  archiving.value = true
  try {
    await jobsApi.archiveAll()
  } finally {
    archiving.value = false
  }
}

async function toggleArchive() {
  showArchive.value = !showArchive.value
  if (showArchive.value && !archivedJobs.value.length) {
    archiveLoading.value = true
    try { archivedJobs.value = await jobsApi.refreshArchive() }
    finally { archiveLoading.value = false }
  }
}

async function onUnarchive(job: any) {
  await jobsApi.unarchive(job.id)
  archivedJobs.value = archivedJobs.value.filter(j => j.id !== job.id)
  await jobsApi.refresh()
}

onMounted(() => {
  membership.loadProfile()
  jobsApi.refresh()
  datasetsApi.refresh()
  datasetsApi.refreshAvailable()
  notify.load()
  // From a dataset's detail page: "Run a job on it".
  const fromDetail = route.query.dataset
  if (typeof fromDetail === 'string' && fromDetail) useAsSource({ slug: fromDetail })
})
</script>

<style scoped>
.jobs { padding: 16px 18px; max-width: 860px; margin: 0 auto; }
.workflow-hint {
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
  margin-bottom: 16px; font-size: 0.8rem; padding-bottom: 14px;
  border-bottom: 1px solid var(--border);
}
.workflow-hint .step { color: var(--muted); text-decoration: none; }
.workflow-hint .step:hover { color: var(--text); text-decoration: underline; }
.workflow-hint .step.active { color: var(--accent, #3d8b5f); font-weight: 600; }
.workflow-hint .step-arrow { color: var(--border); }
.head { display: flex; align-items: flex-end; justify-content: space-between; gap: 16px; margin-bottom: 16px; }
.head h2 { margin: 0; font-size: 1.1rem; }
.sub { margin: 2px 0 0; color: var(--muted); font-size: 0.82rem; max-width: 60ch; }

.tier-badge { font-size: 0.72rem; padding: 3px 9px; border-radius: 999px; white-space: nowrap;
  border: 1px solid var(--border); color: var(--muted); }
.tier-badge.member { border-color: #3d8b5f; color: #3d8b5f; }
.tier-badge.perpetual { border-color: #3d7b8b; color: #3d7b8b; }
.tier-badge.admin { border-color: #8b5f3d; color: #8b5f3d; }

.gate { border: 1px solid var(--border); border-radius: 10px; padding: 20px; background: var(--surface);
  text-align: center; display: flex; flex-direction: column; align-items: center; gap: 10px; }
.gate p { margin: 0; color: var(--muted); font-size: 0.88rem; }

.panel { border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  background: var(--surface); margin-bottom: 18px; }
.panel h3 { margin: 0 0 12px; font-size: 0.95rem; }
.panel-head { display: flex; align-items: baseline; justify-content: space-between; }
.panel-head h3 { margin-bottom: 12px; }
.head-actions { display: flex; align-items: baseline; gap: 10px; }

.archive-panel { padding: 0; }
.archive-toggle {
  width: 100%; text-align: left; background: none; border: none; padding: 12px 16px;
  font: inherit; font-size: 0.84rem; color: var(--muted); cursor: pointer;
  display: flex; align-items: center; gap: 8px;
}
.archive-toggle:hover { color: var(--text); }
.toggle-icon { font-size: 0.7rem; }
.archive-count {
  margin-left: auto; font-size: 0.72rem; padding: 1px 7px; border-radius: 999px;
  background: var(--surface-2, var(--border)); color: var(--muted);
}
.archive-body { border-top: 1px solid var(--border); padding: 10px 16px 14px; }
.job.archived { opacity: 0.65; }
.linkish.muted { color: var(--muted); }
.msg.muted { color: var(--muted); }

.row { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }
/* A long list reads better under its label than beside it, at any width. */
.row.steps { flex-direction: column; align-items: stretch; }
.row.steps > label:first-child { flex: none; }
.row > label:first-child { flex: 0 0 70px; font-size: 0.82rem; color: var(--muted); }
.row input[type="text"] { flex: 1; }
.row.two { gap: 16px; }
.stack { display: flex; flex-direction: column; gap: 3px; font-size: 0.82rem; color: var(--muted); }

input[type="text"], input[type="number"], input[type="date"] {
  background: var(--bg); color: var(--text); border: 1px solid var(--border);
  border-radius: 6px; padding: 5px 8px; font: inherit; font-size: 0.84rem;
}
.bbox { display: flex; gap: 8px; flex-wrap: wrap; }
.mini { display: flex; align-items: center; gap: 4px; font-size: 0.78rem; color: var(--muted); }
.mini input { width: 82px; }

.taxon-field { display: grid; gap: 6px; flex: 1; min-width: 0; }
.taxon-custom { width: 100%; box-sizing: border-box; }
.hint.warn { color: #e0714f; }

.stages { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 8px; flex: 1; }
.stage { display: flex; gap: 7px; align-items: flex-start; font-size: 0.8rem; }
.stage strong { display: block; font-weight: 600; }
.stage em { display: block; font-style: normal; color: var(--muted); font-size: 0.75rem; }

.actions { display: flex; align-items: center; gap: 12px; margin-top: 12px; }
.btn { background: var(--bg); color: var(--text); border: 1px solid var(--border);
  border-radius: 6px; padding: 6px 12px; font: inherit; font-size: 0.82rem; cursor: pointer; }
.btn:hover:not(:disabled) { border-color: var(--muted); }
.btn:disabled { opacity: 0.55; cursor: default; }
.btn.primary { background: var(--accent, #3d8b5f); color: #fff; border-color: transparent; }
.btn.small { padding: 4px 9px; font-size: 0.78rem; }
.linkish { background: none; border: none; color: var(--accent, #3d8b5f); font: inherit;
  font-size: 0.8rem; cursor: pointer; padding: 0; text-decoration: underline; }

.hint { margin: 0; font-size: 0.78rem; color: var(--muted); }
.msg { margin: 8px 0 0; font-size: 0.82rem; color: var(--muted); }
.msg.error { color: #b3492f; }
.msg.ok { color: #3d8b5f; }
.msg.warn { color: #8b6b3d; }

.notif-row { display: flex; align-items: flex-start; gap: 10px; margin-top: 12px; font-size: 0.86rem; cursor: pointer; }
.notif-row input { margin-top: 2px; flex: none; }
.notif-row span { color: var(--text); }

.job-list { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 10px; }
.job { border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
.job-top { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
.job-name { font-size: 0.88rem; }
.when { margin-left: auto; color: var(--muted); font-size: 0.74rem; }
.job-meta { margin: 4px 0 0; font-size: 0.76rem; color: var(--muted); }
/* The cross-validation score, coloured by how much to trust the surface. */
.cv { font-weight: 600; }
.cv.excellent, .cv.good { color: #3d8b5f; }
.cv.fair { color: #8a5a1f; }
.cv.weak, .cv.none { color: #b3492f; }

.status { font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.04em;
  padding: 2px 7px; border-radius: 999px; border: 1px solid var(--border); color: var(--muted); }
.status.running, .status.queued { border-color: #3d6b8b; color: #3d6b8b; }
.status.succeeded { border-color: #3d8b5f; color: #3d8b5f; }
.status.failed { border-color: #b3492f; color: #b3492f; }

.bar { position: relative; height: 20px; margin-top: 8px; border-radius: 5px;
  background: var(--bg); border: 1px solid var(--border); overflow: hidden; }
.fill { height: 100%; background: var(--accent, #3d8b5f); opacity: 0.28; transition: width 0.4s ease; }
.bar-text { position: absolute; inset: 0; display: flex; align-items: center;
  padding: 0 8px; font-size: 0.72rem; color: var(--text); }

.job-actions { display: flex; gap: 8px; margin-top: 8px; align-items: center; flex-wrap: wrap; }
.job-actions:empty { display: none; }
/* The ⋯ sits at the card's right edge, apart from the main action. */
.job-actions .end { margin-left: auto; }
.btn.danger { color: #b3492f; }
.btn.danger:hover:not(:disabled) { border-color: #b3492f; }
.saved-as { font-size: 0.78rem; color: var(--muted); }

/* Choosing what a job runs over. */
.sources { display: flex; gap: 14px; flex-wrap: wrap; flex: 1; }
.pick { display: flex; align-items: center; gap: 6px; font-size: 0.82rem; }
.pick.disabled { opacity: 0.5; }

.save-form { margin-top: 10px; padding-top: 10px; border-top: 1px solid var(--border);
  display: grid; gap: 10px; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); }
.save-form .actions { grid-column: 1 / -1; margin-top: 0; }
.save-form .msg { grid-column: 1 / -1; }

.ds-list { list-style: none; margin: 10px 0 0; padding: 0; display: grid; gap: 10px; }
.ds { border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
.ds-top { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
.ds-meta { margin: 3px 0 0; font-size: 0.76rem; color: var(--muted); }
.ds-meta code { font-size: 0.74rem; }

.vis-badge { font-size: 0.7rem; padding: 2px 8px; border-radius: 999px;
  border: 1px solid var(--border); color: var(--muted); }
/* Private is the default and the quiet one; sharing is what stands out, since
   that is the state worth noticing at a glance. */
.ds-title { font-weight: 600; color: var(--text); text-decoration: none; }
.ds-title:hover { text-decoration: underline; }
a.btn { text-decoration: none; display: inline-block; }
.vis-badge.members { border-color: #3d8b5f; color: #3d8b5f; }
.vis-badge.public { border-color: #8b5f3d; color: #8b5f3d; }

@media (prefers-reduced-motion: reduce) { .fill { transition: none; } }
</style>
