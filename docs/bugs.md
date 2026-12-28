# Bugs & Verification Debt

Open issues and unverified assumptions. When closed, delete the entry and its task file.

---

## Known Issues

- [ ] `ISSUE-2` Large GBIF exports (>10k records) may timeout during import. See `tasks/ISSUE-2.md`. The upload route now needs a member's sign-in and refuses files over 6 MB, zip entries over 60 MB expanded (120 MB total), and keeps at most 50,000 records (`netlify/lib/gbif-upload.mjs`); streaming is still the real fix. `components/GbifImporter.vue` is not mounted on any page.
- [ ] `ISSUE-4` Earth Engine asset validation doesn't check geometry types comprehensively. See `tasks/ISSUE-4.md`.
- [ ] `ISSUE-6` **Trained models never get a `model_results` row.** Only the register-asset path inserts one (`modeling-maxent.mjs`), and `model_runs.status` is never moved off `pending` by the worker. So the contributions/ranges write-back (`model-persist.mjs`) updates zero rows for trained models, and `model-tiles?model=<config>` only resolves registered ones. The foray layers work around it by reading `ee_jobs.result_meta` (`foray-layers.mjs`). Fix: have the worker mark the run succeeded and upsert a `model_results` row (needs `suitability_asset_path` relaxed to nullable, since trained surfaces are refit, not stored as assets).

_Fixed this session:_
- `ISSUE-7` **`/foray` graded places Great when nothing was in season.** Off season every cell scores near 0, and the 90th-percentile top mark shrank with them. `gradeRef()` in `composables/forayScore.ts` now floors the top mark at `GRADE_MIN_TOP` (5% adjusted score), "Why this grade?" says when the floor applies, and the list shows "Nothing is in season near here" when no listed place has an in-season find (`nothingInSeason()`). Checked on the PR #210 deploy preview 2026-12-28 (`docs/testing-log.md`).
- `ISSUE-8` **Map tour ignored Escape.** `components/MapTour.vue` now closes on Escape, pages with the arrow keys (`composables/tourKeys.ts`), moves focus into the card and returns it on close.
- `ISSUE-5` **EE asset path validation error message** was misleading ("Expected format: users/username/project/dataset" even though 2-segment paths are valid). Fixed in `netlify/lib/ee-assets.mjs` — error message now shows both legacy and modern path formats and the UI placeholder matches. Also fixed `datasets.mjs` to return 503 (not 400) for server-side EE configuration errors.


---

## Verification Debt

- [ ] `VDEBT-2` **WANT-17 access and foray, nothing live-tested.** Migrations 011-015 unapplied. No Colorado load run. RIDB, Overpass and PAD-US URL/field names (`Mang_Name`, `Des_Tp`, `Pub_Access`) unverified. Browser check 2026-12-10 (`docs/testing-log.md`): `/foray` drive-time area and the map Access section UI work; production has no access region loaded (`loaded: false`), so polygons and `/areas` (member only) are still unchecked. Predictor ranges, the ensemble/habitat layers (`foray-layers`), migration 016 and the collecting-rule `Loc_Mang` match have never run against real Earth Engine or PAD-US.
- [ ] `VDEBT-3` **Member EE credentials (WANT-3)**: validation, encrypted storage and the `own_project` worker path never run against real Earth Engine; needs migration 011 and `EE_CREDENTIAL_KEY`; no settings UI.
- [ ] `VDEBT-4` **Vercel adapter (WANT-8)** and the Supabase storage backend never deployed; GeoTIFF export (`model-tiles?download=1`) never run against real EE; observation uploads (WANT-16) not browser-checked (member only). 404 page checked 2026-12-10.
- [ ] `VDEBT-5` **Enrich jobs that look frozen**: the Models/Pipeline bar reads the stored fraction as a percent and flags a run with no report for 3 minutes. Dated stages (soil moisture, precip, temperature, NDVI) now sample up to 30 dates per Earth Engine request (4 for NDVI) instead of one request per date, and an enrich job that reaches its time budget saves a checkpoint (`jobs/<uid>/<id>.checkpoint.json`) and is requeued to continue (`runPipeline` `deadline`/`checkpoint`, `continuationDecision`). A stale job is failed after one retry. None of this has run against live Earth Engine; the multi-date `reduceRegions` + `flatten` batch is unverified there. If enrich still stalls, check `WORKER_POKE_SECRET` on Netlify (without it each run gets ~18 s).

_None other open. VDEBT-1 EE layer rendering was diagnosed and all confirmed breaks were fixed; TREEMAP private-path access requires live verification against a real EE deployment._
