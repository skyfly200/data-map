# Browser Testing Log

Results of hand tests run in a browser against a deployment. One section per pass, newest first. A failed check gets steps to reproduce; a check that could not run says why. When a check passes, also tick it off in `docs/bugs.md` (Verification Debt).

---

## 2026-12-28 · Netlify deploy preview for PR #210 (`b633396`)

Signed out, Chromium at 1440×900 and 500×900, fresh site storage. Checks the fixes in this PR. No data was created or changed.

### Passed

- **`ISSUE-7`**: `/foray` on 2026-12-28 with defaults lists 8 places, all **Low**, with "Nothing is in season near here within 14 days of Dec 28" above the list. "Why this grade?" reads "It reaches 1% of the lowest top mark the planner uses (5% adjusted score)".
- **`ISSUE-8`**: on `/map` the tour opens with focus on Next; Escape closes it.
- **First view**: `/map` opens on Colorado (zoom 7), not the whole US, at both widths.
- **Phone key**: at 500 px the Key starts collapsed.
- **Titles and share text**: tab titles read "Plan a foray · Nexstrata" and "Map · Nexstrata"; the Share button reads "48,240 mushroom observations · Nexstrata".
- **404 page**: shows links to Map, Plan a foray, Charts and Guide under "Go to home".

---

## 2026-12-10 · production (nexstrata.frontrangemycosociety.org) · master `ab8a135` (#209)

Signed out, Chromium at desktop width (1440×813) and phone width (500×900), browser time zone UTC. No data was created or changed.

### Passed

- **404 page** (`VDEBT-4`): `/this-page-does-not-exist` shows the error page, title "404 - Nexstrata", the path, and a "Go to home" link.
- **`/foray` drive-time area** (`WANT-17` round two): from the default start (Boulder), the 45 min drive polygon renders as a purple outline over the 25 mi circle, and the legend shows "45 min drive".
- **`/foray` place selection**: picking a place in the list, or its number on the map, moves the detail card to that place, zooms the map to it, and updates Directions, iNaturalist and Show on map links.
- **`/foray` "Why this grade?"**: the breakdown opens and lists season score, adjusted score and grade with rank (see the grading failure below for what it says).
- **Map Access section UI** (`WANT-17`): Layers → Access → Show access areas adds an "Access: Public access" chip, the Color by / Show only / Sources controls, the legend and the estimate disclaimer. At zoom < 8 it says "Zoom in to load access areas (zoom 8 or closer)".
- **Phone width, `/map`**: map, toolbar and Key render; the layers button opens the layer manager as a bottom sheet with a drag handle, close button, Active/Browse tabs and search.
- **Phone width, `/foray`**: the hamburger menu replaces the nav; controls stack in one column and the map and place list follow below.
- **`access` endpoint** answers: `GET /.netlify/functions/access?bbox=-105.5,39.9,-105.2,40.1` returns `ok: true`, no areas, `regions: []`, `loaded: false`.

### Failed

- **`/foray` grades every top place Great when nothing is in season.** Steps: open `/foray` signed out on 2026-12-10 with defaults (Boulder, 25 mi, 45 min drive, Now, Skip towns). All 8 top places read **Great**, each with "Few in-season finds · 4 finds". The detail card for #1 says "0 of 4 past finds here are species in season", and "Why this grade?" reads: Season score 0%, Adjusted to 0% ("pulled toward the map average (0%)"), then "Great. It reaches 100% of the top mark … Ranked 272 of 3269." Likely cause (not verified in a debugger): when almost nothing is in season, the shrinkage toward the map average (`adjustForSample`) leaves sparse cells with a tiny positive score that is still above cells with more out-of-season finds, and `referenceTop()` / `gradeScores()` in `composables/forayScore.ts` grade against the 90th percentile of those tiny values, so 0.0x% becomes "100% of the top mark". Expected: an off-season date shows Low everywhere, or a "nothing in season near here" message. Logged as `ISSUE-7` in `docs/bugs.md`.
- **Map tour ignores Escape.** Steps: open `/map` in a fresh browser (tour shows "Welcome to the map, step 1 of 7"), press Escape. The dialog stays open; only × or Skip close it. `components/MapTour.vue` has no Escape handler, unlike `LayerManager.vue` and `PopoverMenu.vue`. Logged as `ISSUE-8`.

### Could not test

- **Access polygons on the map and in `/foray`** (`VDEBT-2`): no access region is loaded on production (`regions: []` above), so the layer says "Access data not loaded for this area." Needs the Colorado load (`scripts/load-access-region.mjs`, `docs/deploying.md` block 7). Not run here because it writes to the production database.
- **Model layers in `/foray`** (Model blend, Habitat match; "Where few have looked"): need live Earth Engine and trained models; not tried signed out.
- **`/areas`** (`VDEBT-2`): needs a member sign-in. Signing in on the login page accepts the Terms by its small print, so it was left for Skyler.
- **Dashboard pages and Season outlook widget** (#199, #200), **observation uploads** (`WANT-16`, `VDEBT-4`), **model page and jobs**: all need a member sign-in; uploads and jobs also write data.
- **Escape on the map's observation drawer and pin mode**: needs a point selected or a pin placed; not reached.
