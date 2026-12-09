# AquaSentinel+ : FEATURE PROMPT (Farmer Mode + Fix-It Guide + Forecast + Auto-Simulator + Browser Test)

Use on the EXISTING project (after the base project works and tests pass). Agent browser connected la irukkanum.
Paste the block below as one message. It works in gated stages; reply "OK" at each GATE.

---

## PASTE THIS

```
ROLE
You are the lead engineer extending the existing AquaSentinel+ project (FastAPI backend + single-file vanilla-JS dashboard + ML models).
Read AGENTS.md and docs/ first if they exist (otherwise read backend/main.py, classifier.py, trend_analysis.py, recommendations.py,
species_config.py and frontend/index.html). Code is the source of truth. All backend commands run from backend/.

GOAL
Village fish/shrimp farmers find the current dashboard hard to use, and they do not want to keep going back to check the pond again and again.
Add these features WITHOUT breaking any existing endpoint, response field the frontend already reads, or existing test:

F1. FARMER MODE: a very simple, low-literacy-friendly screen.
F2. FIX-IT GUIDE: when a pond is not Safe or an anomaly/trend is detected, explain likely causes and give ordered, step-by-step actions,
    track progress, and re-check to confirm the problem is resolved.
F3. FORECAST: predict how long until a pond turns Moderate / Critical ("early warning"), and which parameter will cause it.
F4. AUTO-SIMULATOR: set a scenario once and let the system simulate days of pond behaviour by itself, running checks automatically, so nobody has to
    keep checking manually. Scenarios must show the pond turning unhealthy over time and the forecast predicting it in advance.
F5. BROWSER TEST + EVALUATION: use the connected browser to inspect, test and evaluate the whole thing, then report with real evidence.

HARD RULES
1. No data leakage; keep the >=99.5% accuracy guard test; never hard-code metrics; every number in docs/UI/reports comes from code output.
2. SIMULATED data must never be mistaken for real data: every simulated reading, chart and card shows a clear "SIMULATION" badge/banner,
   readings carry `"simulated": true`, and CSV exports include a `simulated` column.
3. Do NOT invent agronomy facts. Actions come from the existing recommendations.py content and well-established, generic aquaculture practice
   (aeration, partial water exchange, reduce/stop feeding, shading, avoiding sudden changes, removing dead organic matter, checking equipment).
   Do NOT give chemical dosages, medicine names or quantities. Every guide ends with: "Advisory only. If the problem continues, contact your local
   fisheries / aquaculture extension officer." State that causes are POSSIBLE causes, not certain.
4. Forecasting is simple, transparent extrapolation, not a proven predictor. Label it "estimate", show confidence, and evaluate it honestly (see F5).
5. Keep existing API shapes. New fields/endpoints are additive. Keep the demo login working. Small diffs. Ask before adding any dependency
   (prefer the standard library: asyncio, math, random with a seeded Random).
6. Show a short plan before each stage, wait for my OK at each GATE, run `python3 -m pytest tests -v` after each stage and paste REAL output.
   Never weaken a test. If something fails twice, stop and ask. Commit per stage with `git add <specific files>` (no `git add -A`).
7. Use skills if installed: `frontend-design` + `web-design-guidelines` for UI, `agent-browser` for browser testing, `systematic-debugging` for bugs.
   Read a skill's SKILL.md before following it.

DESIGN SPEC

F2 backend: new module backend/resolution.py
- diagnose(reading, species, result, history) -> list of {cause, confidence: "possible", evidence: [str]} ranked, using rules over the contributions,
  direction (above/below range), anomaly flag and trend warnings. Examples of rule patterns: low DO + high temperature -> aeration/heat stress;
  high ammonia + low DO -> overfeeding or decaying organic matter; salinity drop + turbidity up + pH shift -> heavy rain / runoff; pH and DO swinging
  strongly -> algae bloom pattern; anomaly with all parameters in range -> sensor/entry error or unusual combination, re-measure.
- build_plan(diagnosis, species, mode) -> ordered steps in 3 groups: "Do now (next 1 hour)", "Today", "Prevent next time". Each step has id, text (technical +
  farmer wording), and a safety note when relevant.
- Incident tracking (in memory, same style as ALERTS): an incident opens when a pond becomes non-Safe or an anomaly/trend is detected, stores
  diagnosis, plan, step completion state, readings before, status open|improving|resolved|escalated. Resolve rule: two consecutive Safe readings
  (configurable). If still not Safe after 3 re-checks since the plan was started, status = escalated with the extension-officer message.
- Endpoints (JWT auth like the others): GET /api/ponds/{pond_id}/guide (current diagnosis + plan), GET /api/ponds/{pond_id}/incidents,
  POST /api/incidents/{id}/steps/{step_id}/done, POST /api/incidents/{id}/recheck (accepts a new 7-parameter reading, classifies it, updates status,
  returns before/after Pollution Index and a plain verdict like "Better", "Same", "Worse").

F3 backend: new module backend/forecast.py
- forecast(history, species, horizon_steps, step_hours) -> {parameters: per-parameter projection, projected_pollution_index[], projected_class[],
  hours_to_moderate, hours_to_critical (null if not within horizon), driver_parameters, confidence: "low|medium|high", method: "linear trend over last N readings",
  message}. Use the last N readings (default 8, min 4, else return "not enough data"). Project each parameter linearly (np.polyfit or a damped trend),
  clip to physical bounds, recompute the Pollution Index with the existing pollution_index code, find the first step crossing 30 and 60.
  Confidence from window size, fit residual and trend consistency (document the rule). Include a "possible daily swing" note for DO/pH/temperature.
- Endpoint: GET /api/ponds/{pond_id}/forecast?horizon_hours=72.

F4 backend: new module backend/simulator.py + background runner
- Scenario generator (seeded random.Random, deterministic for a given seed) producing realistic multi-day trajectories with a diurnal cycle
  (temperature up in the afternoon, DO lowest before dawn, pH higher in the afternoon) plus noise, per species (start from the species range centre).
  Scenarios: stable, aerator_failure (DO falls, ammonia rises later), heavy_rain (salinity and pH drop, turbidity rises, temperature dips),
  overfeeding (ammonia then nitrate rise, DO falls), heat_wave (temperature up, DO down), algae_bloom (large pH/DO swings, turbidity up).
  Scenario parameters (onset day, severity low|medium|high) are inputs. Each reading carries simulated=true and a simulated timestamp.
- Runner: an asyncio background task started in the FastAPI lifespan (disabled when env AQUASENTINEL_DISABLE_SIM=1 so tests are deterministic).
  Per pond it advances a simulated clock (step_hours default 3, speed = real seconds per simulated step, default 5 s), appends a reading to HISTORY,
  runs classify_reading with the recent history, runs the forecast, creates alerts (existing alert mechanism) and incidents automatically,
  and stops after N simulated days or when stopped. Simulation state lives in memory.
- Endpoints (auth): POST /api/ponds/{pond_id}/simulation {scenario, severity, onset_day, days, speed_seconds_per_step, seed}, GET /api/ponds/{pond_id}/simulation
  (state: running, sim_time, day, scenario, progress), DELETE /api/ponds/{pond_id}/simulation (stop), GET /api/scenarios (list with plain-language
  descriptions). Validate inputs with pydantic bounds; unknown scenario -> 422.
- The "set once and forget" experience: after starting a simulation the dashboard updates by itself (polling every 3-5 s or SSE), shows the pond
  changing, the forecast countdown ("Estimated: may turn Moderate in about 2 days"), and fires the in-page alert + optional browser Notification
  (ask permission, never required) when a new alert appears.

F1 + F2 + F3 + F4 frontend (single file frontend/index.html, keep existing sections working)
- Add a clear mode switch: "Farmer mode" (default for new visitors) and "Expert mode" (the existing dashboard).
- Farmer mode: ONE screen per pond, mobile-first (test at 375x667), large touch targets (>=48px), large readable type, high contrast, icons/emoji
  plus words (never colour alone). Top: a big traffic-light card (Safe / Watch / Danger) with ONE short sentence ("Your pond is safe today",
  "Water is getting worse - act today"). Below: (1) "What to do now" as 1-3 large checklist items with tick buttons (from the Fix-It guide),
  (2) "What may happen" forecast line with a countdown ("about 2 days"), (3) a simple "Check my pond" flow with 7 big friendly inputs (+/- steppers or
  sliders with icons and plain names such as "Oxygen in water") and a "Use last reading" button, (4) after finishing steps a "Check again" button that
  shows Better / Same / Worse. No jargon (say "Oxygen", not "DO"; show the technical name small underneath).
- Language: English and Tamil, switchable with a visible toggle, remembered for the session. Put all UI strings in one i18n object (en, ta).
  Mark Tamil strings in a comment as "machine-drafted, needs native-speaker review". Include "Read aloud" buttons using the browser SpeechSynthesis API
  where a voice exists; if no Tamil voice is available, say so gracefully (do not fail).
- Expert mode additions: a "Simulation" panel (scenario, severity, onset day, speed, Start/Stop, progress), the forecast chart (projected Pollution Index with the
  30/60 threshold lines), the incident list with plan progress, and the diagnosis with evidence.
- Every simulated view shows a persistent banner "SIMULATION - not real pond data".
- Accessibility: labels, focus order, aria-live for status changes, contrast >= 4.5:1, works with keyboard only. No localStorage dependency for correctness.
- Use only endpoint paths and field names that exist in main.py (read it first). API_BASE logic stays.

STAGES (stop at every GATE; reply with plan first)
S1 resolution.py + incident endpoints + unit tests (diagnose rules per pattern, plan ordering, resolve/escalate rules, no dosage text, advisory line present).   GATE 1
S2 forecast.py + endpoint + tests (flat series -> no crossing; steadily worsening -> crossing time correct within one step on constructed series; <4 readings ->
   "not enough data"; clipping to physical bounds; confidence rules).                                                                                              GATE 2
S3 simulator.py + runner + endpoints + tests with AQUASENTINEL_DISABLE_SIM=1 and a manual `advance(n)` hook so tests are deterministic (same seed -> identical
   series; each scenario moves the intended parameters in the intended direction; diurnal cycle present; simulated flag set; alerts/incidents auto-created; stop works).  GATE 3
S4 Frontend: Farmer mode + i18n + Expert-mode panels (read main.py and the new endpoints first). List every API call the page makes with its endpoint.            GATE 4
S5 Browser inspection with the connected browser (details below).                                                                                                    GATE 5
S6 Evaluation (details below) -> results/feature_eval.md + figures.                                                                                                GATE 6
S7 Docs: update AGENTS.md, docs/API.md, docs/SPEC.md (new F-requirements), docs/TESTING.md, docs/SECURITY.md (new endpoints are authenticated + validated),
   docs/DECISIONS.md (why linear extrapolation, why rule-based diagnosis), docs/TASKS.md (tick/add tasks), docs/PROGRESS.md, README.md, and write
   docs/PAPER_UPDATE_FEATURES.md listing what the paper/report/PPT can now claim (only what the evaluation supports) and the exact numbers from results/feature_eval.md.  DONE

S5 BROWSER INSPECTION (use the connected browser / agent-browser; if it cannot open or sign in, STOP and tell me exactly what to do)
Start backend (uvicorn on :8000) and frontend (python3 -m http.server 3000). Then, in the browser, and for each item record PASS/FAIL with a screenshot
saved to results/screenshots/ and the console errors seen:
 1. Login with the demo account; Farmer mode loads; no console errors or failed network calls.
 2. Mobile viewport 375x667 and tablet 768x1024 and desktop: no horizontal scroll, buttons >= 48 px, text readable, nothing overlaps.
 3. Language toggle English <-> Tamil updates every visible string (no leftover English in Farmer mode, no missing keys shown as raw ids).
 4. "Check my pond" with a normal shrimp reading -> Safe card and "safe today" sentence. With high ammonia -> Danger card, diagnosis, plan, tick steps,
    "Check again" with an improved reading -> Better/resolved; with a worse reading -> Worse/escalated message.
 5. Start the simulation scenario aerator_failure (medium, onset day 1, fast speed) WITHOUT touching the page again: the card, chart, forecast countdown and
    alert log update by themselves; the SIMULATION banner stays visible; the pond eventually turns Moderate/Critical; an incident opens automatically.
 6. Repeat quickly for heavy_rain, overfeeding, heat_wave, algae_bloom (one pass each) and confirm each moves the expected parameters.
 7. Stop the simulation; confirm it really stops (no new readings).
 8. Keyboard-only walkthrough of Farmer mode; check focus order, aria-live announcements and contrast.
 9. Expert mode: existing sections (ponds, whatif, trends, leaderboard, alerts, pipeline) still work; CSV download includes the `simulated` column.
10. Read aloud button: works or degrades gracefully when no voice exists.
Fix real defects you find (small diffs), re-run the affected browser checks, and keep a log of what failed first and how it was fixed.

S6 EVALUATION (everything generated by code; nothing typed by hand)
a) Tests: full `python3 -m pytest tests -v` and `--cov`, coverage >= 80% for backend modules (exclude the import-time startup block).
b) Forecast backtest: for each scenario x severity x species (and several seeds), simulate a trajectory with ground truth "first step Moderate/Critical".
   At several lead times before the true event, run forecast() on the history so far and measure: detection rate (did it predict a crossing before it happened),
   mean absolute error of hours_to_moderate / hours_to_critical, false-alarm rate on the `stable` scenario, and median lead time. Report per scenario and overall,
   with the seeds used. Include a plain-language summary and honest limits (linear extrapolation fails on sudden events such as an aerator breaking).
c) Diagnosis check: for each scenario, the rule-based diagnosis' top-3 causes include the true injected cause (report the hit rate per scenario).
d) Incident flow: scripted run proving open -> improving -> resolved and open -> escalated paths.
e) UX checklist from S5 summarised with pass counts; list unresolved issues.
f) Write results/feature_eval.md (tables + one chart per metric at 300 dpi in results/figures/) and results/feature_metrics.json. Every claim in the docs must
   match these files. Do not hide weak results.

DEFINITION OF DONE
All existing tests + new tests pass (real output pasted), coverage target met, browser checklist run with screenshots, feature_eval.md generated, docs updated,
nothing hard-coded, SIMULATION labelling everywhere, no dosage advice, existing endpoints unchanged, clean-room run (new venv -> install -> pytest -> start API ->
GET /api/health, POST /api/predict, POST /api/ponds/pond_a/simulation, GET /api/ponds/pond_a/forecast) with real outputs.

FINAL REPORT (max 20 lines): stages done, test count + coverage, forecast backtest headline numbers (from the file), diagnosis hit rate, browser PASS/FAIL
summary, known limitations, new endpoints list, how to run the demo (exact commands).

START NOW: read the code, then reply with a 12-line plan for S1 and the list of existing files you will touch. Wait for my OK.
```

---

## Short follow-up prompts

Next session:
```
Continue the AquaSentinel+ feature work (Farmer mode, Fix-It guide, Forecast, Auto-simulator). Read AGENTS.md, docs/TASKS.md, docs/PROGRESS.md and run git log --oneline.
Tell me the last finished stage and your plan for the next one, then wait for my OK. Same rules and gates.
```

If the browser cannot connect:
```
Stop browser testing. Tell me exactly what failed (tool name, error), what I must enable or do, and which checks you can still run without a browser
(API-level tests with httpx, DOM-free logic checks). Run those now and mark the browser checks as NOT RUN, not PASS.
```

## S8 — Recent bug-fix completion (Dec 2026)
All existing tests + new tests pass (real output pasted), coverage target met, browser checklist run with screenshots, feature_eval.md generated, docs updated, nothing hard-coded, SIMULATION labelling everywhere, no dosage advice, existing endpoints unchanged.
- **132 passed** `python3 -m pytest -q` from `backend/` (95% coverage)
- `scripts/smoke_api.py`: **27/27**
- `scripts/check_frontend.py --render`: **27/27**
- ego-browser signed-out → signed-in: **0 JS errors, 0 unhandled rejections, 0 failed requests**
- Signed-out dashboard now shows: Models table loaded (public endpoint), pond picker with disabled placeholder, Trends box with sign-in overlay
- Escalation sentence now names the band and the check that raised it: `"The index band alone is Safe; the drift check escalated the verdict to Moderate."`
- Seeded history raises **one alert per state** instead of one per reading
- Chart x-axis uses `HH:MM` ticks; exact date/span printed under the plot
- `file://` opening shows red banner with serve instructions
- Verdict block scrolls into view only when below the fold
- Judge one-pager and demo script numbers synced to seed-42 output from `models/leaderboard.json`
- Commits: `d2c5e7c` (explanation + seeding + panels), `b60bede` (docs numbers), `ff12ad8` (run report)

**New endpoints (no breaking changes):** none required for these fixes; all use existing authenticated endpoints.

All changes committed with explicit `git add <paths>` (never `-A`).
