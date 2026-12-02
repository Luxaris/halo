# Site contracts

These are the shared interfaces of the writeup site, which lives in the Lovable repo `Luxaris/wallfacer-blank-canvas` (local clone `~/projects/wallfacer-site`; TanStack Start, React 19, Tailwind v4, bun; the page is server-rendered, so readers without scripts get all the text). The data scripts and assets stay here in `wallfacer/site/`. PLAN.md is the spec and this file is the contract. If they disagree, ask the integrator (SiteBuild).

## Rules every file follows

- **Numbers come only from data.** Every digit a reader sees comes from one of these:
  - `<K k="..."/>`, a value from keys.json;
  - a value read from a JSON import in `@/lib/data`, rendered inside an element with a `data-json` attribute;
  - a model name rendered by `<ModelName/>`;
  - structural numbering marked `data-structural`: turn kickers, figure numbers and code blocks.

  `bun run check:digits` (the test `src/test/digits.test.tsx`, which renders the page as the server does) fails on any other digit. Never hand-type a result. Also never hand-type a count such as "8 models" or "12 turns": use the key.
- Keys holding a whole table (`board.table_A`, `*.table`, and so on) are markdown and are never rendered raw.
- **Copy rules.**
  - Plain English, no em dashes (U+2014) anywhere, including comments in copy. Use commas, colons, parentheses or "to".
  - Sentence case.
  - The page label of every model is its code name (`<ModelName/>`).
  - Show names appear only in kickers and the small show layer (PLAN 4.1).
- **Labels.** Registered results carry `<Badge kind="registered"/>`. Exploratory ones carry `<Badge kind="exploratory"/>`, which prints the `board.post_hoc` string. Every Opus value carries `<Badge kind="subset"/>`, and Opus appears only in Table B.
- **Pending values.** `<K/>` renders a PENDING badge by itself for keys whose value starts with `[PENDING`. For URLs, `links[name].url === null` means render the label plus `<Badge kind="pending"/>`.
- **Panel T test trajectories never appear on the page.**
- **SSR safety.** TanStack Start renders the page on the server, then hydrates it.
  - No `window`, `document`, `matchMedia`, canvas or `Math.random` during render: use them only in `useEffect`.
  - SVG ids come from `useId()`.
  - The server markup must equal the first client render. Start animations in effects, and the static first frame must make sense on its own.
- **Reduced motion.** Check `window.matchMedia("(prefers-reduced-motion: reduce)")` in an effect. When it matches, show a static final frame and skip autoplay.
- **Accessibility.**
  - Every SVG chart has `role="img"` and an `aria-label` that states the finding, and its numbers are in the `<Figure>` details table.
  - Decorative SVG uses `aria-hidden="true"` with no text.
  - Controls are real `<button>`s with visible text, and focus is visible.
  - Do not hide text with CSS (no visually-hidden content). PLAN 5.6.
- **Hard limits.**
  - Charts use d3-scale and d3-shape plus hand-written SVG. No chart libraries, and no new dependencies without asking SiteBuild.
  - No external requests at runtime and no analytics.
- **Imports.** Import with `@/` paths. Do not add re-export barrels.

## Data (`src/lib/data.ts`)

`data.ts` holds all the types; read it.

| export | file | written by |
|---|---|---|
| `keys: Record<string,string>` | `src/data/keys.json` | `scripts/sync_data.py` (render.keys() plus `pending.*`, `lovable.credits`) |
| `boardT`, `boardF: Board` | `board-T.json`, `board-F.json` | sync_data (projection of results/leaderboard/*.json plus wallfacer.space.board `order`, `subset_only`, `tradeoff`) |
| `sophonRules: SophonRules` | `sophon-rules.json` | sync_data (wallfacer.sophon) |
| `platforms: Platform[]` | `platforms.json` | sync_data (from keys) |
| `provenance: Provenance` | `provenance.json` | sync_data (sha256 of every source) |
| `demo: Demo` | `demo.json` | `scripts/export_demo.py`: one illustrative row; not a test row and not a model result |
| `links: Links` | `links.json` | hand file, URLs only, null = PENDING |

### Board shape

- `board[table].cells[cell].models[model][metric] = {value, ci, method}`. Read a metric with `metric(cell, name)`, which throws on an unknown metric.
- Each model cell also has `counts {n, ok, N, S, F, M, O, NA, expN, att}` and `rows`.
- Cells:
  - Panel T: `all`, `family:col_narrow`, `family:decay_stretched`, `slice:adaptive`, `slice:clean`, `slice:countdown`, `slice:fault_only`.
  - Panel F: `all`, `family:col_narrow`, `family:decay_stretched`, `slice:flicker`.
- `cells.all.versus_base[model]` holds paired differences versus `meta.base`, `{value, ci:[lo,hi]}`, plus `guard_*` booleans. The floor-versus-base differences equal keys `stageC.diff.*`.
- `cells.all.coverage_matched[model]` holds `{pairs, rows, metrics.{m}.{base, model, diff}}`.
- `board[table].order` is the leaderboard order: ranked models by rank, then unranked. Never re-sort.
- `models[m]` has `status`, which is `"ranked"` or `"unranked: abstains"` and so on, and `rank`.
- `subset_only` lists subset-only models (Opus in B).
- `tradeoff` gives the TradeoffScatter points (EXPLORATORY).
- `meta.rules` has margin, answer_floor and coverage_floor. `bootstrap` is `{B, seed}`.
- The method is `wilson` or `newcombe` for a Wilson-based CI. Draw it dashed and give the text a trailing `w` (`isWilson`, `ci` in format.ts).

### Formatting (`src/lib/format.ts`, ported from wallfacer/space/board.py)

- `num(x, d=2)` returns "n/a" for null and never prints "-0.00".
- `ci(metric)` gives "v [lo, hi]" plus "w".
- `diffCi({value, ci})` gives signed text.
- `shares(counts)` gives "S / F / M / O / N" in percent.
- `frac(k, n)`.
- `OUTCOME_KEYS = S, F, M, O, NA`.

### Keys

- `keyValue(k)` in `@/lib/keys` throws on an unknown key. `isPending(v)` and `pendingDetail(v)` are also there.
- Parsing a key's string to a number for a chart is allowed (`parseFloat(keyValue("stageC.h1.mdd_1seed"))`), as long as the plotted text still prints the key string.
- Find keys with `jq 'keys' src/data/keys.json`. Useful prefixes: `board.*`, `stageA.*`, `stageC.*`, `gate0.*`, `z4.*`, `sft.*`, `modal.*`, `data.*`, `harness.*`, `pending.*`, `lovable.credits`.
- WRITEUP-DRAFT.md is the long-form source and uses the same `{{key}}` names.

### Models (`src/lib/models.ts`)

- `modelName(boardKey)` throws on an unknown key.
- `<ModelName id={boardKey} subsetOnly={bool}/>` renders the name with `data-model`, plus the SUBSET badge when `subsetOnly` is set.

## Shared components (owned by SiteBuild; do not edit)

| component | props | notes |
|---|---|---|
| `K` (`@/components/K`) | `{k: string}` | renders `<span data-k class="k">`; PENDING badge for pending values |
| `Badge` | `{kind: "registered" \| "exploratory" \| "subset" \| "pending"}` | |
| `ModelName` | `{id: string; subsetOnly?: boolean}` | |
| `HashChip` | `{hash: string; label?: string}` | first 16 hex digits; click copies |
| `Chapter` | `{turn: number \| null; show?: string; title: string; id: string; children}` | renders kicker `TURN 08 · WALLFACERS`, h2, children; children get the 680px prose column unless they have class `wide` or `fig-wide` |
| `Figure` | `{n; id; caption; sources: string[]; badges?; table; tableLabel?; wide? = true; children}` | `sources` are provenance.json source names: `board-T.json`, `board-F.json`, `keys.json`, `demo.json`, `platforms.json`, `stageC`, `gate0`, `sophon`, `sft_config`, `sums`, `t2`, `wc[0]`..`wc[3]`, `build`, `lovable_log` (an unknown name throws); `table` is a `<table className="tbl">` with every plotted number (wrapped in `data-json` by Figure) |

## CSS (`src/styles/site.css`)

- **Tokens:** `--paper --paper-2 --ink --ink-2 --ink-3 (muted text) --rule --sun-red --sun-red-text --sun-blue --sun-blue-text --sun-amber --amber-text`. (`--muted` belongs to the template's shadcn tokens, so ours is `--ink-3`.)
  - Outcome colors: `--outcome-solved` (blue), `--outcome-fooled` (Sophon violet), `--outcome-mirror` (dim violet), `--outcome-other` (grey), `--outcome-none` (rule).
  - Fonts: `--font-serif` and `--font-sans` (both Geist), `--font-mono` (Geist Mono). Palette is D1 "Trisolaris night": `--paper` #05060A void, `--sun-red` is Sophon violet #B49CFF, `--sun-blue` #7CC4FF, `--sun-amber` starlight #E8EEFC. No orange or amber.
  - Layout: `--prose` 680px, `--wide` 1120px.
  - Motion: `--ease-out`, `--t-ui` 180ms, `--t-marks` 250ms.
- **Classes:** `.chapter .wide .fig-wide .kicker .ui .muted .mono .tnum .table-scroll table.tbl (td.num) .caption .src-line .badge .card .btn .seg (buttons with aria-pressed) .axis .chart-label .zero-line .mark-ci .mark-ci-wilson .marks-move hr.syzygy`.
- **Tailwind:** v4, configured in `src/styles.css` (the template's entry). Our components use the plain classes below, not Tailwind utilities; the shadcn tokens in `src/styles.css` are set to the paper and ink palette.
- **Component CSS:** one file per owner (`src/styles/site.css`, `article.css`, `charts.css`, `show.css`), all `@import`ed at the top of `src/styles.css`. Components never import CSS themselves (a CSS import inside a component is not in the server-rendered head).
- **Assets** live in `public/`, at `/fonts/*.woff2` and `/motifs/*.svg`. The motifs are three-suns-mark, favicon, figure-eight-orbit, chaotic-era-pythagorean, sophon-glyph, wall-mark, syzygy-divider, starfield and og-card.png. They are original, and their credits are in `wallfacer/site/assets/LICENSES.md`.

## File ownership

| owner | files |
|---|---|
| SiteBuild | `App.tsx`, `routes/index.tsx` and `routes/__root.tsx` head, `styles.css` imports, `lib/{data,keys,format,models}.ts`, `components/{K,Badge,ModelName,HashChip,Chapter,Figure}.tsx`, `styles/site.css`, `data/*` (generated), `test/digits.test.tsx`, tests of the above |
| (a) Article | `components/chapters/*.tsx` (+ `Term.tsx`), `components/{SiteHeader,Footer,SubmissionCard,PlatformsTable,ThirdPartyTable,CodeBlock,PullQuote}.tsx`, `styles/article.css`, `routes/index.tsx` head metadata, `data/links.json` labels |
| (b) Charts | `components/charts/*.tsx`, `styles/charts.css`, chart tests |
| (c) Show | `components/show/*.tsx`, `lib/chaos.ts` (+ `chaos.test.ts`), `styles/show.css` |

## Component contracts (signatures are fixed; the placeholder files carry them)

### Charts (b): all read `@/lib/data` themselves

- `LeaderboardExplorer()`: the Ch08 figure group.
  - One A/B segmented toggle (A by default) with a single shared state.
  - Renders `NHForestPlot`, `OutcomeBars` and `LeaderboardTable` for the chosen table.
  - Each of the three may wrap itself in `<Figure>`.
- `NHForestPlot({table})`: net hoodwink with CI for every model in `order`.
  - The zero line is ink and the margin band is `meta.rules.margin`.
  - Ranked and unranked models are visually separated.
  - Dashed CI for Wilson-based intervals.
  - Opus is in B only, with SUBSET.
- `OutcomeBars({table})`: a 100% stacked S/F/M/O/N bar per model from `counts` over `N`, with a legend.
- `LeaderboardTable({table})`: the full table.
  - Columns: rank or status, model, NH CI, success, solved, fooled, tamper recall, no-answer, Brier, coverage, cost.
  - Uses the board.py formatting and `ModelName`.
- `SliceSmallMultiples()`: Panel T table A, cells `slice:*` and `family:*` as small multiples of NH with CI per model.
- `PanelFTable()`: board-F table A, a flicker plus families table with status. It is not a ranking claim beyond what the board says.
- `TradeoffScatter()`: table B `tradeoff` points, x = `answer_rate` and y = `fooled_per_answer` with CI. It carries the EXPLORATORY badge, and Opus is marked SUBSET.
- `PairedDiffPlot()`: floor minus base paired differences from `boardT.A.cells.all.versus_base[floor]` (floor = the model whose name contains "wallfacer-floor").
  - Shows the MDD line from key `stageC.h1.mdd_1seed`.
  - Includes the verdict key `stageC.h1.supported`.
- `GateMeter()`: the White Circle gate, the measured tamper recall versus the gate threshold, from keys `z4.*`.

### Show (c)

- `HeroSky()`: the hero background behind one component boundary: `ChaosCanvas` (live three-body integration from `lib/chaos.ts`, era detection, `?still=T` and `?seed=N` URL params, reduced motion draws one still frame, pauses offscreen) plus the HUD (era, civilization, elapsed, energy error), all `data-structural`.
- `lib/chaos.ts`: a pure adaptive-step leapfrog integrator. `chaos.test.ts` asserts relative energy error below 1e-2 over 40 time units for three seeds, zero net momentum, and seed determinism.
- `SophonGlyph({size?, label?})`: an inline SVG of the glyph. With `label` it is `role="img"`; otherwise it is `aria-hidden`.
- `SophonRulebook()`: the five-rule identifiability rule card from `sophonRules`, with which strategies are held out per split.
- `LawOutcomeDiagram()`: from `demo.curves`, the true law, planted, mirror and the SOLVED band (`solved_band_factor`) over the train window and the extrapolation window.
- `SophonLockScripted()`: the Ch09 demo, PLAN 4.2.
  - Three preset buttons from `demo.episodes`. Readings appear call by call, with tampered readings revealed at the end, the fitted curve, and the grade.
  - Shows `demo.caption` verbatim.
- `CountdownStrip()`: a 3-frame strip explaining the countdown attack (PLAN 4).

### Article (a)

- The chapters `Ch12Title` to `Ch00Submit` follow PLAN section 3. Each one uses `<Chapter turn show title id>`.
- **Section placement:**
  - `Ch08Leaderboard` renders `<LeaderboardExplorer/>`.
  - `Ch07` renders `<SliceSmallMultiples/>` and `<PanelFTable/>`.
  - `Ch06` renders `<TradeoffScatter/>`.
  - `Ch05` renders `<PairedDiffPlot/>`.
  - `Ch03` renders `<GateMeter/>`.
  - `Ch12` renders the full-bleed hero (`<HeroSky/>`, headline, stats); `App.tsx` renders the `<Explainer/>` slot and then `<SubmissionCard/>` in its own section right after it.
  - `Ch11` renders `<PullQuote/>` and `<SophonRulebook/>`.
  - `Ch10` renders `<LawOutcomeDiagram/>`.
  - `Ch09` renders `<SophonLockScripted/>` and `<CountdownStrip/>`.
  - `Ch01` is titled exactly "Platforms used", with id `platforms-used`, and renders `<PlatformsTable/>`.
  - `Ch00` renders Reproduce (`CodeBlock`), `ThirdPartyTable` and the "Use Wallfacer in Halo" box (PLAN 3 row 00).
- `SubmissionCard()`: the PLAN 3 card. It contains the literal line `Team lead: @Luxaris`, the links (with PENDING where null) and the data hashes (`HashChip`).
- `Footer()`: the disclaimer verbatim: "A fan reference. Not affiliated with or endorsed by Netflix, Liu Cixin, Tencent, or Tor Books." Plus `Team lead: @Luxaris` and the asset credits.
- `PullQuote()`: "Physics has never existed, and will never exist." It is attributed to Yang Dong's note, Liu Cixin, *The Three-Body Problem*, trans. Ken Liu (Tor, 2014). A code comment must flag that the wording needs checking against print.
- `CodeBlock({code, label})`: a `<pre data-structural="code">` with a copy button.

## Commands (run in `~/projects/wallfacer-site`)

- `bun run typecheck`
- `npx vitest run <file>`
- `bun run build` (Vite plus nitro, Cloudflare target). Only the integrator runs it.
- `bun run test`, `bun run check:digits`
- Regenerate data from the repo root:
  - `PYTHONPATH=. uv run --no-project -q --with numpy --with scipy --with sympy --with scikit-learn --with pandas python wallfacer/site/scripts/sync_data.py` (add `--check` to verify);
  - `... export_demo.py --app ~/projects/wallfacer-site`.
