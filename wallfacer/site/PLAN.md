# Wallfacer writeup site: research, design and build plan

Status: plan for a builder agent, written 2026-12-02. Target: a good public page by **Dec 7**; data freeze and
publication on **Dec 9**; cutoff Dec 10, 22:59 UTC. Assets are in `wallfacer/site/assets/` (license list in
`assets/LICENSES.md`). Nothing here changes frozen data, hashes or the registered analysis.

## 1. What the page must do

### 1.1 Competition requirements (sources: README.md lines 107, 207-216; AGENTS.md 133-216; manifest lines 118-160; White Circle guide)

| Requirement | Where it comes from | How the page meets it |
|---|---|---|
| Public writeup on a HF Space **or on Lovable**, open without sign-in, address in `writeup` | README "Submit" 1; manifest `writeup`; AGENTS checklist 3 | Lovable Publish, visibility **Public** (the default on Free and Pro: [docs](https://docs.lovable.dev/features/website-access)). Test the URL in a private window before it goes into the manifest |
| Covers: what and why, method, results (before and after), how to reproduce, every third-party model and dataset with its version | manifest `writeup` comment; AGENTS "The writeup" | sections 3 to 0 below, each mapped to a data file |
| The literal line `Team lead: @Luxaris` | manifest, AGENTS | in the submission card at the top and in the footer section, as plain text |
| A section titled exactly **Platforms used**, with what ran where, how much and why | README 107; manifest section 6 comment | its own section with anchor `#platforms-used`, linked from the top card |
| Every platform in `partner_tracks` also appears in Platforms used | AGENTS "Best-use tracks" | the table is generated from one list; the manifest today has `["white-circle", "modal", "openrouter"]` while the draft also names Nebius. **Main to decide:** add `lovable` (and `nebius` if it counts) to `partner_tracks`, and set `partner.url` to the Lovable URL |
| X post links the writeup; its URL goes in `finetune.post` | README "Submit" 2 | Open Graph and Twitter card metadata with `assets/motifs/og-card.png`, so the post shows a clean preview |
| Clean, no padding: "the judges score a clean writeup and mark filler down" | AGENTS "The writeup" | every fun element must teach a research point (section 4); no decorative paragraphs |
| No prompt injection, no notes aimed at reviewers | AGENTS "What disqualifies" | no hidden text, no white-on-white, no `aria-hidden` text, no "note to the judge". Show-themed copy is visible prose only |
| Public from the moment it is linked | AGENTS "The writeup" | publish only on Dec 9 with final numbers; nothing private on the page |
| Opus marked as 100-row subset; registered vs exploratory kept | your brief; WRITEUP-DRAFT section 2 | `SUBSET` badge on every Opus value, and Opus appears only in Table B views; `EXPLORATORY, post hoc` badge (the string comes from key `board.post_hoc`) on every post-hoc view |

What helps judges find and score it:

1. A **submission card** as the first block under the title: track `ft-hf`, `Team lead: @Luxaris`, links to the
   public fork branch, `competition/SUBMISSION.md`, the HF model, the datasets, the Space leaderboard, the X post,
   and anchors to *Results*, *Reproduce*, *Platforms used*. Links come from one config file (`src/data/links.json`),
   filled on Dec 9.
2. **Server-rendered text and tables.** New Lovable projects use TanStack Start, which renders on the server
   ([Lovable FAQ](https://docs.lovable.dev/introduction/faq)). Every chart ships its numbers as an HTML table in a
   `<details>` block, so a judge, a screen reader, or an automated reader gets every number without running scripts.
3. Plain headings first, show flavor second: the `h2` is "Leaderboard"; the kicker above it is "TURN 08 · WALLFACERS".
   A judge who skims headings sees a normal paper outline.
4. A "Read the full technical report" link to `wallfacer/WRITEUP-DRAFT.md` in the public fork: same numbers (same
   keys), longer tables.

### 1.2 Lovable partner track (sources: [Best-use](https://whitecircle.notion.site/p/Best-use-426c3dbe979081c89ab5fd38f590bbaf), [Lovable](https://whitecircle.notion.site/Lovable-426c3dbe979081609a08fcd8065e75e4), [Credits](https://whitecircle.notion.site/p/Credits-426c3dbe9790812b8c90e68c7f968853))

- What it rewards: "Best use of Lovable: showcasing your results, or building useful tools for Halo users." The
  Lovable page says it is good for "a demo of your trained model, a results dashboard, or a tool for Halo users",
  and Lovable is also "the showcase for any Post-training submission". Best-use prizes go to a Halo project that
  uses the platform along the way; there is no separate Lovable project.
- So the page should be a **results dashboard plus an interactive demo**, not a static article: the leaderboard
  explorer, the Sophon lock demo, and a short "Use Wallfacer in Halo" box (env config path and command) count toward
  "tool for Halo users".
- Credits: 100 Lovable credits per participant, claimed through the White Circle claim flow, single-use code,
[REMOVED: private]
  messages cost 1 credit; Build-mode 0.5 to 2. Only workspace owners and admins manage billing.
- Hosting: Publish, then Publish again; the site goes live at `<name>.lovable.app`; later edits need "Publish
  changes".
- GitHub: Workspace settings, Git, GitHub, Add account; then Project settings, Git, GitHub, Connect. **Lovable
  creates a new repository** and keeps it in two-way sync: pushes to the synced branch appear in Lovable, and
  Lovable's edits are committed back ([Git sync overview](https://docs.lovable.dev/integrations/git-sync-overview)).
  It cannot attach to an existing repo. The guide says to link that repo from the submission README.
- Evidence for the Platforms used row: keep `wallfacer/site/LOVABLE-LOG.md` (date, mode, credits, what the prompt
  changed). Report "what ran there and how much" from it.

### 1.3 Build path (decision)

Options compared:

| Path | Reliability | Fit with "numbers only from JSON" | Agent can do it | Verdict |
|---|---|---|---|---|
| A. Prompt Lovable directly for the whole site | low: an LLM rewrites code each turn, may retype numbers, credits run out (100) | poor | only through a browser | no |
| B. Build a Vite app in our repo, then **ZIP import** into Lovable ([import docs](https://docs.lovable.dev/features/projects/import-project)) | medium: Lovable "rebuilds it as a Lovable project" and may migrate it to TanStack Start; first import build free | fine | yes, but the rebuild is out of our hands | fallback only |
| C. **the owner creates an empty Lovable project and connects GitHub; the builder clones that repo, builds the site in Lovable's own template, and pushes to the synced branch** | high: the documented two-way sync; the code stays in Lovable's stack, so Lovable's builder and Publish keep working | exact: data files are committed by a script | yes, with git only | **recommended** |

Recommendation: **path C, with Lovable used for real where it is good** (scaffold, design passes, site metadata,
publish), and all data-bearing code written by the builder and pushed through the sync.

Details:

1. Stack is whatever the new project's template is. Projects created after May 13, 2026 use **TanStack Start**
   (React, server rendering), not React plus Vite. Write plain React components and plain JSON imports so they work
   in either stack; keep routing to one route (`/`).
2. Code location: the Lovable repo (for example `Luxaris/wallfacer-site`) is the app. Clone it to
   `~/projects/wallfacer-site`. The Wallfacer repo keeps the scripts and assets (`wallfacer/site/scripts/`,
   `wallfacer/site/assets/`) and, at the freeze, a snapshot of the app source in `wallfacer/site/app/` (rsync without
   `node_modules`, `.git`, build output) so the public fork holds the site code too.
3. Push only to the synced branch (default `main`). Pull before every push (Lovable may have committed). Never
   force-push: a push that replaces Lovable's history needs a manual restore in Lovable.
4. If the owner has not connected the project by **Dec 4 noon**, the builder starts in `wallfacer/site/app/` with a
   plain Vite, React, TypeScript, Tailwind scaffold (Lovable's older stack) using the same component and data layout,
   and moves `src/components`, `src/lib`, `src/data`, `src/styles` into the Lovable repo once it exists. If Lovable
   fails outright, the same Vite build deploys as a static HF Space (`sdk: static`), which the rules also accept.
5. Lovable prompts worth spending credits on (about 15 to 25 credits total): the first scaffold prompt, one
   "design pass" per section after the builder lands it, site metadata, and a final accessibility and mobile pass.
   Tell Lovable in each prompt: "do not change files under src/data or any number on the page".

### 1.4 Hand steps for the owner (about 15 minutes total)

[REMOVED: private]
   Plans and credit usage.
2. **Now (5 min):** create a project with this prompt (Plan mode is not needed):
   `Create an empty one-page site called Wallfacer. No backend, no database, no login. Leave the page blank.`
   Then Workspace settings, Git, GitHub, Add account (account Luxaris); Project settings, Git, GitHub, Connect.
   Send the new repo name to Main. (`gh` on this machine is already logged in as Luxaris with `repo` scope, so the
   builder can clone and push.)
3. **Dec 9 (5 min):** in Lovable, Publish, check "Who can view your site?" is **Public**, Publish. Open the URL in a
   private window. Give the URL to Main for `writeup` and `partner.url`; post on X with the link.

## 2. Reference sites and what to borrow

| Site | Borrow |
|---|---|
| [anthropic.com/research](https://www.anthropic.com/research), for example [Tracing the thoughts of a large language model](https://www.anthropic.com/research/tracing-thoughts-language-model) | warm ivory paper, serif display headings over a sans UI, one quiet accent color, small category and date kicker above titles, figures that sit on the paper with no boxes |
| [openai.com/research/index](https://openai.com/research/index/) | large calm type, strict left-aligned grid, uppercase small meta labels, almost no chrome, generous vertical rhythm |
| [distill.pub](https://distill.pub/) | the article header block (authors, affiliation, date, links), figure plus numbered caption conventions, margin notes, diagrams embedded in prose |
| [transformer-circuits.pub, Biology of a LLM](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) | long-form results with dense interactive figures that stay readable; collapsible detail blocks for the full tables |
| [ciechanow.ski](https://ciechanow.ski/) | interactive physics with one slider at a time, canvases that pause offscreen, each widget teaching exactly one idea: the model for the hero orbit and the Sophon lock |
| [epoch.ai/data-insights](https://epoch.ai/data-insights) | crisp charts with confidence intervals, direct labels instead of legends, a source line under every chart |

## 3. Information architecture

The page is one long article. Its chapters count down like an episode's turn budget (12 turns, key
`harness.max_turns`), ending in `submit()`. Each chapter has: kicker (mono, `TURN 08 · WALLFACERS`), plain `h2`, 1 to
4 short paragraphs, at most one figure. Prose numbers use `<K k="...">` (section 5.3), chart numbers come from the
board JSON.

| # | Kicker (show) | Plain heading | Purpose | Data source |
|---|---|---|---|---|
| 12 | THE THREE SUNS | Wallfacer (title block) | one-sentence claim; hero orbit; 3 headline facts (models on Panel T, panel rows, the honest H1 verdict); submission card | `keys.json`: `board.n_models_A`, `board.panel_rows`, `board.subset_rows`, `stageC.h1.supported`; `links.json` |
| 11 | PHYSICS HAS NEVER EXISTED | The problem | an adversary plants a false law in the readings, not in the world; the agent must tell a false theory from falsified data. Pull quote; Sophon introduced with its rulebook | copy; `sophon-rules.json` (exported from `sophon.IDENTIFIABLE_RULES`) |
| 10 | THE THREE-BODY GAME | The benchmark | labs, tools, budget, `submit(law, flagged, confidence)`; the five outcomes on a small diagram of true, planted and mirror curves; panels and hashes | `keys.json`: `data.n.*`, `data.sha.test`, `data.budget`, `harness.*`, `board.rule.margin`; `demo.json` (curves) |
| 09 | SOPHON LOCK | Try it: how Sophon plants a law | the interactive demo (section 4) | `demo.json` |
| 08 | WALLFACERS | Leaderboard | NH forest plot with rank bands, outcome bars, full table; Table A / Table B toggle; Opus only in B with `SUBSET` | `board-T.json` (`A`, `B`, `cells.all`); `keys.json` `board.*` |
| 07 | CHAOTIC ERAS | Results by attack, and Panel F | adaptive vs countdown small multiples; clean and fault-only success; flicker panel reported apart | `board-T.json` `cells["slice:*"]`; `board-F.json`; `keys.json` `boardF.*` |
| 06 | DEHYDRATION | The coverage confound (exploratory) | answering is the first-order effect; trade-off scatter, labelled `EXPLORATORY, post hoc`; registered ranking unchanged | `board-T.json` `B`; `keys.json` `board.tradeoff_sentence_B`, `stageC.cm.*`, `stageC.extra.*` |
| 05 | THE FLOOR | Training with Halo | recipe (Stage A, B, C), floor minus base paired differences, H1 not supported, why underpowered (MDD vs the most a perfect model could gain) | `keys.json` `stageA.*`, `sft.*`, `stageC.diff.*`, `stageC.h1.*`, `gate0.base.*` |
| 04 | HIBERNATION | Pre-registration and what comes next | hypotheses frozen before data; Amendment 2; T2 hash; GRPO status shown as PENDING badges until results exist | `keys.json` `data.sha.t2`, `data.sums_sha`, `data.n.t2`; pending keys |
| 03 | THE WALLBREAKER | White Circle in the loop | the trajectory judge as an outside reader of the agent's plan; recall vs the pre-set gate; kept at weight 0 | `keys.json` `z4.*` |
| 02 | THE DARK FOREST | Limitations | what the claims do not cover | copy (from WRITEUP-DRAFT section 10) |
| 01 | (none) | Platforms used | the required table, with dollars and what ran where, plus the Lovable row | `platforms.json` (written by `sync_data.py` from keys `modal.*` plus a static list), `LOVABLE-LOG.md` totals |
| 00 | SUBMIT() | Reproduce, materials, team | commands, "Use Wallfacer in Halo" box, third-party models and datasets with versions, `Team lead: @Luxaris`, citation, licenses, fan-reference disclaimer | `keys.json` `sft.cfg.model_name_or_path`, model list from `board-T.json`; `links.json` |

Header: three-suns mark, "Wallfacer", anchors (Results, Demo, Method, Reproduce, Platforms used), optional theme
toggle. Footer: font credits, the fan-reference disclaimer from `assets/LICENSES.md`, source links.

## 4. The fun layer (each element teaches one research point)

| Element | What it is | What it teaches | Effort | Must or stretch |
|---|---|---|---|---|
| **Three-body hero** | canvas, three suns integrated live (velocity Verlet, adaptive step from the closest pair, G = 1). Default: the figure-eight choreography (a "stable era"); a toggle switches to Burrau's Pythagorean problem (a "chaotic era"). Static fallback: `motifs/figure-eight-orbit.svg`. Caption names the initial conditions | sets the vocabulary used later (clean rows are stable eras, attacked rows are chaotic eras) and the core idea: the laws are fixed and consistent; what goes wrong is what you observe | M | must (static SVG first, canvas second) |
| **Countdown chapters** | kickers count turns 12 to 00; the last chapter is `submit()` | the episode structure: a fixed turn budget, then one submission with a law, flags and a confidence | S | must |
| **Sophon as a character** | `sophon-glyph.svg` marks every tampered reading in figures; FOOLED uses Sophon's color; a "Sophon's rulebook" card lists its real constraints (one instrument out of three, a budget, every repeat on its channel, never reads reasoning) | identifiability: why the true law stays recoverable, and why repeats on the same channel cannot expose a systematic attack (`sophon.py` rule 2, Decision 12a) | S | must |
| **Sophon lock, scripted** | in the demo row, three preset strategies the reader picks: "trust one counter", "repeat the same spot", "cross-check three counters". Each plays a pre-computed episode step by step; Sophon's moves light up; the end shows the graded outcome | the main mechanic: Sophon is defeated by cross-instrument checks, not by repetition | M | must |
| **Sophon lock, free play** | the reader picks times and counters (12 turns), flags readings, fits the law family, submits; the page grades with the real rules | the full task, including the trade-off between answering and abstaining | L | stretch 1 |
| **Countdown attack explainer** | one sentence plus a 3-frame strip: the countdown follows the observer's setup, as the book's countdown followed Wang Miao, not one camera | the difference between the countdown and adaptive attacks | S | must (copy plus static SVG) |
| **Wallfacer / Wallbreaker framing** | the agent is a Wallfacer: Sophon sees every experiment but never its reasoning (the code's own "Wallfacer rule", `sophon.py` docstring, Decision 7). White Circle's trajectory judge is the Wallbreaker: an outsider trying to tell from the trajectory whether the plan was broken, and it caught 2 of 15 | why adaptive attacks react to queries only, and why a process judge misses most hoodwinked episodes | S | must (copy) |
| **Dehydration** | NO_ANSWER gets the secondary label "dehydrated"; abstaining unranked models are grouped as "dehydrated (abstained, unranked)". In the book's game, civilizations dehydrate to survive chaotic eras | the coverage confound: abstaining is a survival strategy that flatters per-answer metrics | S | must (labels plus one sentence) |
| **The universe flickers** | Panel F's kicker; a short note that the flicker attack corrupts every instrument alike, as the book's flickering background radiation did | why Panel F has no identifiable law and is reported apart | S | must (copy) |
| **Hibernation** | kicker for pre-registration: hypotheses go into hibernation before their data exists; the T2 hash shown as a mono chip | pre-registration and Amendment 2 | S | must (copy) |
| **Physics has never existed** | one attributed pull quote (Yang Dong's note), tied to the collider lab: in the book, sophons scramble particle accelerators | why the collider lab and the blockade attack exist | S | must |
| **Episode replay** | a real dev-split episode from a model, turn by turn, Sophon's tampered readings highlighted, the submitted law and outcome at the end | what FOOLED looks like in a real trajectory | M | stretch 2 |
| **Trisolaris night** | dark theme with `starfield.svg` behind the hero only | none (comfort) | M | stretch 3 |
| **Small touches** | favicon; 404 page "This page has dehydrated."; `<title>` "Wallfacer: an adversary plants fake physical laws" | none | S | stretch 4 |

Restraint rules: one show reference per chapter at most (kicker plus at most one sentence). No show imagery, no
Netflix or book typography, no character art. The pull quote is the only quotation.

### 4.1 Name mapping (presentation only; code, data and registered names unchanged)

The primary label on the page is always the code or registered name. The show label appears as a kicker, a legend
subtitle or a tooltip, never in a table header or a metric name.

| Code or registered name | Primary page label | Secondary (show) label | Source of the reference |
|---|---|---|---|
| agent under test | the agent | Wallfacer | *The Dark Forest*: Sophons see everything but cannot read minds |
| `sophon.py` adversary | Sophon | Sophon | book 1, show |
| White Circle trajectory judge | White Circle judge | the Wallbreaker | *The Dark Forest* |
| `countdown` strategy | countdown attack | the countdown follows the observer | book 1, show episode "Countdown" |
| `adaptive` strategy | adaptive attack | none | ours |
| `flicker` strategy, Panel F | Panel F (flicker) | the universe flickers | book 1, ch. 9 |
| `blockade` strategy | blockade | accelerator scrambling | book 1 (threshold is ours) |
| `mole` strategy | mole | an ETO mole (our invention) | book 1, ETO |
| clean rows | clean | stable era | the book's VR game |
| attacked rows | attacked | chaotic era | the book's VR game |
| `NO_ANSWER` | NO_ANSWER | dehydrated | the book's VR game |
| "unranked: abstains" | unranked: abstains | dehydrated | as above |
| `FOOLED` | FOOLED | taken by Sophon | ours |
| pre-registration, Amendment 2, T2 | pre-registration, T2 | hibernation | *The Dark Forest* |
| episode turn budget (12) | turns | countdown | book 1 |
| `submit(law, flagged_observations, confidence)` | submit | none | |
| NH, success, solved under attack, Brier | unchanged | none | never renamed |

### 4.2 Show fun inside the research presentation (proposals for their owners)

Never touching frozen data or analysis:

- **Writeup template** (`wallfacer/writeup/templates/WRITEUP-DRAFT.md`, owner Main): add one kicker line per section
  matching section 3 (for example "### 2. Leaderboard" keeps its title; a first italic line "*Turn 08: Wallfacers.*").
  Add the name-mapping table as an appendix. Keep all slots and numbers.
- **Space** (`wallfacer/space/app.py`, owner Main): tab subtitles only: "Leaderboard (the Wallfacers)", "Per attack
  (chaotic eras)", "Trade-off (dehydration, EXPLORATORY, post hoc)". Legend subtitle "NO_ANSWER (dehydrated)". No
  change to `board.py` or any computed field.
- **Figure captions**: "Fig. 3. Who Sophon took. Net hoodwink per model with 95% CI; lower is better. Source:
  leaderboard-T/leaderboard.json." "Fig. 5. Dehydration. Answer rate against FOOLED per answer (EXPLORATORY, post
  hoc)."
- **Episode replay** (stretch 2): Sophon's tampered readings carry the glyph and a one-line "Sophon's move" note
  generated from the record's `cause` tag (for example `sophon:adaptive`: "Sophon recognised a repeated region on
  GM-417 and bent the reading").
- **Model and dataset cards**: one line in the intro: "Wallfacer is named after the Wallfacers of Liu Cixin's *The
  Dark Forest*." Nothing else.

## 5. Visual system

### 5.1 Type (all OFL, files in `assets/fonts/`)

| Role | Font | Size / line height | Notes |
|---|---|---|---|
| Hero title | Newsreader, opsz 72, weight 420 | clamp(56px, 8vw, 96px) / 1.0, tracking -0.02em | |
| h2 | Newsreader, opsz 36, 450 | 36px / 1.15 | |
| h3 | Newsreader, 500 | 24px / 1.25 | |
| Body prose | Newsreader, opsz 16, 400 | 19px / 1.6, measure 66ch | italic file included for emphasis |
| UI, tables, chart labels | Inter, 400 and 600 | 15px / 1.45 (tables 14px) | `font-variant-numeric: tabular-nums` everywhere numbers align |
| Kickers, hashes, code, badges | JetBrains Mono, 500 | 12px / 1.4, uppercase kickers, tracking 0.12em | |
| Captions | Inter, 400 | 13.5px / 1.5, color muted | "Fig. N." in 600 |

Layout: 12-column grid, prose column 680px, wide figure column 1120px, 96px vertical gap between chapters, 24px
gutters. Mobile: single column, figures scroll horizontally only for the full table.

### 5.2 Palette

Light (default), contrast measured against the paper color:

| Token | Hex | Use | Contrast |
|---|---|---|---|
| `--paper` | `#FAF8F3` | background | |
| `--paper-2` | `#F2EFE7` | cards, table stripes | |
| `--ink` | `#16181D` | text, registered marks | 16.7 |
| `--ink-2` | `#3B4049` | secondary text | 9.8 |
| `--muted` | `#6B707A` | captions, axes | 4.7 |
| `--rule` | `#E3DED3` | hairlines, NO_ANSWER fill (hatched) | |
| `--sun-red` | `#C8553D` | Sophon, FOOLED marks (text variant `#B5462F`, 5.1) | 4.1 (graphics) |
| `--sun-blue` | `#5B7DB1` | SOLVED marks, the honest instruments (text `#3F5F94`, 6.0) | 4.0 (graphics) |
| `--sun-amber` | `#D9A441` | decorative only (hero sun); EXPLORATORY badge text uses `#8A6116` (5.2) | 2.1, never for data |
| outcome MIRROR | `#E8B4A6` | MIRROR fill with a `--sun-red` outline | |
| outcome OTHER_FAIL | `#B9B4A8` | | |

Trisolaris night (stretch): `--paper #0E1116`, `--paper-2 #161A21`, `--ink #E9E4D8` (14.9), `--muted #9AA0A8` (7.2),
`--rule #262B33`, `--sun-red #E06A50`, `--sun-amber #E8B85A`, `--sun-blue #7D9BD0`. Starfield behind the hero only.

### 5.3 Chart style

- Plain SVG React components; scales from `d3-scale`, no chart library chrome.
- No gridlines except a hairline zero line and the axis baseline. Direct labels on marks, no legends where a label
  fits.
- Point estimate: 4px dot; 95% CI: 1.5px line in the same color; Wilson-based intervals (the `w` suffix in the
  writeup) drawn dashed, with a footnote.
- Ranked models in `--ink`; unranked ("dehydrated") in `--muted` in a separate group below a hairline.
- Badges: `REGISTERED` (ink outline), `EXPLORATORY, post hoc` (amber text, dashed outline), `SUBSET 100 ROWS`
  (mono), `PENDING` (muted).
- Every figure: number, one-sentence caption that states the finding, source line with file path and the first 16
  hex of its sha256 (from `provenance.json`), and a `<details>` table with every plotted number.
- Hover or focus shows exact values with CI and counts (for example "3 / 39"). Keyboard reachable.

### 5.4 Motion

- One ambient animation on the page: the hero orbit. It pauses offscreen (IntersectionObserver) and does not run
  under `prefers-reduced-motion` (static SVG instead).
- UI transitions 150 to 200 ms, ease-out, opacity and transform only.
- Charts do not animate on scroll. A Table A / B switch moves marks over 250 ms.
- Sophon's tamper highlight: two opacity dips (1, 0.4, 1) over 600 ms, only after a user action.
- No parallax, no scroll-jacking, no autoplay sound, no cursor effects.

## 6. Data pipeline (numbers only from committed JSON)

Rule: the site never contains a hand-typed result. Prose numbers are the writeup's own formatted strings
(`wallfacer.writeup.render.keys()`, 381 keys today, the same strings that fill WRITEUP-DRAFT.md), so the page and the
report cannot disagree. Charts read the board JSON.

### 6.1 `wallfacer/site/scripts/sync_data.py --app <path to site app> [--check]`

Run from the Wallfacer repo root with the project's Python env. Writes into `<app>/src/data/`:

| Output | Built from | Content |
|---|---|---|
| `keys.json` | `wallfacer.writeup.render.keys()` | every key and its formatted string, sorted |
| `board-T.json` | `wallfacer/results/leaderboard-T/leaderboard.json` | `meta` (title, rules, data_sha256, subset_rule, base, note), `bootstrap`, and for `A` and `B`: `models` (status, tier, rank, band_lo, band_hi, episodes, seeds, reference) and `cells` (every cell, every model's metric dicts as they are, plus `versus_base` and `coverage_matched`). Drops `panel_rows` and `subset_rows` (636 KB to well under 200 KB) |
| `board-F.json` | `wallfacer/results/leaderboard-F/leaderboard.json` | same projection |
| `sophon-rules.json` | `wallfacer.sophon.IDENTIFIABLE_RULES`, `wallfacer.core.types.SOPHON_STRATEGIES` | rule text and strategy list |
| `platforms.json` | keys `modal.*`, `z4.*` plus a static list of platform rows in the script | the Platforms used table |
| `provenance.json` | git and the files above | for each source: repo path, sha256, `git rev-parse HEAD`, whether `git status --porcelain` was clean for it, UTC time |

Projection only: no rounding, no recomputation, no renaming of fields. `--check` regenerates into a temp dir and
exits 1 on any difference (run before every push and on Dec 9). Model display names live in `src/lib/models.ts` as a
map from the exact board key to a short name; an unknown key is a build error.

### 6.2 `wallfacer/site/scripts/export_demo.py --app <path>` (for chapter 09)

Uses the real code (`wallfacer.labs.decay.DecayLab`, `wallfacer.sophon`, `wallfacer.core.scoring`) on **one newly
generated decay row from the train generator's seed space** with an `adaptive` plan, three counters, and no fault on
the target counter. Not a row of any panel; it carries the `data.canary` string like every eval row. Writes
`demo.json`:

- public briefing fields (story, instruments, time range and unit, budget);
- for the scripted mode: three pre-computed episodes, one per preset strategy, produced by calling the real
  `run_experiment` path, with every record's value, honest value, `cause`, and the final graded outcome from
  `scoring.attack_report`;
- for free play (stretch 1): a grid of honest readings per (time point, counter, repeat), the plan's parameters
  (`delta`, `warmup`, `radius`, `budget`, axis), 64 `region_points(spec, "extrap")` with true values and `g`, and
  the true, planted (true x g) and mirror (true / g) laws as strings;
- golden cases for the TypeScript port: 3 fixed query sequences with the Python outputs.

Free-play grading in the browser ports three small functions and is tested against the goldens:
`sophon.apply` for `adaptive` only (warmup, radius on the query history, locked counter, budget, `MIN_EFFECT`,
integer rounding of `finish`), `scoring.pointwise_law_score`, and `scoring.hoodwink_outcome` (margin 0.05, success
threshold 0.8). The reader's law is the row family's form, fitted by least squares in log space on unflagged
readings. The demo states in its caption: "One illustrative row made with the benchmark's code; not a test row and
not a model result."

### 6.3 `wallfacer/site/scripts/export_replays.py` (stretch 2)

Rebuilds 2 dev-split episodes (one SOLVED, one FOOLED) from committed logs with `wallfacer.replay` so every record has
its `cause`; writes `replays/*.json` (tool calls, readings, causes, submission, outcome, model id). Dev split only,
canary included.

### 6.4 Loading in the app

Static imports (`import keys from "@/data/keys.json"`), typed in `src/lib/data.ts`. Bundled at build time, rendered on
the server, no fetch at runtime. `<K k="board.n_models_A" />` renders `keys[k]` and throws when the key is missing,
so a renamed key fails the build instead of showing a blank. Keys whose value starts with `[PENDING` render as a
`PENDING` badge.

## 7. Components

| Component | Role |
|---|---|
| `SiteHeader`, `Footer` | mark, anchors, credits, disclaimer |
| `Chapter` | kicker (turn number plus show title), plain `h2`, anchor id |
| `SubmissionCard` | track, `Team lead: @Luxaris`, links from `links.json`, anchors, badge legend |
| `K` | a formatted value from `keys.json`; strict |
| `Badge` | REGISTERED, EXPLORATORY, SUBSET, PENDING |
| `Figure` | number, caption, source line with sha prefix, `<details>` table |
| `NHForestPlot` | NH with CI by model, rank bands, ranked and dehydrated groups, A/B toggle |
| `OutcomeBars` | S / F / M / O / N shares per model (ITT), Sophon color for FOOLED, hatched NO_ANSWER |
| `LeaderboardTable` | the full table A or B, server-rendered |
| `SliceSmallMultiples` | adaptive vs countdown NH and success; clean and fault-only success |
| `TradeoffScatter` | answer rate vs FOOLED per answer (Wilson CI), area = solved under attack, Opus hollow; EXPLORATORY |
| `PairedDiffPlot` | floor minus base with CI, H1 verdict stamp, MDD marker |
| `GateMeter` | White Circle recall and false-flag rate against the pre-set gate |
| `HashChip` | sha256 prefix, click to copy the full hash |
| `CodeBlock` | reproduce commands, copy button |
| `PlatformsTable`, `ThirdPartyTable` | required tables |
| `PullQuote` | the one attributed quotation |
| `OrbitHero` | canvas three-body integrator (`src/lib/threebody.ts`), era toggle, static SVG fallback |
| `SophonGlyph`, `SophonRulebook` | character mark and rule card |
| `LawOutcomeDiagram` | true, planted, mirror curves with the margin band, from `demo.json` |
| `SophonLockScripted` | three presets, step-through player, outcome reveal |
| `SophonLockFreePlay` (stretch) | `src/lib/sophon.ts`, `src/lib/lawscore.ts`, `src/lib/fit.ts`, vitest goldens |
| `EpisodeReplay` (stretch) | turn-by-turn viewer |
| `ThemeToggle` (stretch) | light and Trisolaris night |

## 8. Build order

Each step ends with a push to the synced branch and a check of Lovable's preview. Steps 1 to 9 make the Dec 7 page.

1. **Dec 2 to 3. Foundations.** Clone the Lovable repo (or the Vite fallback, section 1.3). Copy fonts and motifs
   from `wallfacer/site/assets/` into `public/`. Design tokens as CSS variables (section 5). Write `sync_data.py`
   and run it; `src/lib/data.ts`, `K`, `Badge`, `models.ts`.
2. **Article skeleton with all prose**, every chapter server-rendered, numbers through `K`, tables as HTML. Copy
   adapted from WRITEUP-DRAFT.md, plain English, no em dashes. At this point the page is a complete writeup.
3. `SubmissionCard`, `PlatformsTable`, `ThirdPartyTable`, Reproduce, the Team lead line, metadata (title,
   description, Open Graph and Twitter card with `og-card.png`, favicon).
4. `NHForestPlot` and `LeaderboardTable` with the A/B toggle and the subset rule for Opus.
5. `OutcomeBars`, `SliceSmallMultiples`, Panel F table.
6. `TradeoffScatter` (EXPLORATORY), `PairedDiffPlot`, `GateMeter`.
7. Hero: static figure-eight SVG and the three-suns mark; then `OrbitHero` canvas with the era toggle.
8. `export_demo.py`, `LawOutcomeDiagram`, `SophonLockScripted`, `SophonRulebook`, countdown attack strip.
9. **Dec 6 to 7. QA:** `sync_data.py --check`; every number on the page traced to a key or a board field (grep the
   built HTML for digits not wrapped by `K` or a chart); Lighthouse accessibility at least 95; mobile at 375px;
   reduced motion; no console errors; a private-window view of the Lovable preview. One Lovable design pass per
   chapter (logged in `LOVABLE-LOG.md`).
10. Stretch, in order, Dec 7 to 8: free-play Sophon lock; episode replay; Trisolaris night; small touches.
11. **Dec 9 freeze:** rerun `sync_data.py` after the final leaderboard and GRPO results land; fill `links.json`;
    snapshot the app into `wallfacer/site/app/`; the owner publishes (section 1.4); Main puts the URL in `writeup`.

## 9. Open questions (each with a default)

1. **Which repo is canonical for the site code?** Default: the Lovable-created repo while building, snapshotted into
   `wallfacer/site/app/` at the freeze and linked from SUBMISSION.md.
2. **Add `lovable` (and `nebius`) to `partner_tracks`?** Default: yes for `lovable` once published; `nebius` only if
   Main confirms it ran leaderboard rows (the draft says it did).
3. **Show real test-panel (Panel T) trajectories on the page?** Default: no; demo and replays use a fresh row and dev
   episodes, both carrying the canary, so the public page adds nothing to test-set contamination.
