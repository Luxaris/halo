# Wallfacer writeup site

The designed version of the Wallfacer writeup: a long article with the test results, the leaderboard, an interactive
demo of the Sophon attack and the required submission sections. The plain technical report is `wallfacer/WRITEUP.md`
in the main repository; this site shows the same results and quotes the report where it gives detail.

The project started from a Lovable TanStack Start template. The published site is a static export of two pages
(`index.html`, `attacks.html`) with relative asset paths, so it runs from any file host, including a Hugging Face
static Space.

## Where the numbers come from

No number is typed into a component. `wallfacer/site/scripts/sync_data.py` in the main repository writes
`src/data/*.json` from the committed result files, the report and the submission manifest:

- `keys.json`, `final.json`: the registered test chain (`wallfacer/results/test-chain/analysis/`).
- `board-T.json`, `board-F.json`: the leaderboards, with the base model and WF-1 taken from the test chain.
- `report.json`: `wallfacer/WRITEUP.md` and `competition/SUBMISSION.md` as text blocks.
- `manifest.json`, `platforms.json`: `competition/submission.yaml`.

`src/test/digits.test.tsx` fails the build if a digit on the page does not come from one of these.

## Build and check

```sh
bun install
scripts/build.sh            # sync data, typecheck, tests, static build into dist-static/, checks on the built files
scripts/build.sh --upload   # the same, then upload to the Space (needs HF_TOKEN; visibility is not changed)
```

The checks on the built files:

- `scripts/check_numbers.py` reads the analysis files itself and compares every test-chain number the page shows.
- `scripts/check_built.py` scans every built file for secrets and private details, checks the required sections,
  that nothing loads from another host and that every internal link has a target.

The patterns for private details (names, places, handles) are not in the repository: `check_built.py` reads them
from `WF_PRIVATE_PATTERNS` (default `~/.cache/wallfacer/secrets/site_private_patterns.tsv`) and fails without it.

`scripts/snapshot.sh` copies the tracked source into the main repository as `wallfacer/site/app/`. `build.sh` itself
writes only inside this repository.

`bun run dev` starts the template's development server.
