# NC aspatial food access: code

Every grocery store in North Carolina (4,442), the Google reviews written about them (1.94 million), and a raw score for each store on the five dimensions of food access (the handover output; pooled and tract scores are exploratory). The method scales Teresa Groton's Raleigh thesis to the whole state. NC State ISE, Dr. Benjamin Rachunok's group. Handed off by Suyash Sapre on November 15, 2026.

The project lives in two places:

| Where | What |
|---|---|
| This repository | The code: both pipelines, the tests, the labeling page, the scripts that build the Drive folder and the slides |
| The Google Drive folder [`NC_Aspatial_Food_Access`](https://drive.google.com/drive/folders/1VH4wPZjRUApfQtznYghnRkXsL14XJbm9) | `README.docx`, `docs/` (handover, labeling, using the data, data dictionary, method), `presentation/`, `labeling/`, `data/` (store list, raw store scores, reviews, databases, exploratory results), `results/`, `code/` |

If you only want to read about the project or use the data, you don't need this repository. Open the Drive folder and start with its `README.docx`.

## Get started with the code

1. Clone this repo.
2. Download `data/` from the Drive folder (called `3_Datasets` in copies made before Nov 16, 2026).
3. Run `./place_data.sh <path to data>`. It checks the databases, then puts every result file and working file where the code expects it (about 2.5 GB).
4. Read `handoff/FOR_CLAUDE.md`. Claude reads `CLAUDE.md` on its own, which points there.

The docs for people are in `handoff/` as Markdown (`HANDOVER.md`, `LABELING.md`, `USING_THE_DATA.md`, `DATA_DICTIONARY.md`). `build_drive_package.py` turns them into the Word files in Drive.

## Status (2026-11-29)

**Final.** Human labels are in (2026-11-28) and everything was rerun on them. The hand-over is **Pipeline A only, stopping at raw store scores** (no pooling, no z-scores): `handover_final/` holds that pipeline as one short script (`pipeline_a.py`) plus `check.py`, which match this repo's outputs. They run from the deliverables folder `3_Embedding_Pipeline/` (Suyash's archive), whose layout the paths assume. Pipeline B, pooling, tracts and regressions stay in this repo as exploratory work. The scraping code is public at `github.com/suyashh77/gmaps-scraper`.

## What's here

| Path | Contents |
|---|---|
| `handover_final/` | **The hand-over code:** Pipeline A to raw store scores in one script, plus its check |
| `NC Pipeline/` | Pipeline A, Teresa's method at NC scale: scripts, tests, decision tests, the labeling page |
| `NC Pipeline Improved/` | Pipeline B, the tested improvements |
| `PIPELINE_GUIDE.md` | The full method, every decision test and every number |
| `handoff/FOR_CLAUDE.md` | The technical handoff: layout, rules, what to run after labeling |
| `handoff/*.md` | The docs for people (built into Word for Drive by `handoff/md2docx.py`) |
| `run_after_labeling.sh` | Reruns everything once the hand labels are in |
| `build_drive_package.py` | Builds the Drive folder (`google_drive_upload/`) from the current outputs |
| `place_data.sh` | Puts the Drive data into a fresh clone |
| `handoff/presentation/` | The scripts that build the slides |

Not here and not in Drive: the Python environment (exact versions in `requirements_lab_vm.txt`; steps 1–3 also need RAPIDS cuML and a CUDA GPU), about 4.6 GB of embeddings that the pipeline scripts rebuild, and licensed foot-traffic data (Advan, SafeGraph), which stays on the lab server. The scraping code lives in a separate repository on Suyash's machine. Its documentation arrives with the data, in `Reviews Data/`.

Commits before November 16, 2026 also contain the result files. They were moved to Drive. Once labeling is done, the copies in the history are out of date.

Private research data. Don't share outside the research group.
