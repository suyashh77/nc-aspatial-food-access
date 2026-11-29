#!/usr/bin/env bash
# Everything that has to be re-run once the human labels are in, in order. About 1.5 hours on the lab VM (GPU).
#
#   ./run_after_labeling.sh --csv  <folder>     # the Results-tab downloads (no Claude needed), or
#   ./run_after_labeling.sh --json <folder>     # the page's database pulled by Claude (gold/, topics/, topics_b2/ inside)
#   ./run_after_labeling.sh --skip-import       # labels already imported; just re-run the analysis
#   add --with-b5 to also re-run the B5 pooling test (adds about 1 hour)
#
# Each step's output goes to logs/after_labeling_<time>/<step>.log. The script stops at the first failure.
# Details: handoff/FOR_CLAUDE.md (section "After labeling") and PIPELINE_GUIDE.md.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
A="$ROOT/NC Pipeline"
B="$ROOT/NC Pipeline Improved"
PY="$A/.venv/bin/python"
MODE="" SRC="" WITH_B5=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --csv|--json) MODE="${1#--}"; SRC="$(realpath "$2")"; shift 2 ;;
    --skip-import) MODE="skip"; shift ;;
    --with-b5) WITH_B5=1; shift ;;
    *) echo "unknown option: $1"; sed -n 2,9p "$0"; exit 2 ;;
  esac
done
[[ -n "$MODE" ]] || { sed -n 2,9p "$0"; exit 2; }

LOG="$ROOT/logs/after_labeling_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$LOG"
step() {  # step <name> <dir> <command...>
  local name="$1" dir="$2"; shift 2
  printf '%s  %-34s' "$(date +%H:%M:%S)" "$name"
  local t0=$SECONDS
  if (cd "$dir" && "$@") >"$LOG/$name.log" 2>&1; then
    echo "ok ($((SECONDS - t0)) s)"
  else
    echo "FAILED, see $LOG/$name.log"; tail -20 "$LOG/$name.log"; exit 1
  fi
}

# 1. Import the labels -> rater files, gold consensus, topic consensus (stage 6 and Pipeline B read these)
case "$MODE" in
  csv)  step 01_import_labels "$A" "$PY" step5_import_web_labels.py --csv-dir "$SRC" ;;
  json) step 01_import_labels "$A" "$PY" step5_import_web_labels.py --src "$SRC" ;;
esac
if [[ ! -f "$A/data/step5_manual_scores.csv" ]]; then
  echo "No data/step5_manual_scores.csv: the topic check isn't imported, so stage 6 would still use the provisional list."
  echo "Import the topic check first (see handoff/LABELING.md)."; exit 1
fi

# 2. Pipeline A: store scores (both arms, statewide and Raleigh), then tract scores
step 02_stage6_nc              "$A" "$PY" step6_store_scores.py
step 03_stage6_frozen          "$A" "$PY" step6_store_scores.py --arm frozen --tag frozen   # untagged would overwrite the NC arm
step 04_stage6_raleigh         "$A" "$PY" step6_store_scores.py --stores raleigh --tag raleigh
step 05_stage6_raleigh_frozen  "$A" "$PY" step6_store_scores.py --arm frozen --stores raleigh --tag raleigh_frozen
step 06_stage7_nc              "$A" "$PY" step7_tracts.py
step 07_stage7_frozen          "$A" "$PY" step7_tracts.py --arm frozen

# 3. Decision tests (switch to the human gold set on their own once 200+ reviews have a consensus)
step 08_d1_definitions         "$A" "$PY" decisions/d1_definitions.py
# D3 (44 / 83 / 168 topics) reads the HDBSCAN grid fits in data/step3_grid/, which the Drive package leaves out and only
# a topic refit rebuilds. Without them D3 is skipped and its earlier result kept.
if [[ -d "$A/data/step3_grid" ]]; then
  step 09_d2_d7                "$A" "$PY" decisions/d2_d7.py all
else
  echo "No NC Pipeline/data/step3_grid/ (topic-grid fits, not in the Drive package): skipping D3, keeping its earlier result."
  step 09_d2_d7                "$A" "$PY" decisions/d2_d7.py sentences outliers merge arms language
fi
step 10_d8_raleigh             "$A" "$PY" decisions/d8_raleigh_reproduction.py
step 11_d9_table53             "$A" "$PY" decisions/d9_table53.py
step 12_d10_umap               "$A" "$PY" decisions/d10_definitions_in_umap.py
step 12b_d11_teresa_inputs     "$A" "$PY" decisions/d11_teresa_inputs.py

# 4. Pipeline B: definitions re-tuned on the human gold set, then scores, drive-time markets, Raleigh
step 13_b4_definitions         "$B" "$PY" b4_definitions.py
# Pipeline B v2 (b_config.py) reads per-sentence NLI and sentiment scores. They don't depend on the labels, so they are
# computed once (b2_embed_sentences.py, b9_nli_sentences.py ~25 min, b10_sentiment_sentences.py ~2 min, on GPUs);
# the NLI thresholds are tuned on the human gold, so they are refit here.
for f in b2_sentence_embeddings.npy b9_nli_sentence_scores.npy b10_sentence_sentiment.npy; do
  [[ -f "$B/out/$f" ]] || { echo "Missing NC Pipeline Improved/out/$f: run b2_embed_sentences.py, b9_nli_sentences.py and b10_sentiment_sentences.py first."; exit 1; }
done
step 13b_b9_nli_thresholds     "$B" "$PY" b8_compare.py nli
if [[ $WITH_B5 == 1 ]]; then step 14_b5_pooling "$B" "$PY" b5_pooling.py; fi
step 15_b_pipeline             "$B" "$PY" b_pipeline.py
# Drive-time markets count every reachable store the same (no foot-traffic data; Teresa's method uses none)
step 17_b6_scores_a_equal      "$B" "$PY" b6_local_market.py --scores a --weights equal
step 19_b6_scores_b_equal      "$B" "$PY" b6_local_market.py --scores b --weights equal
step 21_b_raleigh_equal        "$B" "$PY" b_raleigh.py --weights equal

# 5. The review-level export and the Google Drive folder
step 22_export_reviews         "$A" "$PY" export_review_table.py
step 23_drive_package          "$ROOT" "$PY" build_drive_package.py --zips

echo
echo "Done. Logs: $LOG"
echo "google_drive_upload/ now holds the final, human-labeled files. Upload it to Google Drive in place of the old folder"
echo "(drive_zips/ has the same content as one zip per folder, easier to download from the VM)."
echo "Update PIPELINE_GUIDE.md with the new numbers (the json files in NC Pipeline/decisions/out and NC Pipeline Improved/out)."
