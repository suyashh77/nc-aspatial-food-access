# From Google reviews to food-access scores: the pipeline, end to end

*2026-11-29: the `handoff/` docs mentioned in older entries below were removed; their content is in the project folder's Word reports. `handover_final/` is now `pipeline_a_slim/`, and `requirements_lab_vm.txt` is `requirements.txt`.*

*Living document. Last updated 2026-11-28 (human labels in; rebuilt on a new machine; Pipeline B v2). Changes are logged at the bottom.*

*Pipeline B v2, 2026-11-28: B now reads a sentence's dimensions with a local zero-shot NLI model (B9), its good or bad with a pretrained sentiment model (B10), and weights recent reviews more. Every change, and every idea that didn't make it, was tested against A and B v1 on one yardstick: section 3b and `handoff/PIPELINE_COMPARISON.md`. B v1 numbers are kept where they explain a switch.*

*Human labels, 2026-11-28: every number below that depends on labels is now computed on the human labels (6 raters on the 260-review answer key, 242 reviews with 3+ raters; topic check by one rater, Suyash Sapre, with a second-look revision, section 5.1), unless a line says otherwise. Not rerun, so still on Claude's stand-in or the provisional topic list: B1, B3 and the B2 test-run table (section 3), D3 (section 4); each would need a topic refit or files a clone doesn't have. No foot-traffic data is used anywhere: B6 and the Raleigh case study count every reachable store equally, and Teresa's method uses none.*

*Handover line, 2026-11-17: the handover output is the raw store × dimension score (count, mean, SE) from both pipelines, before pooling or z-scores (`data/scores/store_raw_dimension_scores*.csv`). Pooling, z-scores, tract scores and regressions below are exploratory: they run, but they are the next owner's choices.*

*Handoff, 2026-11-15: start with `handoff/README.md`. The docs there (`HANDOVER.md`, `LABELING.md`, `USING_THE_DATA.md`, `DATA_DICTIONARY.md`, `FOR_CLAUDE.md`) and `run_after_labeling.sh` supersede the "what we're doing" steps below wherever they differ.*

This guide explains how Teresa Groton's Raleigh method is being scaled to all of North Carolina, with Raleigh as the
case study. (Haywood County was dropped on 2026-11-11: Caroline's presentation focuses on Raleigh.) There are two pipelines:

- **Pipeline A** copies Teresa's method exactly. It changes only what NC's size forces, and lists each of those changes.
- **Pipeline B** keeps A's frame but tests improvements one at a time. Each one is a switch, measured against A.

Every open decision has a test here. Each test gives the question, why it matters, what we ran, the result and a suggested verdict.

---

## 0. Where we are (WWW)

**Where we are** (2026-11-28, human labels in).
- **Hand labeling is done** (pulled 2026-11-28): 6 raters labeled the 260-review answer key (242 reviews with 3+ raters, 23 with 5+); one rater did both topic checks (section 5.1). `run_after_labeling.sh` reran everything on the human labels; the Drive folder says `Labels: HUMAN`.
- **Pipeline A** (Teresa's method) runs end to end for NC and Raleigh, in both arms, on the human topic check (67 of 83 topics valid).
- **The Raleigh reproduction holds:** Teresa's model on our scrape ranks her stores like she did (ρ 0.90–0.95, D8). Her Table 5.3 partly reproduces from her own store scores (D9). On her own reviews and labels, our stage 6 code reproduces her store scores exactly (D11).
- **Pipeline B runs end to end:** sentence topics, codebook definitions, text sentiment, better pooling, 16-minute drive-time markets. Each switch is tested against A (section 3).
  - Statewide, B finds the same direction as A with larger gaps: the stores typically within reach of Blacker tracts score lower on every dimension.
  - Against the human answer key, B finds 71% of the labels people gave (A: 49%), at similar precision (0.70 vs 0.72).
- **Pipeline B v2** (2026-11-28): NLI labels, pretrained sentiment and recency weights. Against the human answer key it labels reviews more accurately than A and B v1 (random-review F1 0.72 vs 0.58 and 0.68), matches people's shares per dimension, and reads good or bad right 96% of the time. Tract results keep their direction, but they are strongly spatially clustered, and a spatial model shrinks the race coefficients by 70–80% (section 3b).
- **Rater agreement is good on three dimensions and weak on two** (section 6): Fleiss' kappa on the 23 five-rater reviews is 0.76 Availability, 0.58 Accessibility, 0.80 Affordability, but **0.19 Accommodation and 0.21 Acceptability**. Results on those two need a caveat.
- **Rebuilt on a new machine, 2026-11-28.** The lab VM was wiped. The project was restored from the git bundle and the Drive data, the review embeddings were regenerated (step 4 labels agree on 100% of reviews with the old ones), and foot-traffic data is no longer used (drive-time markets count every store equally).
- **The replication is exact at the code level (D11, 2026-11-28):** run on Teresa's own Raleigh reviews and labels, Pipeline A's stage 6 reproduces her store counts, raw means, SEs and z-scores to rounding error (1e-15), and her pooled means within Monte Carlo noise (≤ 0.005). The rest of the gap to her published numbers is inputs, not method: our newer scrape (D8: ρ 0.90–0.95), her unknown tract list (D9), and 14 Acceptability labels in her saved scores that her shared reviews file lacks.
- Scope: NC, with Raleigh as the case study. Haywood was dropped on 2026-11-11.

**Where we're going.**
- ~~Final store and tract scores from both pipelines on human labels.~~ Done 2026-11-28.
- A Raleigh comparison for Caroline's presentation (section 3, "Raleigh case study").
- An answer to "how many dimensions do reviews contain": two for how stores perform (quality, price). What people talk about has more, with checkout and the trip itself as sixth-dimension candidates.

**What's left.**
1. Upload the rebuilt Drive folder (`drive_zips/`) and hand the project to Caroline.
2. **Outside answers:** Teresa's tract list and store set (the last missing pieces for an exact Table 5.3), and the reviews file behind her `store_scores.csv` (D11).
3. Consider a second topic-check rater and more five-rater reviews (section 6 has the limits).

## 1. The idea in one page

A food desert is usually drawn with distance: you live more than a mile from a store, so you have no access. But a store
next door is no help if it's too expensive, filthy, out of stock or closed when you get off work. People write about
exactly these things in Google reviews. Teresa's method treats the reviews as a huge, unplanned survey. It sorts them
into the **five dimensions of access** (Penchansky & Thomas 1981, adapted to food by Caspi et al. 2012):

| Dimension | Plain meaning |
|---|---|
| Availability | Is there enough food on the shelves? Stock, selection |
| Accessibility | Can I get there? Distance, parking, transit |
| Accommodation | Does the store fit my life? Hours, SNAP/WIC, pickup, checkout |
| Affordability | Prices and value |
| Acceptability | Does it meet my standards? Freshness, cleanliness, staff |

**How one review becomes part of a score:**

```
review text ──embed──► 384 numbers ──UMAP──► 5 numbers ──HDBSCAN──► topic ("parking")
topic centroid ──cosine vs 5 definitions──► dimension(s) of the topic ──► every review in the topic inherits them
stars ──► signal (1★ = −1, 2–4★ = 0, 5★ = +1)
store × dimension: mean signal ──partial pooling──► z-score ──distance decay──► neighbourhood score ──► regression
```

The **text decides which dimension** a review is about. The **stars decide good or bad**.

---

## 2. Pipeline A: exactly Teresa's method

Code: `NC Pipeline/` (one script per stage, settings in `config.py`).
Data: 975,388 NC reviews with text, 4,383 stores (freeze v2).

| # | Stage | Teresa | Us (NC) | Changed because of scale | Status |
|---|---|---|---|---|---|
| 1 | Clean + embed | Lowercase, strip punctuation, drop store names; `all-MiniLM-L12-v2` | Same function, verbatim | 14 NC chain names added to her stopword list | ✅ `step1_embed.py` |
| 2 | UMAP | 30 neighbours → 5-D, min_dist 0.05, cosine | Same | GPU version (cuML); the VM lacks the RAM for the CPU library | ✅ `step2_umap.py` |
| 3 | HDBSCAN + BERTopic | Min cluster 120 → 59 topics | **Min cluster 2,000 → 83 topics** | 120 on 30× more reviews gives thousands of topics; coherence matches hers (0.529 vs 0.528) | ✅ `step3_topics.py` |
| 4 | Topics → dimensions | Reload the saved model and reassign every review to its nearest topic; centroid; cosine to **first-person definitions**; softmax τ = 0.11; extra labels within δ = 0.17 | Same, verbatim (`sims_to_probs` copied) | None | ✅ `step4_match.py` |
| 5 | Human check | 0–3 score per dimension per topic, or invalid; 18 of 59 invalid | Same scoring, done **per merged group** of near-duplicate topics | 83 topics; merging halves the work (test D5) | ✅ done 2026-11-28, one rater: 67 valid, 16 invalid (section 5.1) |
| 6 | Store scores | Star signal; store × dimension mean; SE floor 1e-6; PyMC `θ ~ N(μ, τ)`, μ ~ N(0, 0.5), τ ~ HalfN(0.5); 2,000 draws × 4 chains; z of pooled means (thesis eq. 4.18) | Same, including the SE floor; z with the population SD, as in her saved outputs (D11) | Labelled with store names (her code used the reviewer's name); sampled with nutpie (same model, faster) | ✅ `step6_store_scores.py` (human validity) |
| 7 | Neighbourhoods | w = exp(−D / 1 mile) from the tract centroid; tract score = Σ w·z / Σ w; population-weighted regression on % Black (share) + income ($10k) + interaction, both centred; ACS 2022 5-year | Same; census files downloaded from www2.census.gov | Units weren't stated in the thesis; D9 shows these match her table | ✅ `step7_tracts.py` |

The **frozen arm** runs through the same stages with her saved Raleigh model, her topic table and her 18 invalid topics (`step4_frozen.py`, then `--arm frozen`).

### 2.2 Stage 6–7 results (human topic check)

**Statewide pooling** converged for both arms on every dimension: max r-hat 1.004, minimum effective sample size above 7,700, no divergences. The model is fitted on 3,179–4,342 stores per dimension (NC arm). The Raleigh-only NC-arm fit had 2 divergences (r-hat ≤ 1.007).

**The SE floor is visible in the results.**
- A store whose reviews on a dimension are all 5★ gets SE = 0, which is floored at 1e-6. The model then treats it as perfectly measured and doesn't shrink it at all.
- In a test run on one small county, a deer processor (9 reviews), a farm (12) and a nutrition shop (**3 reviews**) tied for the top Acceptability score (z = 1.41).
- Statewide, 350 stores sit at the floor for Acceptability alone (693–895 on each of the other four).
- Pipeline A keeps this because it's Teresa's method. Fixing it is B5.

**Small samples break Teresa's model.** In that same small-county run (frozen arm, Accessibility, 21 stores) the model **did not converge** (r-hat 2.7). Its centred form can't cope when stores barely differ. Fixed in B5.

**Statewide tract regression** (NC arm, 2,624 tracts):

| Outcome | % Black | Income ($10k) | Interaction | R² |
|---|---|---|---|---|
| Distance to nearest store (z) | −1.03*** | −0.03*** | 0.03 | 0.05 |
| Availability | −0.35*** | 0.00 | −0.04* | 0.02 |
| Accessibility | −0.55*** | −0.01 | −0.02 | 0.05 |
| Accommodation | −0.33*** | −0.01** | −0.04* | 0.01 |
| Affordability | −0.27*** | −0.02*** | −0.03 | 0.02 |
| Acceptability | −0.67*** | −0.02*** | −0.07*** | 0.07 |

- Statewide, tracts with a higher Black share are *closer* to a store, the reverse of Raleigh, but they face lower-scored stores on every dimension.
- R² is small. h = 1 mile is an urban rule, and a rural tract's score is effectively just its nearest store's, which is the case for B6 (local markets).
- Human labels against the provisional list: every coefficient keeps its sign and significance; the largest move is Accessibility (−0.61 → −0.55). The frozen arm doesn't depend on the labels and is unchanged (Availability −0.12, Affordability −0.13).
- **Store scores** barely reorder: raw-mean rank agreement with the provisional run (stores with ≥ 20 reviews in both) is 0.99 Availability, 0.96 Accessibility, 0.92 Accommodation, 0.95 Affordability, 0.99 Acceptability. 76% of written reviews now count toward a dimension (provisional: 69%), mostly because the second look let 81,558 brand-and-place reviews back in (section 5.1).

**Stage 4 output (NC, first-person definitions):**
- 59 of 83 topics match Acceptability first, 13 Affordability, 4 Accessibility, 4 Accommodation and 3 Availability.
- After the reassignment, 1.7% of reviews stay outliers (Raleigh: 4%).
- Raleigh was just as lopsided: half of her labels were Acceptability.

**Geographies run through A:**
- **Raleigh**, the reproduction check (D6).
- **All of NC**.

---

## 3. Pipeline B: improvements, one switch at a time

Code: `NC Pipeline Improved/`. It reads A's outputs and never writes to them. Each switch is scored against A on the same yardsticks:
- the gold set (section 6)
- star variance explained by topic
- store-score agreement

| Switch | Problem in A | What B does | Status | Result so far |
|---|---|---|---|---|
| **B1 Remove mood** | Topics split by mood as well as subject (rude cashiers 1.5★ vs friendly cashiers 4.6★) | Remove the "5★ minus 1★" direction from every embedding, then re-cluster | ✅ `b1_sentiment_axis.py` | Mood gone, subjects kept (see below) |
| **B2 Sentences** | One topic per review, but 79% of multi-sentence reviews cover 2+ subjects | Split into sentences, cluster sentences; a review counts toward the union of its sentences' dimensions | ✅ `b2_sentences.py` (full run) | Human gold (D2 sample): recall 0.49 → 0.68, F1 0.58 → 0.66; see below |
| **B3 Data's own dimensions** | The 5 A's are imposed top-down | Group topics into dimensions by how they rise and fall across stores (section 7) | ✅ `b3_topics.py` (rerun on B1 and B2 topics) | How stores *perform* has 2 dimensions (quality, price) in every version; what people *talk about* has more, including checkout and the trip itself |
| **B4 Better definitions** | The first-person text files "selection and variety" under Acceptability; Availability recall is about 0.2 | New first-person text written from the raters' codebook, embedded sentence by sentence; tested on 20 half-splits of the gold set | ✅ `b4_definitions.py` | Human gold: F1 0.666 → 0.692; Availability recall 0.47 → 0.81 |
| **B5 Better pooling** | The SE floor means 1-review stores aren't shrunk; one mean for dollar stores and supermarkets alike | Counts of low / neutral / high reviews (ordered logit), county and category levels, non-centred | ✅ `b5_pooling.py` | Predicts held-out reviews better on every dimension; halves A's error for stores with ≤ 5 reviews |
| **B6 Local markets** | A z-score against the whole state compares a mountain town with Charlotte; exp(−miles) is an urban rule | Real drive times on OSM roads; each tract's market = stores within 16 min (32 sensitivity); every reachable store weighted equally (no foot-traffic data); person-centred local z for stores | ✅ `b6_roads.py`, `b6_drive_times.py`, `b6_local_market.py` | 489K people have no study store within 16 min; the typical reachable store is worse in Blacker tracts, the best one is better |
| **B9 NLI labels** (2026-11-28) | Topics decide a sentence's dimension; vague topics need a human check | A local zero-shot NLI model judges each sentence against one codebook hypothesis per dimension | ✅ `b9_nli_sentences.py` | Human gold F1 (random reviews) 0.684 → 0.724; shares match people's |
| **B10 Pretrained sentiment** (2026-11-28) | B7's reader, trained on stars, gets 87% of polarity right | RoBERTa sentiment per sentence | ✅ `b10_sentiment_sentences.py` | Polarity 0.87 → 0.96; 2–4★ reviews 0.72 → 0.92 |
| **Recency weights** (2026-11-28) | A decade of reviews counts equally | Weight halves every 3 years (Accessibility exempt) | ✅ `b_pipeline.py` (`b_config.py`) | Predicts current experience 8–12% better |
| **B7 Text sentiment** | "Good selection but prices are high" (3★) scores 0 for both | A sentiment reader trained on the review vectors, applied to each sentence; a dimension takes the mean of its own sentences | ✅ `b7_text_sentiment.py` | Gets human-gold polarity right 87% of the time (stars: 68%) |

### B1 result: removing the mood direction

| | A | B1 |
|---|---|---|
| A linear classifier can tell 1★ from 5★ reviews (balanced accuracy) | 0.95 | **0.51** (chance) |
| Share of star variance explained by which topic a review is in | 0.32 | **0.12** |
| Spread of mean stars across topics (SD) | 0.69 | 0.50 |
| Rude-cashier and friendly-cashier reviews in the same top topic? | No (topics 9 vs 22; overlap 0.35) | **Yes** (topic 86; overlap 0.85) |
| Topics / outliers after reassignment | 83 / 1.7% | 88 / 2.8% |
| Gold-set multi-label F1 (subject accuracy) | 0.60 | 0.59 |

- One direction carried essentially all the mood a linear model can read; on that direction alone it reaches 0.91.
- After removing it, topics group by **what** a review is about, and stars are left to say **how good**. That's the division of labour Teresa's design assumes.
- Subject accuracy is unchanged.
- **Verdict:** adopt in Pipeline B. Use B1 topics as the base for B3. Topic table: `out/b1_topics.csv`.

### B2 result: sentences instead of whole reviews (all 975K reviews)

The reviews split into 2.0M sentences, which cluster into 83 sentence topics (`out/b2_topics.csv`). *This table is the original B2 test run (Claude's stand-in gold, automatic generic filter) and was not rerun. For B on the human labels see "Pipeline B end to end" below and the accuracy table in section 6.*

| | A (whole review) | B2 (sentences) |
|---|---|---|
| Reviews counting toward any dimension | 69% | **90%** |
| Dimensions per review | 0.99 | 1.74 |
| Availability / Accessibility / Accommodation share of reviews | 11% / 5% / 6% | **29% / 18% / 13%** |
| Gold precision / recall / F1 | 0.70 / 0.45 / 0.54 | 0.62 / **0.70** / **0.65** |
| Rude and friendly cashiers in the same topic? | No | Yes (overlap 0.90) |
| Store rankings vs A (ρ) | | 0.83 / 0.81 / 0.89 / 0.81 / 0.98 |

- **Catch:** my automatic "generic" filter caught only 4 sentence topics. Vague ones still received dimensions: "ok, good, disappointed" → Acceptability, "visit, going, definitely" → Accessibility, "location, nc, area" → Acceptability. That's why precision dropped.
- **Done 2026-11-28:** the human sentence-topic check marks 17 topics invalid (585,687 of 2.09M sentences, 28%, against the filter's 168,169). The largest: "ok, better, good" (121K sentences), "shop, shopping" (88K), "The food is good" (topic 33, 71K), "grocery store" (56K), "location, nc, area" (53K). B's precision on the human gold rose to 0.70; its coverage fell from 90% to 79% of reviews.

### B3 rerun: real topics instead of hand-made groups

`b3_topics.py --base b1|b2`. Items are now the topics themselves (79 after dropping generic ones), on the 1,803 stores with ≥ 150 reviews. For B2, "how the store does" uses B7's text sentiment, which gives 17 topics enough evidence per store (B1 has 3).

| View | B1 topics | B2 sentence topics |
|---|---|---|
| Performance (how a store does) | **2**: overall quality (clean, staff, stocked; stability 1.00) and price (0.99) | **2**: overall quality (0.96) and a weaker second (0.82) |
| Salience (what people talk about) | 14 | 15 |

- **Performance is two-dimensional, in every version.** Even with sentence-level evidence and text sentiment, stores that do well on one access topic do well on nearly all of them, except price. For store *scores*, the five A's carry about two independent pieces of information.
- **Salience factors are mostly product mix** (meat, produce, deli, Mexican food, Target, beer and wine). They say what kind of store it is more than how accessible it is.
- **Salience themes the 5 A's don't name, stable across bootstraps:**
  - **checkout**: self checkout, registers, long lines (0.96 in B2);
  - **service and money**: refunds, receipts, customer service (0.92);
  - **the trip**: parking, pickup and crowding together (0.78 in B2; parking and convenience in B1);
  - **stock and shelves** (0.70).

  These are the candidates for a sixth dimension. The checkout factor is the strongest. The B4 codebook files it under Accommodation, and so do the raters' rules. Whether people treat it as its own thing is a question for the "other subject" write-ins.

### B4 result: definitions written from the codebook

Teresa's text, on the B2 sentence route, against new text that follows the raters' rules (selection → Availability; checkout, layout, pickup, hours → Accommodation). Mean over 20 random half-splits of the **human** gold set (222 reviews with a consensus dimension); τ and δ re-tuned on each training half.

| Definitions | Test F1 | Availability recall | Accommodation recall | Acceptability recall |
|---|---|---|---|---|
| Teresa's first-person (A) | 0.666 | 0.47 | 0.47 | 0.93 |
| Teresa's, sentence by sentence | 0.613 | 0.52 | 0.24 | 0.87 |
| **B4 text, sentence by sentence** (chosen) | **0.692** | **0.81** | **0.68** | 0.84 |
| B4 text, whole paragraph | 0.688 | 0.83 | 0.42 | 0.78 |
| Learned from labeled reviews (prototype) | 0.681 | 0.81 | 0.68 | 0.77 |
| B4 text + prototype | 0.700 | 0.81 | 0.72 | 0.83 |

On the stand-in gold the chosen text scored 0.688 against Teresa's 0.651; on the human gold it is 0.692 against 0.666. The human labels confirm the gain, a little smaller (+0.03 instead of +0.04).

- **The stand-in caveat is gone:** the gold set is now human. The raters followed the same codebook as the B4 text, so this still shows the text matches the codebook as people apply it.
- **Watch, answered:** under the new text, 25 of the 66 valid sentence topics go to Availability first, many of them product topics ("great produce section"). The raters marked Availability on 45% of the gold reviews and put it on top for 26 of the sentence topics themselves, and B's Availability precision on the human gold is 0.73. So people do read product and selection talk as Availability.
- Pipeline B uses the text-only variant, so nothing is fitted to the stand-in labels (`out/b4_definition_vectors.npz`).

### B5 result: pooling that predicts better

*Rerun on the human topic check on 2026-11-28 (`run_after_labeling.sh --with-b5`).*

Each store's reviews were split in half at random. Each model was fitted on one half and predicted the other half's mean signal (stores with ≥ 3 held-out reviews; error = n-weighted mean squared error; lower is better).

| | Raw mean | A (Teresa) | B5a (SE fix only) | **B5** |
|---|---|---|---|---|
| Availability | 0.036 | 0.032 | 0.026 | **0.023** |
| Accessibility | 0.076 | 0.068 | 0.045 | **0.041** |
| Accommodation | 0.078 | 0.070 | 0.051 | **0.046** |
| Affordability | 0.025 | 0.022 | 0.018 | **0.017** |
| Acceptability | 0.011 | 0.010 | 0.010 | **0.009** |
| Stores with ≤ 5 training reviews, Availability | 0.177 | 0.156 | 0.102 | **0.090** |
| … Accessibility | 0.208 | 0.184 | 0.090 | **0.082** |

- **B5a** keeps Teresa's model but takes each store's SE from the statewide spread of signals (σ_w / √n) instead of its own few reviews. That alone does most of the work.
- **B5** models the counts of 1★ / 2–4★ / 5★ reviews directly (ordered logit), with county and store-category levels, non-centred. It's best on every dimension.
- All fits converged (r-hat ≤ 1.07, no divergences).
**Full NC fit** (`out/b5_store_scores.csv`):

| | Availability | Accessibility | Accommodation | Affordability | Acceptability |
|---|---|---|---|---|---|
| Stores at A's SE floor | 751 | 881 | 895 | 693 | 350 |
| Median reviews behind A's top-10 stores | **1.5** | **1** | **1** | **2.5** | **3.5** |
| Median reviews behind B5's top-10 stores | 29.5 | 7 | 19 | 44.5 | 117.5 |
| Rank agreement with A (ρ): B5 / B5a | 0.74 / 0.90 | 0.74 / 0.88 | 0.69 / 0.92 | 0.82 / 0.90 | 0.93 / 0.97 |

- **A's "best stores" are mostly stores with one or two 5★ reviews.** That's the SE floor. B5's best stores have real evidence behind them.
- Store scores converged (r-hat ≤ 1.010, no divergences). County and category effects are constrained to sum to zero, so they can't trade off with the overall level. Even so, the spread across categories for Acceptability mixes slowly (r-hat 1.17): store scores are reliable, that one spread is uncertain.
- **Verdict:** adopt B5 in Pipeline B. For the continuous B7 text signal, Pipeline B uses B5a's likelihood with B5's county and category levels.

### B6 result: 16-minute drive-time markets

**Drive times.**
- Built from OpenStreetMap: Geofabrik NC extract, 2.07M intersections, 4.65M one-way links.
- Speeds follow OSRM's default car profile; posted limits are used where tagged.
- Free-flow (no turn or signal delays), so times are slightly optimistic.
- Every one of 2,672 tracts searched to 32 minutes (`b6_drive_times.py`, 5 minutes in all).

**Who has no store within reach** (the study's 4,442 stores):

| | Tracts | People |
|---|---|---|
| No store within a 16-minute drive | 162 | 489,418 |
| No store within 32 minutes | 20 | 34,787 |

**On Pipeline A's store scores** (isolating B6; same regression as stage 7: population-weighted, % Black as a share, income in $10k; human labels; every reachable store weighted equally):

| % Black coefficient | A: exp(−miles) | B6: mean of stores within 16 min | B6: best store within 16 min |
|---|---|---|---|
| Availability | −0.35 | −0.62 | +0.76 |
| Accessibility | −0.55 | −1.16 | +0.78 |
| Accommodation | −0.33 | −0.86 | +1.27 |
| Affordability | −0.27 | −0.53 | +0.97 |
| Acceptability | −0.67 | −1.64 | +0.89 |
| Drive minutes to the nearest store (z) | −1.03 (straight-line miles) | −1.33 | |

All p < 0.001. R² 0.01–0.07.

- **In tracts with a higher Black share, the typical store within a 16-minute drive scores lower than in A.** The gap is about twice A's or more on every dimension.
- **The best store within reach scores higher there.** Those tracts are mostly urban, with more stores, and the maximum of more stores is higher. Access to *a* good store isn't the gap; the stores people mostly use are.
- **32-minute markets** give similar coefficients with equal weights (A scores −0.45 to −1.74; B scores −0.93 to −1.99), and Affordability keeps its negative sign. The Affordability sign flip reported before (+0.98) appeared only in the foot-traffic-weighted run. A 32-minute market in a city still covers most of the metro, so it no longer describes a neighbourhood.
- **Store local z** (each store against its shoppers' other options) ranks stores much like the statewide z (ρ 0.92–0.97). It matters most for rural stores, the ones with few competitors.
- **No foot traffic.** Teresa's method uses no foot-traffic data, and neither does B6: every reachable store counts the same (outputs end in `_equal`). An earlier version weighted stores by licensed Advan visits; it agreed in direction, and it is no longer part of the pipeline. Human labels:

  | % Black coefficient, typical store within 16 min | A scores, equal | B scores, equal |
  |---|---|---|
  | Availability | −0.62 | −0.81 |
  | Accessibility | −1.16 | −1.96 |
  | Accommodation | −0.86 | −1.45 |
  | Affordability | −0.53 | −1.80 |
  | Acceptability | −1.64 | −1.82 |

- **Caveats:**
  - Which stores *this tract's* residents use would need the per-store home block groups (the Dewey key was rejected, `grocery-foot-traffic/README.md`). Equal weights treat a corner store and a supercenter alike.
  - Stores outside NC aren't in the study, so border tracts look worse than they are.

### B7 result: sentiment from the text

- **The sentiment reader:** a 3-class logistic regression on the review vectors (low / neutral / high stars), trained on 400K reviews.
  - On 100K held-out reviews it's 74% accurate (majority class: 60%).
  - Its score correlates 0.80 with the 1–5 stars.
- Applied to each of the 2.1M sentences. A review's sentiment on a dimension is the mean over its sentences in that dimension.

| Human-gold polarity ("+" vs "−" for each consensus dimension) | Text | Stars |
|---|---|---|
| All 377 labeled pairs | **87%** | 68% (stars say "neutral" for 31%) |
| Reviews with 2–4 stars (116 pairs) | **72%** | 0% (always neutral) |

(On Claude's stand-in: 84% vs 64% on 424 pairs, 66% vs 0% on 138. Computed from the saved sentence sentiments; the classifier was not retrained.)

- The stars can't say anything about a 2–4★ review. That's almost a third of the labeled evidence. The text gets nearly three-quarters of it right.
- Clearly mixed reviews (one dimension above +0.3, another below −0.3) are rare: 1.1%. Most of the gain is on 2–4★ reviews, not mixed ones.
- Store scores from text and from stars rank stores alike (ρ 0.82–0.94).
- **Verdict:** adopt in Pipeline B. Stage 6's star signal stays in A.

### Pipeline B end to end (`b_pipeline.py`, then `b6_local_market.py --scores b --weights equal`)

**B v2 (default since 2026-11-28; switches in `b_config.py`).** Every change was tested against A and B v1 on one yardstick (section 3b, and `handoff/PIPELINE_COMPARISON.md`):
- B2 sentences (the split; their topics are no longer used for labels);
- **B9**: which dimension(s) a sentence is about, from a local zero-shot NLI model, one codebook hypothesis per dimension, thresholds tuned on the human gold;
- **B10**: good or bad, from a pretrained sentiment model per sentence (replaces B7);
- **recency weights**: a review's weight halves every 3 years, Accessibility exempt;
- B5 pooling with county and category levels;
- B6 16-minute markets, every reachable store weighted equally.

B v1 (B2 sentence topics + B4 definitions + human sentence-topic check + B7) is reproduced with `B_LABELS=topics B_SENTIMENT=b7 B_RECENCY_HALF_LIFE=0`. A star-signal variant ("B-stars") isolates the text signal.

**Coverage.** 838,668 reviews (86%) count toward at least one dimension, against 76% in A (B v1: 79%).

| Share of reviews counting toward | A | B v1 | **B v2** | People (random gold reviews) |
|---|---|---|---|---|
| Availability | 12% | 38% | **34%** | 33% |
| Accessibility | 4% | 10% | **6%** | 5% |
| Accommodation | 5% | 26% | **30%** | 20% |
| Affordability | 19% | 23% | **19%** | 24% |
| Acceptability | 64% | 53% | **67%** | 66% |

B v2's shares match what people marked, except Accommodation (over by 10 points). B v1 over-counted Accessibility (vague "location" sentences; precision 0.05 on random gold reviews, B v2: 0.36) and under-counted Acceptability.

**Store rankings against A (ρ):**

| | Availability | Accessibility | Accommodation | Affordability | Acceptability |
|---|---|---|---|---|---|
| B v2 vs A | 0.55 | 0.22 | 0.23 | 0.43 | 0.85 |
| B v2-stars vs A | 0.63 | 0.47 | 0.26 | 0.64 | 0.91 |
| B v2 vs B v2-stars | 0.87 | 0.31 | 0.83 | 0.77 | 0.92 |
| B v2 vs B v1 | 0.86 | 0.20 | 0.79 | 0.65 | 0.93 |

- B and A agree on Acceptability and differ on the four smaller dimensions (B v1 vs A: 0.57, 0.45, 0.36, 0.57, 0.86).
- Accessibility changes the most: B v2 counts far fewer reviews toward it, the real ones, so its store scores are thinner (split-half reliability 0.58, B v1 0.75) and rank differently.
- The five dimensions are more distinct: mean correlation between a store's pooled dimension scores 0.53 (B v1: 0.76).
- Convergence: store scores r-hat ≤ 1.011, no divergences; hyperparameters ≤ 1.11.

**Statewide tract regression** (B scores; B6 16-minute markets, every reachable store weighted equally; same model as stage 7). % Black coefficient:

| Outcome | A (stage 7) | B v1: typical store within 16 min | **B v2: typical store within 16 min** | B v2: best store within 16 min |
|---|---|---|---|---|
| Availability | −0.35 | −0.81 | **−0.72** | +1.03 |
| Accessibility | −0.55 | −1.96 | **−2.20** | +1.09 |
| Accommodation | −0.33 | −1.45 | **−1.44** | +1.83 |
| Affordability | −0.27 | −1.80 | **−1.41** | +0.96 |
| Acceptability | −0.67 | −1.82 | **−1.88** | +1.20 |
| Drive minutes to the nearest store | −1.03 (miles) | −1.33 | −1.33 | |

All p < 0.001 in this model.

- **Pipeline B finds the same direction as A and larger gaps,** in both versions. Statewide, tracts with a higher Black share are closer to a store, but the stores typically reachable in 16 minutes score lower on every dimension.
- **Two caveats** (section 3b):
  - **Spatial clustering:** the residuals are strongly clustered (Moran's I 0.38–0.52), and a spatial-error model shrinks these coefficients by 70–80% (B v2: −0.18 n.s., −0.70, −0.37, −0.28, −0.51).
  - **Store-score uncertainty** widens the intervals by about 1.4×.
- The best reachable store is *better* in those tracts. More stores means a higher maximum.
- R² stays small (0.02–0.16).

### Raleigh case study (`b_raleigh.py`, for Caroline's presentation)

**Stores** (Teresa's 42 matched stores; ρ with her own pooled scores):

| | Availability | Accessibility | Accommodation | Affordability | Acceptability |
|---|---|---|---|---|---|
| **A frozen** (her model on our scrape) | **0.90** | **0.95** | **0.93** | **0.91** | **0.95** |
| A NC refit | 0.16 | 0.39 | 0.63 | 0.55 | 0.94 |
| B v2 | 0.15 | 0.20 | 0.18 | 0.49 | 0.80 |
| B v1 | 0.24 | 0.11 | 0.11 | 0.42 | 0.86 |

The human labels raise A's Accommodation agreement (0.43 → 0.63); the rest move by 0.04 or less. The frozen arm doesn't use our labels.

**Tracts** (Wake; % Black coefficient; B v2 uses 16-minute markets with every store weighted equally):

| | Teresa (Table 5.3) | A, within 1 mi of her stores (63 tracts) | B v2, same tracts | A, all Wake (230) | B v2, all Wake |
|---|---|---|---|---|---|
| Availability | −0.48 | −0.19 | −0.24 | −0.38* | −0.24 |
| Accessibility | −0.24 | +0.01 | −0.05 | −0.29 | +0.33 |
| Accommodation | −0.15 | −0.50 | −0.05 | −0.20 | −0.01 |
| Affordability | **+1.64** | −0.66* | −0.22 | −0.45* | +0.38* |
| Acceptability | −0.12 | −0.51 | +0.15 | −0.65* | −0.00 |

\* p < 0.05. B v2's all-Wake Affordability (+0.38) is its only significant Wake coefficient at 16 minutes (B v1: +1.06; with foot-traffic weights, −0.05). It is not robust.

**What this means for a Raleigh talk:**
- **Use the frozen arm to compare with Teresa.** It reproduces her store rankings (ρ 0.90–0.95, D8). The NC refit and Pipeline B measure the four smaller dimensions differently, so they don't line up with her stores. They agree with her only on Acceptability.
- **Her Affordability result (+1.64) depends on her 49 stores.** It reproduces almost exactly from her own store scores (D9). With every Wake store in the data, it reverses in A (−0.45). In B it is small and unstable (B v2 +0.38 at 16 minutes, −0.14 n.s. at 8; B v1 +1.06; −0.05 with foot-traffic weights), so B can't settle it.
- **16-minute markets don't separate Raleigh tracts.** The median Wake tract reaches 105 stores within 16 minutes, so neighbouring tracts share nearly the same market. **With 8-minute markets** (median 21 stores; 213 of 230 tracts have one), the gaps appear (human labels, every store weighted equally, 211 tracts):

  | % Black coefficient, all Wake, 8-minute markets | A scores | B v2 scores | B v1 scores |
  |---|---|---|---|
  | Availability | **−2.09*** | **−3.05*** | −2.71* |
  | Accessibility | −1.10 | +0.73 | −1.97* |
  | Accommodation | −0.64 | **−1.74*** | −1.82* |
  | Affordability | −1.18* | −0.14 | −0.10 |
  | Acceptability | **−2.62*** | **−2.51*** | −2.20* |

  \* p < 0.05; bold: p < 0.01. Provisional, equal weights: A −1.92, −2.63, −1.24, −1.99, −4.15; B −3.21, −2.59, −1.98, −0.07, −2.34.

  In plain terms: in Wake, a tract whose population is 10 points more Black has typical stores within an 8-minute drive that score about 0.2–0.3 SD lower on Availability and Acceptability, in both pipelines, and lower on Accommodation in B. B v1's Accessibility gap came from vague "location" sentences and disappears with B v2's stricter labels. Affordability depends on the pipeline. The spatial caveat in section 3b applies here too. **For Raleigh, 8-minute markets are the version to present.**
- Top stores agree across methods where it matters: Lidl leads Affordability; Harris Teeter and Publix lead Acceptability and Accommodation (B v2 too).

### 3b. B8: every change tested on one yardstick (2026-11-28)

Full write-up: `handoff/PIPELINE_COMPARISON.md`. Code: `b8_harness.py` (yardsticks), `b8_compare.py` (variants), `b8_ablation.py` (the real Pipeline B per switch combination). Results: `out/b8/`.

**Yardsticks:**
- micro-F1 against the human answer key: all 242 consensus reviews, including the 20 with no access content, and separately the 145 random ones, since the rest were chosen by keyword. Fitted variants are scored by 5-fold CV; paired bootstrap for differences;
- calibration: shares against what people marked;
- polarity;
- split-half reliability;
- distinctness of the five dimensions;
- effect on store ranks and tract coefficients.

| | F1, random gold reviews | Paired difference | Adopted |
|---|---|---|---|
| A | 0.582 | | (baseline) |
| B v1 (B2 + B4) | 0.684 | +0.103 vs A (CI 0.036–0.168) | replaced |
| **B9 NLI** | **0.724** | +0.040 vs B v1 (−0.013–0.092); all 242: +0.049 (0.010–0.086) | **yes** |
| Classifier trained on the gold | 0.700 | ties B9 on all reviews | no: over-counts Availability (51% vs 33%) |
| Per-dimension thresholds on sentence topics | 0.658 | −0.026 vs B v1 | no |
| Sentence vs definitions, no topics (MiniLM; MPNet, BGE, GTE no better) | 0.580–0.620 | | no |
| Topic 0 split / B1 topics, automatic validity | 0.603 / 0.593 | | no |

- **Good or bad, polarity correct (377 pairs / 2–4★ reviews):** stars 0.68 / 0.00; B7 0.87 / 0.72; **B10 (pretrained RoBERTa) 0.96 / 0.92**.
- **Recency:** predicting each store's last-year reviews from older ones, a 3-year half-life cuts error by 8–12% on four dimensions; Accessibility doesn't improve (exempt).
- **Automatic topic validity** (trained on the 166 human topic decisions) agrees on 90% of topics but catches only 55% of the invalid ones. Refits without a human check aren't trustworthy, so B9 avoids topics altogether.
- **Spatial dependence:** tract residuals Moran's I 0.38–0.52 (p 0.005). A spatial-error model shrinks the % Black coefficients 70–80%; four of five stay significant. Report it next to the WLS.
- **Gravity weights** (exp(−minutes/τ)) agree with the 16-minute mean (r 0.74–0.88), with slightly larger gaps. **Quality-weighted E2SFCA** measures supply per resident, a different construct (r ≈ 0.35).
- **Store-score uncertainty** propagated into the tract regression adds about one standard error of spread (intervals about 1.4× wider).
- **Sixth dimension:** none of the 29 rater write-ins mention checkout; prepared food (deli, subs, hot bar, bakery: 12) is the stronger candidate.

---

## 4. Decision tests

Shared setup:
- Store scores in these tests are Teresa's raw store × dimension means before pooling, for stores with ≥ 20 reviews on that dimension.
- "ρ" is Spearman rank correlation between two versions of the store scores.
- Invalid topics (the human topic check since 2026-11-28; before, the drafted general-praise and no-clear-subject topics) are set aside.
- The gold set is the human consensus since 2026-11-28 (222 reviews with a consensus dimension; before, Claude's stand-in, 234). D3 was not rerun (it needs the topic-grid fits, which a clone doesn't have), so its gold numbers are on the stand-in.
- Code: `NC Pipeline/decisions/`. Results: `decisions/out/*.json`.

### D1. Which definition text did Teresa use, and which is better?
- **Why it matters.** Two versions exist: first-person (thesis slide 71) and third-person (`definition_text.json` in her demo folder). The text decides every topic's dimension.
- **Test.**
  - (a) Recompute her saved Raleigh topic probabilities from her saved centroids with each text.
  - (b) Score each text on the gold set: the review's own vector against the definitions, and the topic route.
  - (c) Check against her own 9 hand-scored demo topics.
- **Results.**

  | | First-person | Third-person |
  |---|---|---|
  | Reproduces her Raleigh probabilities | **max diff 0.0016, top dimension 41/41** | max diff 0.51, 21/41 |
  | Matches her 9 human-scored topics | **9/9** | 3/9 |
  | Gold hit rate, whole paragraph (direct / topic) | **0.80 / 0.81** | 0.65 / 0.60 |
  | Gold macro-F1 (balance across the 5 dims) | 0.45 | 0.40 |

  (Human gold. Stand-in: 0.79 / 0.78 vs 0.65 / 0.62; macro-F1 0.44 vs 0.40.)
  - Always guessing "Acceptability" already scores 0.74 on the human gold (0.68 on the stand-in), so first-person's higher hit rate comes mostly from Acceptability.
  - Every version finds Availability poorly (recall about 0.2).
  - The literature's one-line definitions (slide 9) are worst (0.50).
- **Verdict.**
  - **Pipeline A uses first-person.** It's provably what the thesis used.
  - Neither text is good on the four smaller dimensions. Pipeline B should write better definitions (B4).
  - One small, cheap gain: embed definitions sentence by sentence.

### D2. The Nov 4 memo: is one topic per review enough?
- **Why it matters.** If sentence-level labels changed store scores a lot, replicating Teresa alone would mislead.
- **Test.** 400 random stores (151,550 reviews, 322,541 sentences). Each sentence goes to its nearest topic, and the review counts toward the union of its sentences' dimensions. Compared with A on the gold set and on store scores.
- **Results.**

  | | Whole review (A) | Sentences |
  |---|---|---|
  | Reviews counting toward any dimension | 69% | 78% |
  | Dimensions per review | 0.97 | 1.42 |
  | Reviews counting toward Availability / Accessibility | 10.5% / 4.8% | 21.5% / 11.5% |
  | Gold precision / recall / F1 (human) | 0.72 / 0.49 / 0.58 | 0.64 / **0.68** / **0.66** |
  | Gold precision / recall / F1 (stand-in) | 0.70 / 0.45 / 0.54 | 0.63 / 0.67 / 0.65 |
  | Store-score agreement (ρ) | | 0.84–0.86 on Availability, Accessibility, Affordability; 0.91 Accommodation; 0.99 Acceptability |

- **Verdict.**
  - Replication first, as the memo recommended. Store rankings mostly survive (ρ ≥ 0.85).
  - The sentence route roughly doubles the evidence for the small dimensions and finds a third more of the gold labels. **It belongs in Pipeline B (B2), reported as a separate extension.**

### D3. How many topics: 44, 83 or 168?
- **Test.** The full stage-4 route at each cluster size, then compare gold scores and store rankings.
- **Results.**
  - Gold F1 (stand-in gold, provisional topic list; not rerun): 0.59 at 44 topics, 0.60 at 83, 0.60 at 168.
  - Store rankings against 83 topics: ρ 0.87–0.996 for 44 topics and 0.90–0.994 for 168.
- **Verdict.** **Keep 83.** The choice barely moves the results, and 83 is half the human-check work of 168.

### D4. Reassign outliers to their nearest topic?
- **Why it matters.** At fit, 57% of reviews are outliers. Teresa's saved-model reassignment leaves 1.7%.
- **Results.**
  - Reviews with a dimension: 304K → 674K.
  - Stores with ≥ 20 Availability reviews: 529 → 1,554. Accessibility: 277 → 541.
  - Store rankings with and without reassignment: ρ 0.87–0.94.
  - Reassigned outliers are about as precise on the human gold set as reviews HDBSCAN placed itself (0.70 vs 0.75; stand-in: 0.65 vs 0.75), with similar recall (0.48 vs 0.49).
- **Verdict.** **Yes, reassign.** It's what Teresa did, it triples coverage, and it barely changes the ranking of stores that were already scored.

### D5. Merge near-duplicate topics before the human check?
- **Results.**
  - In 20 of the 23 draft groups, every topic shares the same top dimension. 22 of 23 very close pairs (cosine ≥ 0.85) share it too.
  - Merging cuts what a person has to score from 83 items to 41.
  - Store rankings: unchanged for Acceptability (ρ 0.99) and Accommodation (1.00), 0.86–0.88 for the others. That shift comes from second and third labels.
- **Verdict.** **Yes, merge for the check.** Store scores keep the per-topic labels from stage 4. The app copies each group's human score to every topic in it.

### D6. Which arm feeds the final scores: Teresa's frozen Raleigh model, or a model refit on NC?
- **Results.**

  | | Frozen Raleigh model | NC refit (A) |
  |---|---|---|
  | **Raleigh reproduction**, 42 of her 49 stores, our newer scrape, ρ vs her pooled scores | **0.87, 0.90, 0.91, 0.87, 0.94** | 0.18, 0.42, 0.44, 0.54, 0.92 |
  | Gold F1 (NC reviews, human gold) | 0.53 | **0.58** |
  | Asian grocery reviews with a dimension | 55% | **74%** |

  - The two arms agree on store rankings for Acceptability (0.98) and less on the rest (0.74–0.85).
  - Stores were matched by place ID (14) and then by Google feature ID (28 more).
- **Verdict.**
  - **The method reproduces**: her model on our data recovers her store rankings. That's the trust check her plan asked for.
  - A refit model draws its own topics, so the minority dimensions get different reviews. Present both arms:
    - frozen, for comparison with Raleigh;
    - refit, for NC-specific stores (ethnic markets, dollar stores).

### D8. Does the Raleigh reproduction hold after pooling?
- **Test.** Stage 6 run for her 42 matched stores in both arms, against her thesis `store_scores.csv`.
- **Results.**

  | ρ vs her pooled store scores | Availability | Accessibility | Accommodation | Affordability | Acceptability |
  |---|---|---|---|---|---|
  | Frozen arm (her model on our scrape) | **0.90** | **0.95** | **0.93** | **0.91** | **0.95** |
  | NC refit | 0.16 | 0.39 | 0.63 | 0.55 | 0.94 |

  - NC refit on the provisional list: 0.17, 0.40, 0.43, 0.59, 0.93. The human topic check raises Accommodation.
  - Average pooled levels match too: Availability 0.54 vs her 0.56, Affordability 0.52 vs 0.53, Acceptability 0.47 vs 0.48.
  - Side finding: the `_z` column in her `store_scores.csv` is the z of the **raw** means (r = 1.00), while the thesis (eq. 4.18) says pooled. Pipeline A follows the thesis. D9 can't tell the two apart.
- **Verdict.** Her pipeline is reproduced end to end on new data. The NC refit is a different measurement of the four smaller dimensions, not a broken copy (D6).

### D9. Stage 7's unstated choices: which tracts, which units, which z?
- **Why it matters.** The thesis gives the formulas but not the units of % Black or income, or the list of Raleigh tracts.
- **Test.** Rebuild her Table 5.3 from her own 49 store scores, across tract sets, units and both z versions. Pick the combination closest to her R² values and coefficient signs.
- **Results.**
  - Best: Wake tracts within 1 mile of one of her stores (63 tracts), % Black as a share, income in $10,000s.
  - Signs agree on 78% of coefficients. Mean R² error is 0.04.
  - **Affordability matches almost exactly**: % Black 1.643 vs her 1.640 with her raw-mean z (her `_z` column), 1.666 with her saved pooled z, 1.649 with the pooled z recomputed with the sample SD; income 0.04 vs 0.041. Acceptability R² 0.41 vs 0.415. Her raw-mean z fits Affordability best and the overall R² pattern about as well (mean R² error 0.044 vs 0.041), which agrees with D8: her `_z` column is the z of raw means.
  - Distance to the nearest store matches least (her R² 0.36, ours 0.26). She probably measured distance to all supermarkets, not just her 49.
- **Verdict.** Units settled (share, $10k). Her exact tract list is unknown, so the Raleigh regression is reproduced only approximately. Ask Teresa for her tract list and her distance-to-nearest store set.

### D11. Does our code reproduce Teresa's numbers from her own inputs? (added 2026-11-28)
- **Why it matters.** D8 compares on our newer scrape, so it can't separate "different reviews" from "different method". Running Pipeline A's stage 6 on *her* reviews and labels isolates the code.
- **Test.** `decisions/d11_teresa_inputs.py`: her 25,125 Raleigh reviews with her topic labels (`raleigh_ring_reviews_with_dims.csv`; her 18 invalid topics and the outliers dropped, as her notebook 6 keeps only valid topics) through `step6_store_scores.aggregate()` and `pool_one()`, compared with her saved `store_scores.csv` (49 stores).
- **Results.**

  | | Availability | Accessibility | Accommodation | Affordability | Acceptability |
  |---|---|---|---|---|---|
  | Stores with the same review count | 49/49 | 49/49 | 49/49 | 49/49 | 43/49 |
  | Raw mean and SE, max difference (same-count stores) | 1e-16 | 1e-16 | 1e-16 | 1e-16 | 1e-16 |
  | Her z of raw means and of pooled means, max difference | 1e-15 | 1e-15 | 1e-15 | 1e-15 | 1e-15 |
  | Pooled mean, max / mean difference | 0.005 / 0.001 | 0.003 / 0.001 | 0.004 / 0.001 | 0.002 / 0.001 | 0.004 / 0.001 |
  | Pooled mean, rank agreement (ρ) | 0.998 | 1.000 | 1.000 | 1.000 | 0.999 |

  - **Counts, raw means and SEs match to machine precision.** The only difference: her saved scores hold 14 more Acceptability labels in 6 stores (1–4 each, almost all 5★) than her shared reviews file. No topic in the file explains them, so her scores came from a slightly different copy of the reviews.
  - **Pooled means agree within Monte Carlo noise** (she sampled with PyMC's default NUTS, we with nutpie; same model, priors and seed). Her own 95% intervals are 0.16–0.55 wide.
  - **Her z-scores use the population SD** (ddof=0): both her `_z` (z of raw means, as D8 found) and her `_pooled_z` match exactly with ddof=0 and are off by 2–4% with ddof=1, although her notebook cell 38 calls pandas' `.std()` (ddof=1). Stage 6 now uses ddof=0, so A's z-scores match her outputs. (Statewide this changes z by 0.01%; for 49 stores by 1%.)
- **Verdict.** **Pipeline A replicates Teresa's method exactly at the code level.** Differences from her published numbers come from inputs: our newer scrape (D8), her unknown tract list (D9) and the 14 labels above. To close them, ask Teresa for her tract list and the reviews file behind `store_scores.csv`.

### D12. How much does A's one change to Teresa's cleaning matter? (added 2026-11-28)
- **Test.** `decisions/d12_stopwords.py`: re-clean every review with only her 41 stopwords (dropping the 14 NC chain names A adds), re-embed the 21,338 reviews (2.2%) whose text changes, send them through stage 4's assignment (no refit), compare.
- **Results.** 6,202 reviews change topic and 3,766 (0.39% of all) change dimension labels. Store raw means: rank agreement ≥ 0.999 on every dimension, largest change 0.08.
- **Verdict.** Negligible. A's deviations from Teresa are now all measured: D12 (stopwords), D3 (min cluster size, forced), D11 (stage 6, exact), D1 (stage 4, exact), D9 (stage 7, inputs unknown).

### D10. Where do the definitions sit in the space the topics were clustered in?
- **Why it matters.** Stage 4 matches topics to definitions in the 384-D embedding space, but HDBSCAN found the topics in the 5-D UMAP space. If a definition lands outside "its" topics there, the matching is fragile.
- **Test.** Step 2 saved coordinates but not the fitted UMAP model. So each definition is placed by its 50 nearest reviews in 384-D: which topics those reviews are in, and their median 5-D position (`decisions/d10_definitions_in_umap.py`).
- **Results.**

  | Definition (Teresa's first-person) | Topics of its 50 nearest reviews | Share in topics stage 4 assigns to it |
  |---|---|---|
  | Availability | **topic 0 "grocery store" (48 of 50)** | 0.02 |
  | Accessibility | topic 0 (25), topic 7 parking (23) | 0.46 |
  | Accommodation | topic 19 hours and closures (24), topic 0 (23) | 0.48 |
  | Affordability | topic 48 prices (43) | 0.88 |
  | Acceptability | topic 13 clean + staff (34), topic 0 (11) | 0.78 |

  - The reviews nearest the Availability definition really are about selection ("I've never seen a DG that had produce and so many items…"). They sit in **topic 0**, the 58K-review generic "grocery store" topic.
  - The provisional rules marked topic 0 **invalid**, and so does the human check (section 5.1), so Availability's best evidence is dropped before scoring. Topic 0 also holds half the nearest reviews for Accessibility and Accommodation.
- **Verdict.**
  - Topic 0 was the most consequential call in the human check. Its label is generic, but its content isn't. **What keeping it invalid costs** (Pipeline A, human labels): Availability evidence 170,148 → 112,219 reviews (−34%), stores with ≥ 20 Availability reviews 1,856 → 1,563, Availability recall on the human gold 0.32 → 0.21, overall gold F1 0.62 → 0.58. Of the 11 random-sample gold reviews in topic 0, raters marked Availability on 5 and no access content on 3, so the content share may be nearer half than the third the second look estimated from 6 samples (small samples both ways).
  - This is also why the sentence route (B2) helps the small dimensions: splitting reviews pulls the selection, parking and hours sentences out of the generic blob.

### D7. Translate non-English reviews?
- **Results.** In a 60K-review sample, 99.5% of reviews with 8+ words are English. On very short reviews ("Gut", "Bueno") the detector is unreliable.
- **Verdict.** **No translation.** Flag the reviews and move on.

---

## 5. The human check (stage 5): how to run it

**Easiest: the shareable web page** (built 2026-11-12), tab "Check topics". Labeling runs on Suyash's page (https://claude.ai/artifact/7cCD2HedpJ97FgEmnLo2uH). It covers both hand-labeling tasks (this one and the gold set in section 6), so raters need nothing installed. Details are in section 6. The Streamlit app below still works.

```bash
cd "/home/scsapre/aspatial_food_access_research/NC Pipeline"
.venv/bin/python step5_validation_input.py                       # once: builds the topic table
.venv/bin/streamlit run apps/topic_validation_app.py --server.port 8501
# on your laptop: ssh -L 8501:localhost:8501 <vm>, then open http://localhost:8501
```

The app has four tabs:
1. **Instructions.**
2. **Merge topics.** Topics start in the draft groups from `parents_draft.csv`. "General praise" and "No clear subject" groups start as invalid / too_generic. You can move a topic, mark it valid, or start a new group, then confirm each group.
3. **Score groups.** Teresa's blinded 0–3 scoring, one merged group at a time. Model guesses are hidden.
4. **Export.** Writes `data/step5_manual_scores.csv` in Teresa's format, which stage 6 reads.

Budget about 30 min for merging and 2 min per group. A second person can score a copy for an agreement statistic.

### 5.1 The topic check as done (labels pulled 2026-11-28)

- **One rater, Suyash Sapre, on the web page**, for both topic sets. No second rater, so there is no agreement statistic for the topic check.
- **Whole-review topics (Pipeline A):** 83 topics in 26 groups; **67 valid, 16 invalid** (0, 12, 20, 23, 33, 36, 37, 38, 40, 47, 57, 60, 61, 63, 65, 80; 221,605 reviews).
- **Sentence topics (Pipeline B):** 83 topics in 30 groups (2 left with no valid member); **66 valid, 17 invalid**. Sentence topic 33 is invalid.
- **Second-look revision, 2026-11-28** (each changed note starts "[2026-11-28 second look]"):
  - Whole-review topics **1, 4, 10, 34, 42, 44** (place, brand and rating words: "nc charlotte", "food great", "dollar general", "target", "supercenter", "stars zero"; **81,558 reviews**) flipped **invalid → valid**, in a new group "Store overall: place, brand, rating words (with content)" scored Availability 2, Accessibility 1, Accommodation 1, Affordability 1, Acceptability 2. Most of their sample reviews discuss real content alongside the brand or rating words.
  - **Topic 0** ("grocery store", **57,929 reviews**) was deliberately **kept invalid**: 4 of its 6 sample reviews are pure praise. The cost is stated, not hidden: a content minority (about a third of the samples mention selection or freshness, unverified) is lost with it, and D10 showed the reviews nearest the Availability definition sit in Topic 0.
  - "Expired products" group: Availability 2 → 1.
  - Sentence topic **33** ("The food is good") **valid → invalid**: half its samples are just that sentence.
  - Sentence "Location" group: Accessibility 3 → 2, Availability 0 → 1. "Parking" group: Accommodation 0 → 1.
- **What reaches the scores.** Both pipelines use the topic check as a gate only: a topic's reviews count when it is valid, and their dimensions come from the model (stage 4 for A, B4 definitions for B). The 0–3 group scores are kept in Teresa's format for validation and are not read by any scoring step. So of the second look, only the validity flips (A topics 1, 4, 10, 34, 42, 44 in; B sentence topic 33 out) move any number. The score edits (Expired, Location, Parking) are recorded but change no output.
- **What the second look changed** (Pipeline A, against the same check without it): Acceptability evidence 548,906 → 621,896 reviews (+13%), Affordability 164,604 → 183,020 (+11%), Availability 107,642 → 112,219 (+4%; stage 4 gives only topic 34 an Availability label); the other two unchanged. Store rankings barely move (stores with ≥ 20 reviews: ρ ≥ 0.96 on every dimension). On the human gold, Acceptability recall rises 0.69 → 0.77 at the same precision (0.81), and overall F1 0.555 → 0.581. In B, making sentence topic 33 ("The food is good", 71,409 sentences, labelled Availability and Acceptability) invalid removes 37,081 reviews from Availability and 31,658 from Acceptability. **Topic 0** kept invalid costs A a third of its Availability evidence (D10).
- **Against the provisional list.** The provisional draft marked 18 topics invalid (284,316 reviews). The human check agrees on 12, keeps the six second-look topics, and adds four the draft kept (20, 57, 63, 65; 18,847 reviews). Net, 62,711 more reviews count in A than under the provisional list.
- **Human scores against the model's topic labels** (valid topics): the model's first dimension is one of the rater's top-scored dimensions for 81% of A topics and 82% of B topics. The rater put Availability on top for 28 A topics; stage 4 puts it first for 3. That gap is Teresa's first-person definition text, as in D1.

---

## 6. The gold set (our yardstick): labeling app and limits

### The shareable web labeler (recommended)

- **Link:** https://claude.ai/artifact/7cCD2HedpJ97FgEmnLo2uH. Suyash owns it and pulls the results.
- **Who can save labels:** people who open a public link from outside the organization can only view. On a personal plan, add each rater by email from the Share menu as **Editor**. Editor-level access only works while the public link is off. Raters see only their own work in the page. Only the owner sees the Results tab.
- **5 raters per review:** the page gives each rater the next review, in a shared order, that has fewer than 5 raters. Reviews fill up in order. Raters see how many people have labeled a review (`claims/` in the page's database), never their answers. The owner gets Fleiss' kappa across the 5 raters and a majority-vote consensus export (`gold_labels_consensus.csv`: a dimension counts if more than half of raters mark it).
- **Who labeled what:** every label is stored under the account that saved it. The exports carry `rater` (initials), `rater_name` and `rater_id` columns, and the Results tab warns when two people use the same initials.
- **Two tasks in one page:** "Label reviews" (the 260 gold reviews, same shuffled order and same codebook as the Streamlit app) and "Check topics" (the 83 topics in their draft groups: mark topics invalid, move topics between groups, score each group 0–3).
- **Saving:** every answer saves to the rater's claude.ai account straight away. Raters can stop and come back, and they never see each other's work.
- **For the owner, a Results tab:** progress per rater, Cohen's kappa per dimension (reviews), agreement on topic scores, review disagreements, "other subject" write-ins, and CSV downloads. The review labels match the `decisions/labels/<name>.csv` columns. The topic scores use Teresa's `step5_manual_scores.csv` format, which stage 6 reads.
- **Code:** `NC Pipeline/apps/web_labeler/` (`labeler.html`; `build_data.py` regenerates `data.js` from the same inputs). Claude can also pull everyone's labels directly from the page's database.

### The hand labeler

```bash
cd "/home/scsapre/aspatial_food_access_research/NC Pipeline"
.venv/bin/streamlit run apps/gold_labeler_app.py --server.port 8502
# laptop: ssh -L 8502:localhost:8502 <vm>  ->  http://localhost:8502
```

- **What a rater does:**
  - Types their name.
  - Reads one review at a time. Stars, store and topic are hidden.
  - Marks each dimension *not discussed / positive / negative / mixed*, or ticks *No access content*.
- **"Other subject" box:** for anything important that fits none of the five. These write-ins feed the 6th-dimension search (section 7).
- **Saving:** after every review, to `decisions/labels/<name>.csv`. Every rater sees the same shuffled order.
- **Codebook:** in the sidebar, with the judgement calls spelled out (selection → Availability; checkout and pickup → Accommodation; and so on).
- **Agreement tab:** Cohen's kappa per dimension for any two raters (Claude's stand-in counts as one), a list of disagreements to discuss, and a tally of the "other subject" write-ins.
- **Time:** about 2–3 hours for 260 reviews. Once two people have labelled, re-run the decision tests on their labels in place of Claude's.

### The gold set (human since 2026-11-28)

- **What it is.** 260 NC reviews: 170 random, plus 30 each chosen by keyword for parking/location, hours/payment and stock/selection, so the small dimensions have examples (`decisions/out/gold_sample.csv`).
- **Who labelled it** (web page, blind to stars, store, topic and each other): Suyash Sapre 260, Caroline Folsom 260, John Kearby 242, Srajan Rastogi 56, Benjamin Lake 23, Benjamin Rachunok 1 (842 labels; one more rater opened the page but saved nothing). 242 reviews have 3+ raters, 23 have 5 or more (one has 6), 18 have only 2.
- **The answer key** is the majority vote on the 242 reviews with 3+ raters (`decisions/labels/gold_consensus.csv`): a dimension counts when more than half the raters mark it, with the most common polarity. 222 of them have at least one dimension. `decisions/common.gold()` uses it automatically. Claude's earlier stand-in (`gold_labels_part*.txt`) is kept for comparison.
- **Agreement.** Fleiss' kappa on the 23 reviews with five raters (first five by rater id), and Cohen's kappa for the two raters who did all 260:

  | Dimension | Fleiss, discussed or not (23 reviews, 5 raters) | Fleiss, with polarity | Cohen, Suyash vs Caroline (260), discussed | Raw agreement, Suyash vs Caroline |
  |---|---|---|---|---|
  | Availability | 0.76 | 0.79 | 0.84 | 92% |
  | Accessibility | 0.58 | 0.52 | 0.74 | 95% |
  | Accommodation | **0.19** | 0.26 | 0.68 | 88% |
  | Affordability | 0.80 | 0.81 | 0.95 | 98% |
  | Acceptability | **0.21** | 0.50 | 0.70 | 86% |

  - **Accommodation and Acceptability are below 0.4 among the five raters.** Acceptability's low score is partly the kappa paradox: 85% of the five-rater marks say "discussed", so the few disagreements weigh heavily (with polarity it is 0.50). Accommodation is a real disagreement: checkout, layout and policies are read differently. Results on those two dimensions need a caveat.
  - The two full raters agree well on every dimension (Cohen 0.68–0.95). The five-rater estimate rests on 23 reviews only.
  - "No access content" agrees poorly (Fleiss 0.14).
- **Accuracy of each pipeline against the human answer key** (222 reviews; a review's predicted dimensions vs the consensus; precision / recall):

  | Dimension (gold count) | A (NC refit) | A frozen | B |
  |---|---|---|---|
  | Availability (101) | 0.58 / 0.21 | 0.78 / 0.07 | **0.73 / 0.71** |
  | Accessibility (26) | 0.65 / 0.42 | 0.43 / 0.46 | 0.34 / 0.54 |
  | Accommodation (53) | 0.71 / 0.28 | 0.74 / 0.26 | 0.43 / 0.57 |
  | Affordability (54) | 0.53 / 0.37 | 0.73 / 0.30 | **0.66 / 0.70** |
  | Acceptability (165) | 0.81 / 0.77 | 0.87 / 0.69 | **0.94 / 0.78** |
  | All pairs, micro F1 | 0.58 | 0.53 | **0.70** |

  On the stand-in the same F1s were 0.54, 0.50 and 0.70: the human key raises A a little and leaves B where it was. B's gain is recall on Availability and Affordability; it over-predicts Accessibility and Accommodation (precision 0.34 and 0.43). A misses four of five Availability labels.
- **Two coding choices** in the raters' rules (shared with the stand-in): "selection/variety" is Availability (Teresa's first-person text files it under Acceptability), and "layout, checkout and pickup" is Accommodation.

---

## 7. Letting the data name the dimensions (the "6th dimension" question)

**Idea.** Clustering grouped *reviews into topics* nobody named in advance. Do the same one level up and group *topics into
dimensions* by how they behave across stores. Psychologists found the "Big Five" personality traits this way: rate
many people on many adjectives, see which adjectives rise and fall together, and let factor analysis say how many
underlying traits there are. Here a store plays the person and a topic group plays the adjective.

**Two views, because "dimension" means two things:**
- **Salience**: what people *talk about* at a store, as each group's share of the store's reviews.
- **Performance**: how the store *does* on it, as the mean star signal within each group.

**Steps** (`NC Pipeline Improved/b3_discover_dimensions.py`):
1. Regress out store category, so a factor can't just mean "dollar store vs supermarket".
2. **How many dimensions?** Parallel analysis: keep a factor only if it beats the same data with each column shuffled.
3. Factor analysis with that many factors.
4. Re-fit on 50 bootstrap samples of stores, to keep only factors that come back every time.
5. Compare each factor's direction with the 5 definitions. **A stable factor that matches no definition is a candidate 6th dimension.**

**First pass** (1,395 stores with ≥ 150 reviews; the 23 draft topic groups):

| View | Dimensions the data supports | What they are (stability 0–1) |
|---|---|---|
| Salience | **6** | 1 Clean + staff (0.99) → Acceptability · 2 Prices (0.99) → Affordability · 3 **Pickup + parking + hours + checkout** (0.93): matches no definition well (best cosine 0.55) · 4 **Stock + crowding + quick trips** vs deli/bakery (0.95): no good match (0.54) · 5 **Cultural and international food** (0.91) · 6 Meat / butcher (0.93) |
| Performance | **2** | 1 Overall quality: clean, staff, stock, produce (1.00) → Acceptability · 2 Price (0.99) → Affordability |

**What this says so far:**
- **What people talk about has more structure than the 5 A's.** Two strong candidates:
  - **"The trip itself"**: pickup, parking, hours and checkout move together. In reviews this is one theme that the 5 A's split between Accessibility and Accommodation.
  - **"Cultural fit"**: international and ethnic food is its own theme.
- **How stores perform collapses to two dimensions, quality and price.** The other dimensions don't have enough reviews per store to show their own factor yet. Only 7 groups had enough reviews at 60% of stores. This is the strongest argument for B2: sentences give more evidence per store.
- **Caveats:**
  - The groups are my hand-made draft. The final run should use topics or the human-check groups.
  - Some salience factors may still reflect store type beyond Google's categories.

**Rerun done (2026-11-12):** see "B3 rerun" in section 3. Performance stays two-dimensional; checkout, service and money, and the trip itself are the sixth-dimension candidates.

**Next for B3:**
1. ~~Rerun on the B1 (mood removed) and B2 (sentence) topics, using topics, not my groups.~~ Done.
2. Name each candidate factor from its top reviews (section 8).
3. Write a definition for any candidate that survives, add it as a sixth, and check whether it takes topics that matched badly without taking topics from the other five.

---

## 8. From vectors back to words

- A topic's 384-number centroid is just the average of its reviews' vectors. Those are saved in row order, so there's never a need to map 5-D UMAP points back up.
- To put words on any vector (a centroid, a factor):
  1. The **reviews closest** to it.
  2. Its **c-TF-IDF keywords**.
  3. For a factor: the reviews at its two extremes.
  4. An LLM writes a one-line name from those, and we embed the name to check it lands back near the vector.
- True inversion (vec2text) has no ready model for MiniLM. It would mean training one, a multi-week side project.

---

## 9. Open items

**Needs people:**
- [x] **Topic check** (stage 5), **gold labels** and the **sentence-topic check**, on the labeling page. Pulled 2026-11-28 (sections 5.1 and 6).
- [x] `./run_after_labeling.sh --json <folder>` rerun on the human labels; numbers in this guide replaced (2026-11-28).
- [ ] *Optional, would strengthen the labels:* a second topic-check rater (only one person did it), and more reviews with five raters (23 now; Accommodation and Acceptability agreement is low).
- [ ] *Optional:* revisit Topic 0. Keeping it invalid costs a third of A's Availability evidence (D10).

**Needs outside answers:**
- [ ] Ask Teresa for (a) her Raleigh tract list, (b) the store set behind "distance to nearest store", and (c) whether the thesis used raw-mean or pooled z (her data file and her text disagree).
- [ ] Copy `NC Pipeline/data/exports/NC_Grocery_POIs_v2.xlsx` to the scraping repo's `Data/exports/` (on the scraping machine) and tick item 2 of `Reviews Data/HANDOFF.md`.
- [ ] Zip the scraping repo (without `Auth/` and `Data/`) from Suyash's PC and upload it to Drive.

**Analysis, can run any time:**
- [ ] B6 counts only the study's NC stores, so border tracts look worse than they are. Adding stores across the state line would fix it.
- [ ] Decide whether B6's 32-minute market stays as the sensitivity case or becomes a rural-only fallback (`E_*_fallback` already does that). (Its Affordability sign flip appeared only with foot-traffic weights.)

**Done at handoff (2026-11-15):**
- [x] Stage 7 for the frozen arm (`step7_tracts_frozen.csv`): same direction as the NC arm, smaller on Availability (−0.12) and Affordability (−0.14).
- [x] The analysis export the scraping handoff asked for: one row per review with every pipeline's labels and the censoring flags (`export_review_table.py` → `data/exports/NC_reviews_with_dimensions.parquet`).
- [x] Label import from the Results-tab CSVs (`--csv-dir`), identical to the JSON route; tests added.
- [x] `run_after_labeling.sh` and `build_drive_package.py`; handoff docs in `handoff/`.

**Done since 2026-11-10:**
- [x] B5 pooling fix (holdout-tested); B6 local markets with real drive times; B3 rerun on B1/B2 topics; B4 definitions; B7 text sentiment; Pipeline B end to end.
- [x] Store table rebuilt from freeze v2 (`export_poi_table.py`, with a test).
- [x] The 636 reviews with no star rating: Pipeline A already does exactly what Teresa's notebook 6 does. They count as "Neutral" in the counts and the SE but are left out of the mean, because their signal is missing. Nothing to fix in A. B drops them.
- [x] Haywood dropped from scope (2026-11-11).

## Changelog

- **2026-11-10**:
  - Created.
  - Pipeline A stage 4 built (`step4_match.py`, first-person definitions).
  - Decision tests D1–D7.
  - Topic-check app (`apps/topic_validation_app.py`).
  - Gold set (260 reviews).
  - Pipeline B folder with B1 (running), B2 (ready) and B3 (first pass).
  - Later the same day: B1 finished (mood removed, subjects kept). Full B2 run started.
  - Later still:
    - Pipeline A stages 6 (`step6_store_scores.py`) and 7 (`step7_tracts.py`) built, plus the frozen arm (`step4_frozen.py`).
    - Run for NC, Raleigh and Haywood. D8 (Raleigh reproduction through pooling) and D9 (Table 5.3 units) added.
    - Full B2 results added. Hand labeler (`apps/gold_labeler_app.py`) built.
    - ACS 2022 tables and the tract gazetteer downloaded to `NC Pipeline/data_external/census/`.
- **2026-11-12**: Shareable web labeler for both hand-labeling tasks (topic check and gold set): per-rater saving, blind between raters, agreement and CSV export for the owner (`apps/web_labeler/`).
  - Later the same day: each review now gets 5 raters (handed out in a shared order); rater name and account id in every export; Fleiss' kappa and majority-vote consensus export; Results tab is owner-only.
- **2026-11-12 (later)**:
  - Label import (`step5_import_web_labels.py`). Decision tests and stage 6 use human labels automatically when present.
  - Web labeler: Task 3, the sentence-topic check.
  - B3 rerun, B4, B5 (holdout + full fit), B6 (OSM drive times, Advan weights), B7, and Pipeline B end to end (`b_pipeline.py`).
  - Raleigh case study (`b_raleigh.py`) and D10 (definitions in UMAP space).
  - Store table rebuilt from freeze v2. No-star item closed. Haywood dropped. WWW and open items rewritten.
  - Raleigh with 8-minute markets added (`b_raleigh.py`).
  - Foot-traffic weights in B6 made optional (`--weights visits|equal`; Teresa's method uses none). Results hold without them.
- **2026-11-15 (handoff)**:
  - Stage 7 frozen arm run. Review-level export (`export_review_table.py`). Pipeline B's review labels moved into `b_review_dims.py` (shared by `b_pipeline.py` and the export; reproduces its counts exactly) and now saved as `out/b_review_dims.parquet`.
  - Label import accepts the Results-tab CSVs (`--csv-dir`). `run_after_labeling.sh` reruns everything after labeling; tested end to end in a sandbox with five fake raters. `build_drive_package.py` builds the Drive folder.
  - Handoff docs (`handoff/`): guides for Dr. Rachunok, Caroline and Claude, data dictionary, file manifest, final presentation. Caroline republishes the labeling page and runs labeling. The Nov 13 draft README moved to `_superseded/`.
- **2026-11-16 (storage split, no method change)**:
  - GitHub now holds the code only. Result files, working files, documents and the slides moved to the Google Drive folder (`1_Docs_and_Reports`, `2_Presentation`, `3_Datasets`), built by `build_drive_package.py`. `place_data.sh` puts the Drive data into a fresh clone; it replaces `fetch_data.sh`. No pipeline code or number changed.
- **2026-11-16 (labeling plan, no method change)**:
  - Suyash runs the labeling on his own page (https://claude.ai/artifact/7cCD2HedpJ97FgEmnLo2uH) instead of Caroline republishing it, then runs `run_after_labeling.sh` and hands the final Drive folder to Caroline. `handoff/FOR_CLAUDE.md` has the steps for when labeling is done.
- **2026-11-16 (Drive layout and docs, no method change)**:
  - The Drive folder is now `README.docx`, `docs/`, `presentation/`, `labeling/`, `data/` (was `3_Datasets`), `results/`, `code/`. `build_drive_package.py` builds that layout; `place_data.sh` takes the `data/` folder.
  - The people-facing docs (`handoff/HANDOVER.md`, `LABELING.md`, `USING_THE_DATA.md`, `DATA_DICTIONARY.md`) replace `FOR_DR_RACHUNOK.md` and `FOR_CAROLINE.md`, are tracked in git, and are built into Word by `handoff/md2docx.py`.
- **2026-11-17 (handover line, no method change)**:
  - The handover ends at raw store × dimension scores. `build_drive_package.py` writes `data/scores/store_raw_dimension_scores.csv` (`raw_store_scores()`: A and A-frozen stage 6 raw columns, B's per-review text sentiment averaged per store; SE without Teresa's 1e-6 floor, blank at n = 1; test `NC Pipeline/tests/test_raw_store_scores.py`).
  - Pooled, z-score, tract, regression and Raleigh files moved to `data/exploratory/`. The deck shows the handover line and moves the tract results to backup.
  - The labeling page (`labeler.html`, now with name sign-in) and its topic-only copy `topic_check.html` are in the repo and the Drive build.
- **2026-11-28 (human labels; rebuilt on a new machine)**:
  - Rebuilt on a new machine on 2026-11-28 after the lab VM was wiped: code from the git bundle (branch `handover/raw-store-scores` plus the uncommitted labeling-page edits), data from the Drive package (`place_data.sh`, checksums verified), Python 3.12 environment without RAPIDS (not needed unless topics are refit, which must not happen now). Review embeddings regenerated with `step1_embed.py` (2 minutes on an RTX 5000 Ada): same reviews in the same order, and `step4_match.py` on them reproduces the original step 4 labels for **100.000%** of reviews (975,388 of 975,388; topic similarities within 1e-6). The original step 4 file was kept.
  - Foot traffic dropped from the pipeline (the licensed Advan file was lost with the VM, and Teresa's method uses none). `run_after_labeling.sh` runs only the equal-weight B6 and Raleigh steps, `b6_local_market.py` and `b_raleigh.py` default to `--weights equal`, and the Drive package no longer has visits-weighted files. Every B6 and Raleigh number in this guide is the equal-weight version.
  - Exact replication check added (D11): Pipeline A's stage 6 on Teresa's own inputs. It showed her saved z-scores use the population SD (ddof=0), so stage 6 now does too (her notebook cell would give ddof=1; the effect is 1% for her 49 stores and 0.01% statewide). D9 now uses her saved z columns instead of recomputing them.
  - B5's holdout test rerun on the human labels (`--with-b5`).
  - D3 skipped: it needs `data/step3_grid/` (topic-grid fits, not in the Drive package; only a refit rebuilds them). Its result is kept from the provisional run.
  - Fixed a bug in `run_after_labeling.sh`: step 3 (`step6_store_scores.py --arm frozen`) had no `--tag frozen`, so it overwrote the NC arm's `step6_store_scores.csv` and `step6_meta.json` with frozen-arm results (and the Drive build then reported the labels as provisional). The 2026-11-15 sandbox test would have had the same problem. The VM's earlier outputs were not affected.
  - Human labels imported (pulled 2026-11-28): gold set from 6 raters (242 reviews with 3+ raters), topic checks by one rater with a second-look revision (section 5.1). Everything from stage 6 on rerun with `run_after_labeling.sh --json`. All label-dependent numbers in this guide replaced and marked; rater agreement and accuracy against the human key added (section 6); the cost of keeping Topic 0 invalid added to D10.
- **2026-11-28 (Pipeline B v2 and the B8 comparison)**:
  - B8 harness (`b8_harness.py`, `b8_compare.py`, `b8_ablation.py`): every variant scored on one yardstick against the human answer key (all 242 consensus reviews and the random 145; CV for fitted variants; paired bootstrap), plus calibration, polarity, reliability, distinctness and effect on results.
  - New switches adopted: B9 zero-shot NLI labels (`b9_nli_sentences.py`, local DeBERTa-v3-base; thresholds refit on the human gold by `b8_compare.py nli`), B10 pretrained sentiment (`b10_sentiment_sentences.py`, RoBERTa), recency weights (3-year half-life, Accessibility exempt). Switches in `b_config.py`; B v1 reproducible.
  - Tested and not adopted: per-dimension thresholds, topic-free definition matching (MiniLM, MPNet, BGE, GTE), a classifier trained on the gold, stacking, NLI gated by the sentence-topic check, larger NLI, Topic 0 split, B1 topics with automatic validity, an automatic topic-validity judge, E2SFCA, gravity (kept as a robustness check), checkout as a sixth dimension.
  - New analyses: spatial dependence of the tract regressions (spatial-error model), store-score uncertainty propagated to tracts, D12 (A's stopword change, negligible).
  - `b2_embed_sentences.py` rebuilds the sentence embeddings the Drive package leaves out (checked against the saved B2 centroids, max difference 1e-7). `run_after_labeling.sh` refits the NLI thresholds after B4.
