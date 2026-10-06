# Customer matching: what to test on, what the field reports, and what reproduces

Machine: Apple M1 Pro, 16 GB, macOS 15 (MPS, no CUDA). Runs: 2026-09-23 to 2026-09-30.
Everything below was run locally except the hosted-LLM rows of section 6 (GPT-4o, GPT-4o-mini,
GPT-6 Luna, the Jev router and the Jev decision model), run through OpenRouter on
2026-09-26 for $7.26 in total.
GPT-4 (`gpt-4-0613`) is cited, not rerun: at ~$21 it did not fit the budget.
Hosted models are as OpenRouter served them in September 2026 (Jev: snapshot
`typesafe/jev-1.13-20260917`); their quality and prices may have changed since, and every
comparison between them is for these test sets only.

This is the research behind custmatch: the experiments as they were run in September 2026, with
corrections marked where a later check changed a result. What the tool does today, and the
numbers it is measured on now, are in [guide.md](guide.md); "From this research to custmatch"
below says which findings the tool adopted, which it tried and dropped, and why.

## How to read this report

- **Sections 1-2** - the test data that matters for customer matching, and the papers people
  compare against.
- **Sections 3-6** - reproductions of published results (Magellan, Ditto, zero-shot LLMs), and new
  baselines on person records (section 4), where no common protocol existed.
- **Sections 7-11** - what those results mean once records are clustered into customers: the
  threshold and chaining (7), shared and fake contact values (8), a whole customer-matching
  process (9), graph-aware clustering (10) and golden records (11).
- **Section 12** - what it took to run on a laptop; **section 13** - what is still open.

Every section names the scripts that reproduce it; [reproducing.md](reproducing.md) has the
commands and run times.

## In short

**The field's published comparisons need care.** The classical baseline in the most-cited
deep-learning comparison is understated - a straightforward similarity-feature classifier
matches or beats it on all 12 datasets, by up to 24 F1 (section 3) - and FEBRL, the person
dataset most people reach for, is saturated: rules score 97.7 F1 and three matchers ≈99.9
(section 4). Use historical_50k or NCVR to rank methods on people.

**Blocking → a supervised pairwise matcher → a clustering pass, with the threshold tuned on
the clustering metric, not on pairwise F1.**

That last clause is the one that bites. On held-out person records a random forest at its
best pairwise threshold is 93.4% precise and scores 84.8 pairwise F1 — and transitive closure
still merges **8,200 of 12,880 records into a single cluster**, for a clustered F1 of **0.45** (on
the 0-100 scale: under half a percent).
Usable clusters need a far stricter threshold (0.95), which costs 20 points of pairwise F1.
Precision is worth much more than recall once you cluster: closure propagates a false edge
super-linearly, while a missed edge costs you once.

**On person records a transformer is worth it.** Same pairs, same splits:

| | Random forest | Ditto (RoBERTa) |
|---|---|---|
| Pairwise F1 | 84.8 | **88.2** |
| Clustered F1, threshold tuned on one half, scored on the other | 84.68 | **95.42** |
| Clustered F1, best threshold picked on the test set | 83.5 | **94.7** |
| Clustered F1 at threshold 0.5 | 0.92 | **71.5** |
| Scoring speed | instant | ~25 pairs/s |

(The picked-on-test row used a coarser threshold grid near the forest's optimum than near
Ditto's; the held-out row does not depend on it. Adjusted Rand equals clustered F1 / 100 on
these runs, so it is not a second piece of evidence.)

Ditto wins on precision, which is what closure rewards: at its best clustering threshold
(0.998) its accepted edges are 99.8% precise. It also degrades gracefully as the threshold
moves while the forest falls off a cliff. Its scores saturate near 1, so sweep thresholds up to
0.9995 — a grid that stops at 0.95 reports 88.1 instead of 94.7, which this repo did until it
was checked.

**Run it as a cascade with the forest as a veto only.** Ditto takes ~100 minutes to score 152k
pairs on a laptop. Letting the forest reject pairs it scores low and sending the rest to Ditto
scores **96.34 and 95.47** clustered F1 with the veto tuned on one half of the test people and
scored on the other - level with Ditto alone (96.38, 94.46) - while skipping 39% and 19% of
Ditto's work. (With everything picked on the full test set it skipped 56% and scored 95.4.)
Letting the forest also *accept* its confident pairs looks cheaper but loses 1–17 points held
out: each false edge it accepts goes straight into closure.

**Ditto mostly reproduces, but two of eleven runs collapsed silently** to "everything is a
match" - F1 sitting exactly on 2p/(1+p) - and Ditto's output gives no hint. It trains with zero
warmup steps, a known trigger; 10% warmup took Amazon-Google from 35.3 to 74.0 against the
paper's 74.67 (section 5).

**Graph structure helps less than it first appeared.** Requiring *bridges* — edges whose removal
splits a component — to clear a higher bar adds 0.9 to the forest but only 0.1 to a well-tuned
Ditto. An earlier +3.9 was an artefact of the threshold grid above. At 0.665 false edges per
record nothing rescues the graph: precision first, structure second.

**Clustering recovers recall that blocking discarded.** Ditto's clustered recall is 93.3%
against an 82.1% blocking ceiling — closure infers pairs no blocking key ever proposed. That
suggests a precise matcher plus closure can make up for tight blocking; it was not tested
against wider blocking (section 4 found wider blocking helped every pairwise method).

**The full process is in `scripts/customer_pipeline.py`** — contact profiling → blocking with
hub suppression → frequency-weighted features → classifier → clustering → household layer. On a
two-source pseudopeople file (20k records, 10,735 people, 4,305 households) it gets **98.53
clustered F1** held out (97.8 with the threshold picked on the test set) and **90.2 F1** on
households, with 22× fewer candidate pairs than a naive version that had no block-size cap.
Its accuracy gain over that naive version is about nil when both are tuned the same way (97.81
against 97.79): the contact handling buys fewer pairs and no junk chaining, not F1. It finds
the junk contacts perfectly, but that is true by construction - the file's junk values were
written by the same author as the junk patterns (section 9).

**An LLM can replace the hand labels — on customer-style records.** Jev labelled all 15,444
training pairs of the customer pipeline for $0.41, 98.9% correctly; the forest trained on those
labels scores 97.99 clustered F1 against 98.53 with true labels. On historical_50k its labels are
91% right — precise but missing a quarter of the matches — and the forest falls from
84.68 to 74.09; loosening the labels with 300 hand-labelled pairs makes it worse, because false
match labels teach the forest to merge people. Check the LLM's label accuracy on a few hundred
of your own pairs first.

**On customer-style records the forest is nearly enough.** Ditto trained on the same pipeline
pairs lifts clustered F1 from 98.5 to 99.1 (held out) — under a point, against 11 on
historical_50k — and that recovers half of what perfect linkage could add to the merged
records: 90.4% → 90.9% all-fields-correct against a 91.5% ceiling (test customers only).

**Linkage is only half the job.** A golden-record test set (built by regenerating pseudopeople
with noise off) shows merging recovers about half the recoverable name errors — first_name
96.15% → 97.29% against a 98.57% ceiling — and that perfect linkage would add only about a
point of all-fields-correct records (1.1 on test customers only; the 0.9 in section 11 scores
clusters that include the forest's training records). Past ~98 clustered F1 the source data,
not the matcher, is the bottleneck.

**With no labels**, use Splink (Fellegi–Sunter). With its documented settings it scores 82.79
clustered F1 on historical_50k (docs/guide.md); the 98.9 precision at 43.6 recall of section 4
is this report's own untuned Splink configuration and understates it. Seeding a matcher from
Splink's confident matches did not work (docs/guide.md: they are only the easy extremes).

**A zero-shot LLM can now match people — on the right records, with the right model.** On
genealogy-style records (historical_50k: drifting birth years, initials, no contact fields),
GPT-4o scores 67.2 F1 and GPT-4o-mini 53.8 against a random forest's 76.5 — they read a
changed birth year as a different person — and Llama-3.1-8B manages 3.1. GPT-6 Luna, a 2026
low-cost reasoning model, is the first to beat the forest: **84.7**, at $0.0001 a pair. On
customer-style records with addresses, emails and phones (synthetic, so no model can know the
people), GPT-4o reaches 95.3, Luna 97.1 and the forest 96.8. So a trained forest is as good
and free where records are rich, and a current reasoning model is the stronger zero-shot judge
of hard, contact-poor pairs - but in the pipeline itself that did not carry over (below). The
same model moved 28 points between two person tasks built the same way — measure on your own
records before choosing.

**Jev: use the decision model, not the router — and give it criteria.** Jev is TypeSafe's
decision model: typed questions in, probabilities out. Called directly as the matcher it ran all
seven test sets for $0.11 and sits at GPT-4o's level on products. Its options matter on people:
written criteria for what counts as the same person lift its F1 at the default cut-off by 6.1
points on historical_50k (95% interval +3.4 to +9.1), and criteria plus structured fields,
with a cut-off tuned on 330 of the 660 test pairs, reach **87.1** - the highest score on that
task here (Luna 84.7, the forest 76.5), for $0.016. The comparison favours Jev: 87.1 is the best
of four variants scored on the same pairs, and the forest had no tuned cut-off and training
pairs unlike the task's; trained in-distribution (section 7) the forest ranks the hard band
about as well (AUC 0.930 against 0.934). Extra questions in the same call (same household? placeholder
contact?) come free and do not hurt the match answer. Jev Router, the product that uses Jev to
pick another model per request, tied Luna on quality (±2 F1) at 4–10× the cost.

**But a zero-shot model does not belong in the clustering path.** Put Jev in the cascade instead
of Ditto — the forest vetoes, Jev judges the 67,630-pair uncertain band ($1.65) — and clustered
F1 falls to 83.0, below the forest alone (84.7), against 95.9 with Ditto (veto tuned held out). Its ranking across the
whole band (AUC 0.934 vs Ditto's 0.994) is not precise enough once transitive closure chains
records through every false edge. Best on 660 hard pairs, worst in the pipeline: benchmark the
matcher where it will be used.

## What reproduced

| Target | Published | Here | |
|---|---|---|---|
| Magellan (SIGMOD'18), 12 datasets | 37.4–100 | matched or beaten on all 12 | ✅ |
| Ditto (PVLDB'21) DBLP-Scholar | 95.80 | 95.3 | ✅ |
| Ditto DBLP-ACM | 99.10 | 98.3 | ✅ |
| Ditto Walmart-Amazon | 83.73 | 84.8 | ✅ |
| Ditto Fodors-Zagats | 100.00 | 97.7 | ✅ |
| Ditto Abt-Buy (full Ditto) | 89.33 | 85.1 | ⚠️ 4.2 below |
| Ditto Beer / iTunes-Amazon | 90.46 / 97.80 | 80.0 / 82.4 | ⚠️ 14 and ~27 test positives |
| Ditto Amazon-Google | 74.67 | 35.3 → **74.0** with warmup | ✅ after fixing a training collapse |
| LLM (EDBT'25) GPT-4o-mini, 5 sets | 70.98–90.95 | 71.98–91.98 | ✅ all within 1.1 |
| LLM (EDBT'25) GPT-4o, 5 sets | 73.56–90.47 | 74.75–90.62 | ✅ all within 1.5 |
| LLM (EDBT'25) GPT-4, 5 sets | 75.61–95.15 | — | not run (~$21); GPT-6 Luna scores 80.86–95.08 on the same sets for $0.33 |

Two of eleven Ditto runs collapsed to the degenerate "everything matches" solution — F1 sitting
exactly on 2p/(1+p) for the dataset's positive rate, with nothing in the output to say so.
Ditto trains with `num_warmup_steps=0`, the known trigger for this BERT fine-tuning failure
mode; adding 10% warmup took Amazon-Google from 35.3 to 74.0, against the paper's 74.67.

## From this research to custmatch

custmatch, the tool in this repository, was built from these findings. Some it adopted, some it
built and later removed when measurement on its own pipeline did not support them:

| Finding | In custmatch |
|---|---|
| Tune the threshold on clusters, and value precision first (section 7) | **Adopted** - the core of the tool: the threshold is chosen by closure-aware F1, cross-fitted over folds, with an in-cluster precision check (guide, "How it decides") |
| Shared and fake contacts are separable without labels (sections 8-9) | **Adopted and improved** - contacts are profiled before matching, and household contacts are classified again over *customers* after matching, which raised household-contact precision from 57.9% to 84.5% on the same file |
| Households as a separate layer, by address, not by closure (section 9) | **Adopted**, with fuzzy streets and merges on a shared household contact plus surname (guide, "Households, fake contacts and placeholders") |
| A transformer, behind a forest veto (sections 7, 9) | **Built and removed** - the tool's `--ditto` stage declined on customer-style records and needed 12,000 labels to add under a point on historical_50k (guide, "Removed in 0.1.0") |
| LLM labels instead of hand labels, where they are ~99% right (section 7) | **Adopted with a gate** - `custmatch label` labels pairs only if the model gets at least 98% of your checked pairs right, the line this section found between success and failure |
| A zero-shot LLM as the matcher (sections 6-7) | **Not used** - best on hard pairs, worst in the clustering path |
| Structure-aware clustering (section 10) | **Not adopted** - worth about 0.1 on a well-tuned matcher; correlation clustering was tried in the tool and removed (guide, "Removed in 0.1.0") |
| Blocking sets the ceiling (section 4) | **Measured everywhere** - blocking diagnostics before labelling, ceilings beside every benchmark, similarity blocking and split blocks as options; at millions of records blocking is again the main limit (guide, "Larger files") |
| Survivorship is half the job, and bounded by the source data (section 11) | **Adopted** - golden records with per-field rules, source priority, newest value with record dates, and the address surviving as one unit |
| With no labels, Fellegi-Sunter (section 4) | Splink is the baseline every result is compared against; custmatch has its own Fellegi-Sunter weight as an optional input to the forest (guide, "Blocking, and what Splink, dedupe and Zingg taught") |

---

## 1. The test data that matters

### Person / customer records (closest to "customer matching")

| Dataset | What it is | Size | Access |
|---|---|---|---|
| **FEBRL 3 / 4** | Synthetic Australian person records: name, address, DOB, SSN-like id, with generated typos | 5,000 + 5,000 records, 5,000 true links (F4); 5,000 records / 6,538 links (F3) | `recordlinkage` package (BSD-3) |
| **historical_50k** | Real people from Wikidata with injected errors; name, DOB, birth place, postcode, occupation | 50,578 records, 5,156 people, 303,961 true pairs | `splink` package (MIT) |
| **NCVR (Leipzig, Saeedi et al.)** | Real North Carolina voter records + GeCo-corrupted duplicates, multi-source | 5 sources × 1M records, 3,331,384 matches | `dbs.uni-leipzig.de/files/datasets/saeedi/5Party-ocp20.tar.gz` (CC BY 4.0) |
| **NCVR raw snapshots** | Real voter file; NCID gives ground truth across snapshots | 0.6–1.0 GB per zipped snapshot, 2005–2026 | `dl.ncsbe.gov/index.html?prefix=data/Snapshots/` (public record, real PII) |
| **pseudopeople** | Synthetic US census / tax / SSA records with noise and ground-truth ids | 10k sample bundled; Rhode Island (~1M) and US (~330M) on request | `pip install pseudopeople` (BSD-3) |
| **OpenSanctions Pairs** | Analyst-labelled person / company / vessel pairs, multilingual, cross-script | 755,540 labelled pairs | `data.opensanctions.org/contrib/training/` (**CC BY-NC**) |
| **Splink fake_1000** | Tiny synthetic people set with clerical labels | 1,000 rows, 250 entities | `splink` package |

Generators when you need your own: **GeCo**, **Febrl dsgen**, **Gecko** (MIT, SoftwareX 2024).
Faker/Mimesis produce clean fakes only — they need a separate corruptor to be useful here.

### The standard entity-matching benchmarks (what papers report on)

The **DeepMatcher/Magellan suite** is the lingua franca: Abt-Buy, Amazon-Google,
Walmart-Amazon, DBLP-ACM, DBLP-Scholar, Beer, iTunes-Amazon, Fodors-Zagats, Company, in
Structured / Dirty / Textual variants, split 3:1:1. Ready-to-use serialisations live in the
Ditto repo (`data/er_magellan/`). Sizes range from 450 labelled pairs (Beer) to 28,707
(DBLP-Scholar) and 112,632 (Company).

**WDC Products** (EDBT 2024) is the current product benchmark with controlled difficulty
(20/50/80% corner cases, seen/unseen products). **MatchGPT** publishes ~1,250-pair downsampled
test sets of the DeepMatcher datasets plus WDC 80% corner-case — these are what the LLM papers
score on.

Also surveyed: WDC LSPC v2, Machamp (CIKM 2021), Alaska (its site is dead; use the SIGMOD
contest mirrors), billiger.de Products (German offers, 2026), ICE-ID (Icelandic censuses,
2025/26), CorpFam (corporate-family matching, 2026).

---

## 2. The papers people compare against

| Paper | Venue | Contribution | Code |
|---|---|---|---|
| Mudgal et al., **DeepMatcher** | SIGMOD 2018 | Defined the benchmark suite; "Magellan" = classical features + best classical classifier | `anhaidgroup/deepmatcher` |
| Li et al., **Ditto** | PVLDB 2021 | Fine-tuned RoBERTa on serialised pairs + augmentation, domain knowledge, summarisation. Still the supervised reference | `megagonlabs/ditto` |
| Tu et al., **Unicorn** | SIGMOD 2023 | One multi-task DeBERTa + mixture-of-experts across matching tasks | `ruc-datalab/Unicorn` |
| Peeters, Steiner & Bizer, **Entity Matching using LLMs** | EDBT 2025 | Zero-/few-shot LLM matching; prompt sensitivity study; GPT-4 beats Ditto on several sets | `wbsg-uni-mannheim/MatchGPT` |
| Steiner, Peeters & Bizer, **TailorMatch** | ICDE-W 2025 | Fine-tuning open LLMs for matching; reports Llama-3.1-8B/70B zero-shot baselines | arXiv 2409.08185 |
| Wang et al., **ComEM** ("Match, Compare, or Select?") | COLING 2025 | Selecting among candidates beats pairwise matching for LLMs | `tshu-w/ComEM` |
| Fan et al., **BatchER** | ICDE 2024 | Batched prompting cuts LLM cost 4–5× | arXiv 2312.03987 |
| Zhang et al., **Jellyfish** | EMNLP 2024 | Small open models instruction-tuned for data preprocessing/matching | HF `NECOUDBFM/Jellyfish` |
| Zhang et al., **AnyMatch** | AAAI-W 2025 | Zero-shot matching from a fine-tuned GPT-2 (124M) | `Jantory/anymatch` |
| Smith et al., **OpenSanctions Pairs** | arXiv 2603.11051 (2026) | 755k labelled sanctions/PEP pairs; rule-based 91.3 F1 vs GPT-4o 99.0 | `chansmi/OSINT_entity_resolution` |
| Steiner & Bizer, **Labeling training data with LLMs** | arXiv 2606.28823 (2026) | LLM-labelled training data ≈ human-labelled for training a matcher | `wbsg-uni-mannheim/Automatic-data-labeling` |

Splink (MoJ) is the practitioner standard for person data: Fellegi–Sunter with unsupervised
EM. Its own paper reports no accuracy numbers, which is exactly why section 4 exists.

---

## 3. Reproduction 1 — Magellan (Mudgal et al., SIGMOD 2018)

`scripts/magellan_baseline.py`. Per-attribute similarity features (exact, token Jaccard,
3-gram Jaccard, Levenshtein, Jaro, Jaro–Winkler, Monge–Elkan, numeric differences), then the
best of decision tree / random forest / logistic regression / naive Bayes / SVM chosen on the
validation split and refitted on train+valid. Test F1 on the match class.

| Dataset | Paper (Magellan) | This run | Δ |
|---|---|---|---|
| Structured/Amazon-Google | 49.1 | **59.9** | +10.8 |
| Structured/Beer | 78.8 | **86.7** | +7.9 |
| Structured/DBLP-ACM | 98.4 | **98.6** | +0.2 |
| Structured/DBLP-Scholar | 92.3 | **93.8** | +1.5 |
| Structured/Fodors-Zagats | 100.0 | **100.0** | 0.0 |
| Structured/iTunes-Amazon | 91.2 | **94.7** | +3.5 |
| Structured/Walmart-Amazon | 71.9 | **78.0** | +6.1 |
| Dirty/DBLP-ACM | 91.9 | **94.7** | +2.8 |
| Dirty/DBLP-Scholar | 82.5 | **88.3** | +5.8 |
| Dirty/iTunes-Amazon | 46.8 | **67.9** | +21.1 |
| Dirty/Walmart-Amazon | 37.4 | **43.6** | +6.2 |
| Textual/Abt-Buy | 43.6 | **68.0** | +24.4 |

**Verdict: reproduced, and then some.** Every dataset matches or beats the published figure.
The classical baseline in the 2018 paper is weaker than a classical baseline has to be: with
modern string-similarity features applied to *every* attribute (including long text), Abt-Buy
goes from 43.6 to 68.0 and Dirty/iTunes-Amazon from 46.8 to 67.9. Runtime: about 8 minutes
for all 12 datasets on CPU. This matters for the field's headline claim — several "deep
learning beats classical" gaps shrink substantially when the classical side is tuned.

---

## 4. Person matching: FEBRL4 and historical_50k

`scripts/febrl_person_matching.py`, `scripts/historical50k_dedupe.py`. No published F1 exists
for these two under a common protocol (the survey found no 2023–26 paper reporting
transformer or LLM F1 on FEBRL or NCVR), so these are new baselines rather than reproductions.
Scoring is pairwise P/R/F1 against **all** true pairs, so blocking misses count against recall.

### FEBRL4 (5,000 × 5,000 records, 5,000 true links)

| Method | P | R | F1 |
|---|---|---|---|
| Deterministic rules (exact SSN-id, or name+DOB) | 100.0 | 95.6 | 97.7 |
| recordlinkage ECM (unsupervised Fellegi–Sunter) | 100.0 | 100.0 | **99.99** |
| Splink 4 (unsupervised EM, fuzzy levels) | 100.0 | 100.0 | **99.99** |
| Random forest trained on FEBRL3, tested on FEBRL4 | 99.8 | 100.0 | 99.9 |

**FEBRL4 is saturated.** Everything scores ≈100, so it cannot rank methods. It is fine as a
smoke test for a pipeline, useless as a benchmark. Use it to check that your blocking and
comparison setup is wired correctly, then move on.

### historical_50k (50,578 records, 5,156 people, 303,961 true pairs)

Nine blocking passes (name pairs, surname+DOB, postcode, birth place+surname, DOB+birth place,
surname+occupation, first-3-letter name prefixes), skipping blocks larger than 150 records.
Blocking retrieves 918,609 candidate pairs and covers **81.7%** of true pairs, which is the
recall ceiling for every matcher below.

| Method | P | R | F1 |
|---|---|---|---|
| Deterministic rules (name+DOB, full name+DOB, name+postcode) | 84.7 | 20.7 | 33.2 |
| Splink 4, unsupervised Fellegi–Sunter, threshold 0.5 | 98.9 | 43.6 | **60.6** |
| Random forest on similarity features, held-out half of the clusters | 83.3 | 76.1 | **79.6** |
| — the same RF, scored only against pairs blocking retrieved | 83.3 | 93.0 | 87.9 |

This is the benchmark to use for customer matching, not FEBRL. It separates the methods
cleanly, and the ordering is the one practitioners should expect: rules are precise and miss
most of the duplicates; unsupervised Fellegi–Sunter roughly doubles recall at similar
precision; supervised learning on the same features adds another 19 F1 — but needs labels.

Note what the numbers are really saying: Splink's precision is 98.9 while its recall is 43.6,
with this report's own configuration - a fixed 0.5 threshold and seven blocking rules. Run with
its documented settings (docs/guide.md, "On Splink's own datasets") Splink scores 82.79
clustered F1 on this dataset; the numbers here understate it. Its loss here looks like blocking
and threshold rather than scoring, though Splink's own blocking ceiling was not measured. The last row makes the point
bluntly — the same random-forest predictions score 79.6 F1 against all true pairs but 87.9
against the pairs blocking actually retrieved. Before tuning a matcher on data like this,
measure the recall ceiling of your blocking; otherwise you are optimising the wrong half of
the pipeline. Widening the blocking from six passes to nine moved every method up (Splink
57.8 → 60.6, RF 77.0 → 79.6) without touching the matcher at all.

---

## 5. Reproduction 2 — Ditto (Li et al., PVLDB 2021)

`scripts/run_ditto_all.sh`, using the authors' own code from `megagonlabs/ditto` with the
minimum changes needed for Apple Silicon (see section 12). Configuration follows the paper:
RoBERTa-base, lr 3e-5, MixDA with the per-dataset operator from the repo's
`run_all_er_magellan.py`, `--dk general`, 40 epochs on the small datasets and 15 otherwise,
test F1 taken at the best-validation epoch with the threshold tuned on validation.

Paper reference values are Table 5 of the Ditto paper (verified from the PDF): the **Ditto**
column is the full system, **Baseline** is plain RoBERTa fine-tuning with no optimisations.

I ran two configurations, because the first one turned out to be broken (see below):
**DA+DK** is full Ditto with MixDA, and **DK only** drops MixDA, matching the paper's
`Ditto(DK)` column.

| Dataset | Test positives | Paper: Ditto | Paper: Ditto(DK) | Mine: DA+DK | Mine: DK only |
|---|---|---|---|---|---|
| Structured/Beer | 14 | 94.37 | 90.46 | 55.6 | 80.0 |
| Structured/iTunes-Amazon | ~27 | 97.06 | 97.80 | 63.8 | 82.4 |
| Structured/Fodors-Zagats | ~22 | 100.00 | 100.00 | **97.7** | — |
| Structured/Walmart-Amazon | 193 | 86.76 | 83.73 | 17.2 | **84.8** |
| Structured/Amazon-Google | 234 | 75.58 | 74.67 | — | 35.3 (**74.0** with warmup) |
| Structured/DBLP-ACM | 444 | 98.99 | 99.10 | — | **98.3** |
| Structured/DBLP-Scholar | 1,070 | 95.60 | 95.80 | — | **95.3** |
| Textual/Abt-Buy | 206 | 89.33 | 81.69 | **85.1** | — |

**Four of eight reproduce within about 1–4 F1**: DBLP-Scholar 95.3 vs 95.80, DBLP-ACM 98.3 vs
99.10, Walmart-Amazon 84.8 vs 83.73 (above the published figure) and Fodors-Zagats 97.7 vs 100.
Abt-Buy was run as full Ditto (DA+DK), so its comparison is the paper's 89.33: 85.1 is 4.2
below (it happens to sit above the paper's Ditto(DK) 81.69, a different configuration). On the
datasets with enough test positives to measure, **Ditto's method holds up.**

Three do not as run (Amazon-Google recovers with warmup, below), and they fail in a specific, recognisable way.

### The failures are training collapses, not bad scores

Walmart-Amazon under MixDA scored **17.2**, and Amazon-Google without MixDA scored **35.3**.
These are not "somewhat worse" numbers. 17.2 is exactly 2p/(1+p) at Walmart-Amazon's 9.4%
positive rate — the score for labelling every pair a match — and Amazon-Google sat at 0.185,
its own all-positive score, for 10 of 15 epochs. The model had collapsed to the degenerate
solution and the threshold search then did the only thing it could.

I eliminated the mundane explanations:

- **Not the data.** Both DK-injected training files have every row and the right label split
  (Walmart-Amazon 5,568/576; Amazon-Google 6,175/699). All 18 cache files verified line-for-line.
- **Not truncation.** Only 16.8% of Walmart-Amazon pairs exceed 128 tokens, against 64.2% for
  Abt-Buy, which trained fine; Beer has 0% over and still underperformed.
- **Not a broken augmenter.** Across 400 sampled rows, `drop_col` never lost the separator and
  never emptied a side.

**MixDA makes collapse more likely but is not the cause.** The cleanest evidence is a
controlled A/B on Walmart-Amazon — same data, same seed, same settings, MixDA the only
difference: **17.2 with, 84.8 without.** Turning it off also recovered Beer (55.6 → 80.0) and
iTunes-Amazon (63.8 → 82.4). But Amazon-Google collapsed with MixDA already off, so the
augmentation cannot be the whole story.

What fits all of it is ordinary fine-tuning instability — the failure mode Mosbach et al.
(ICLR 2021) document for BERT, where a fraction of runs fall into a degenerate solution. Ditto
trains with `num_warmup_steps=0`, and no warmup is precisely the condition that literature
identifies as the trigger. MixDA plausibly raises the odds by making the early gradient signal
noisier. Two of my eleven runs collapsed outright and two more landed well below the paper —
which is also consistent with the paper reporting the best of 4 configurations × 5 seeds, a
protocol that quietly discards exactly these runs.

### The fix: 10% warmup

The Ditto patch (`patches/ditto-mps-and-fixes.patch`) adds `DITTO_WARMUP_FRAC`, a linear warmup
over that fraction of training steps. With the paper's recipe unchanged otherwise, I reran
Amazon-Google, the run that collapsed with MixDA already off, with 10% warmup. Same data, seed,
15 epochs and `--dk general`; warmup is the only change:

| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 10 | 15 |
|---|---|---|---|---|---|---|---|---|
| No warmup (test F1) | 27.8 | 18.5 | 23.3 | 18.5 | 18.5 | 18.5 | 33.8 | 35.3 |
| 10% warmup (test F1) | 57.7 | 64.0 | 72.2 | 72.3 | 71.9 | **74.0** | 72.9 | 71.8 |

At the best-validation epoch the warmup run scores **74.0 against the paper's 74.67**, up from
35.3. The no-warmup run spent 5 of its first 7 epochs on the all-positive score 18.5 and never
recovered past 35.3; the warmup run never touched it. Amazon-Google therefore reproduces too:
the recipe was fine, but the schedule was not.

One caveat on how far to lean on the exact figure: an earlier, interrupted warmup run
(`results/ditto/Structured_Amazon-Google_warmup_partial.log`) had the same settings but diverged
from epoch 1 (63.7 vs 57.7) and reached 72.3 by epoch 2. MPS training is not bit-reproducible
across runs even with a fixed seed, so treat single-run numbers here as ±2 F1. The collapse is
different: it either happens or it does not, and with warmup it did not.

I did not rerun the MixDA collapses (Walmart-Amazon, Beer, iTunes-Amazon) with warmup, so
whether warmup alone makes MixDA safe is still untested.

### What this means if you are reproducing Ditto

1. **Check for the collapse explicitly.** Compare each run's F1 against 2p/(1+p) for that
   dataset's positive rate. If it is sitting on that number, the run is dead, not merely weak —
   and nothing in Ditto's output will tell you.
2. **Run more than one seed.** The published numbers are best-of-20; a single run is not
   comparable to them, and the small datasets swing hardest.
3. **Treat `--da` as suspect** until you have a no-`--da` control.

### Where the small datasets stand

Beer and iTunes-Amazon improved a lot with MixDA off (55.6 → 80.0 and 63.8 → 82.4) but stay
below the published 90.46 and 97.80. Their test splits hold **14** and **~27** positive pairs,
so one flipped prediction moves F1 by 3–7 points, and the published figure is the best of
twenty runs. Fodors-Zagats, the third tiny dataset, reached 97.7 against 100 — it is the easy
one, near-duplicate restaurant records that Magellan also solves perfectly.

The takeaway is not that these datasets are hard but that **F1 on a test set with 14 positives
is not a measurement.** Any claim resting on Beer or iTunes-Amazon, in any paper, is carrying
a confidence interval several times wider than the differences usually being argued over.

### A bug in Ditto's augmentation

Walmart-Amazon crashed 13 seconds in, inside the authors' own code:

```
File "ditto_light/dataset.py", line 80, in __getitem__
    left, right = combined.split(' [SEP] ')
ValueError: not enough values to unpack (expected 2, got 1)
```

The MixDA `drop_col` operator can delete the `[SEP]` marker that separates the two records, and
the split then returns one piece. It is data-dependent, which is why Beer and iTunes-Amazon
survived the same operator and Walmart-Amazon did not. I patched it to fall back to the
un-augmented pair when the separator is gone (`git -C external/ditto diff`) — the augmented
example is then simply identical to the original, which is harmless to MixDA.


## 6. Reproduction 3 — zero-shot LLM matching (Peeters, Steiner & Bizer, EDBT 2025)

`scripts/llm_zeroshot_mlx.py`. Their exact downsampled test sets and their `domain-complex-force`
prompt ("Do the two product descriptions refer to the same real-world product? Answer with
'Yes' if they do and 'No' if they do not."), temperature 0, and their answer parsing (strip
punctuation, lowercase, match on "yes"). The model is **Llama-3.1-8B-Instruct, 4-bit, via MLX**,
because the environment's OpenAI key was dead at the time — so this is a like-for-like
*protocol* reproduction with a much smaller model. The GPT rows were rerun later; see
"The GPT rows, rerun" below.

| Test set (pairs / positives) | This run: Llama-3.1-8B-4bit | Published: GPT-4o-mini | Published: GPT-4 | Published: Llama-3.1-70B | Published: Ditto |
|---|---|---|---|---|---|
| Abt-Buy (1,206 / 206) | **69.10** (P 55.4, R 91.8) | 90.95 | 95.15 | 89.84 | 91.31 |
| Walmart-Amazon (1,193 / 193) | **57.86** (P 41.5, R 95.3) | 86.36 | 89.00 | 84.85 | 86.39 |
| WDC Products 80% cc (1,239 / 250) | **70.44** (P 57.1, R 92.0) | 80.84 | 88.35 | 83.67 | 84.90 |

GPT-4o-mini / GPT-4 columns are the `domain-complex-force` rows of the authors' own results
workbook; the 70B and Ditto columns are their Table 4 (best prompt per model). Run time was
about 16 minutes per test set on the laptop, at 1.3 pairs/second.

**What reproduces:** the protocol, cleanly — prompts, parsing, and test sets all replay, and
the *ordering* of the published results is confirmed: frontier models ≫ open 8B model.

**What does not:** an 8B model is not a small GPT-4. It sits 20–29 F1 points below GPT-4o-mini
on the identical pairs, and below Ditto trained on the same data. The failure is one-sided and
consistent: **recall 92–95%, precision 42–57%.** It says "Yes" to almost everything that looks
vaguely similar.

Two cautions for anyone citing 8B zero-shot numbers:

- TailorMatch reports Llama-3.1-8B zero-shot at 56.57 / 42.04 / 53.36 on these three datasets,
  which is 12–17 points below what I measured. That is **not** a contradiction: they score the
  full test splits (Abt-Buy 206 positives in 1,916 pairs, ~11%) while these are the downsampled
  sets (~17–20% positive). A matcher that over-predicts matches is flattered by a denser
  positive rate. F1 is not portable across test sets with different base rates, and the
  literature's 8B numbers are not comparable to each other unless the split is identical.
- The prompt matters as much as the model. In the authors' own results GPT-4o-mini swings from
  90.95 to 60.81 on Abt-Buy across their eight prompt variants.

### The GPT rows, rerun

`scripts/llm_zeroshot_openrouter.py`, the same prompts, parsing and test sets, with the models
pinned to the snapshots in the authors' workbook and served via OpenRouter (Azure).
`gpt-4o-mini` is requested unpinned because the pinned name is only served by OpenAI directly,
which a zero-data-retention account cannot use; 2024-07-18 is its only release.

| Test set | GPT-4o-mini published | GPT-4o-mini here | GPT-4o published | GPT-4o here |
|---|---|---|---|---|
| Abt-Buy | 90.95 | 91.98 | 90.47 | 90.62 |
| Amazon-Google | 70.98 | 71.98 | 73.56 | 74.75 |
| DBLP-Scholar | 86.11 | 86.56 | 89.76 | 89.81 |
| Walmart-Amazon | 86.36 | 86.60 | 84.04 | 84.55 |
| WDC Products 80% cc | 80.84 | 81.36 | 87.64 | 89.06 |
| Cost, all five | $0.08 | $0.09 | $1.38 | $1.48 |

**All ten reproduce, each within 1.5 F1 and all slightly above the published figure.** No
answer was unparseable on any product set. The EDBT 2025 headline — that frontier LLMs match
products zero-shot at Ditto's level without any training data — holds up as published.

GPT-4o shows the same one-sided bias as the 8B model, only milder: recall 93–99% and
precision 62–86% on products. That matters for the next subsection.

### Newer models: GPT-6 Luna, and Jev

Same protocol, 2026 models that did not exist when the paper was written. **GPT-6 Luna** is
OpenAI's low-cost reasoning model ($0.10/$0.50 per million tokens). **Jev** is TypeSafe's
*decision* model: it does not generate text, it answers typed questions with probabilities
(below). **Jev Router** (`typesafe/jev-router`) is a product built on it that uses Jev to pick
another model, and a reasoning effort, per request; over these runs it sent 58% of pairs to Luna
itself, and the rest mostly to DeepSeek V4.1 Flash, Gemini 3.8 Flash and occasionally Claude
Sonnet 5 or GPT-6 Sol. Neither accepts `temperature`, so these rows are not bit-reproducible.

| Test set | GPT-4 published | GPT-6 Luna | Jev Router |
|---|---|---|---|
| Abt-Buy | 95.15 | 95.08 | **96.21** |
| Amazon-Google | 75.61 | **80.86** | 80.66 |
| DBLP-Scholar | **88.44** | 88.11 | 87.03 |
| Walmart-Amazon | 89.00 | 92.46 | **94.39** |
| WDC Products 80% cc | 88.35 | **92.18** | 91.80 |
| Cost, all five | $16.30 | **$0.33** | $1.41 |

**Luna matches GPT-4 (within 0.4) or beats it (by 3.5–5.3) on every set, at 1/50th of the cost** — the EDBT 2025 ceiling has
moved to a model priced for high volume. **Jev is not better than Luna and costs 4–10× more**:
it wins two sets and loses two by 1–2 points, which is inside the run-to-run noise of an
unpinned model, and it inherits DeepSeek's long reasoning. That reasoning mattered for the
setup: with a 2,000-token answer cap, 128 of Jev's replies — all from DeepSeek — were cut off
mid-thought and came back empty, and on the person pairs 44 of those 55 were true matches. The
table re-asks only those at an 8,000-token cap (Luna's 5 cut-off replies likewise); 10 were
still empty. Anyone running reasoning models through this protocol should set the cap high
and count empty replies, because the parser silently scores them as "No".

**Jev as the matcher.** `scripts/jev_decisions.py` calls Jev directly through OpenRouter's
Decisions API: the two records as `state`, one yes/no ("noul") question whose wording is the
task's own prompt sentence, no criteria or examples. It returns P(match) per pair, from one
pinned snapshot (`typesafe/jev-1.13-20260917`), at $0.042 per million input tokens and nothing
for output — **$0.11 for all seven test sets**, a quarter of Luna and ~1/16th of GPT-4o.

| Test set | Jev at P > 0.5 | Jev, cut-off tuned on the other half | AUC | GPT-6 Luna | GPT-4o |
|---|---|---|---|---|---|
| Abt-Buy | 89.70 | 89.8 | 0.994 | **95.08** | 90.62 |
| Amazon-Google | 73.79 | 72.6 | 0.950 | **80.86** | 74.75 |
| DBLP-Scholar | **90.02** | 89.1 | 0.988 | 88.11 | 89.81 |
| Walmart-Amazon | 87.78 | 86.9 | 0.986 | **92.46** | 84.55 |
| WDC Products 80% cc | 86.90 | 85.7 | 0.977 | **92.18** | 89.06 |
| historical_50k person pairs | 75.88 | **85.0** | 0.948 | 84.70 | 67.20 |
| Synthetic customer pairs | 94.95 | 94.3 | 0.991 | **97.14** | 95.28 |

The tuned column picks the cut-off on a random half of each test set and scores the other half,
both ways, averaged. On products Jev sits at GPT-4o's level and below Luna. On person pairs its
probabilities are the useful part: at 0.5 it is too strict on historical_50k, like GPT-4o, but
its ranking is good (AUC 0.948), so a cut-off of 0.25 learned from 330 labelled pairs takes it
to **85.0 — level with Luna, ahead of the forest, for $0.0095**. That is the property section 7
says matters for clustering: a score you can threshold, rather than a verdict you cannot. None
of the text models offer it.

**Jev's options, one at a time.** The runs above used none of Jev's API beyond a bare yes/no
question. `scripts/jev_variants.py` changes one thing at a time on the two person tasks: written
`criteria` for yes and for no (fixed in advance from domain knowledge — clerical drift in names,
dates and contacts counts as the same person; relatives and housemates do not), records as
JSON objects with named fields instead of strings, both together, a three-way `choice`
(same person / same household / different), and one call asking four questions at once
(match, same household, and whether each record's contact is a placeholder). $0.12 for all
eight runs.

| historical_50k person pairs | F1 at 0.5 | F1, tuned on the other half | AUC |
|---|---|---|---|
| Jev, bare question (above) | 75.88 | 85.0 | 0.948 |
| + criteria | **82.02** | 84.6 | 0.961 |
| + structured fields | 66.14 | 84.5 | 0.958 |
| + both | 77.40 | **87.1** | **0.966** |

| Synthetic customer pairs | F1 at 0.5 | F1, tuned on the other half | AUC |
|---|---|---|---|
| Jev, bare question (above) | 94.95 | 94.3 | 0.991 |
| + criteria | 96.98 | 96.0 | 0.995 |
| + structured fields | 95.85 | 97.0 | 0.997 |
| + both | 96.92 | 96.7 | **0.998** |
| three-way choice, structured | 95.88 | 96.6 | 0.997 |
| four questions in one call, structured + criteria | **97.13** | **97.2** | 0.997 |

A paired bootstrap (2,000 resamples of the same pairs) separates signal from the ±1.5 a
250-positive test can resolve:

- **Criteria is the one change that clearly helps on both tasks.** On historical_50k it lifts
  F1 at 0.5 by 6.1 (95% interval +3.4 to +9.1; `scripts/jev_bootstrap.py`) — the guidance about tolerable drift removes
  most of the over-strictness that previously needed a tuned cut-off — and raises AUC on both.
- **Structured fields sharpen the ranking but make Jev stricter still** (−9.7 F1 at 0.5 on
  historical_50k), so they pay off only with a tuned cut-off.
- **Both together give the best ranking on both tasks** (AUC +0.017 on historical_50k, interval
  +0.006 to +0.029). With the cut-off tuned on 330 of the 660 test pairs, **87.1 F1 on
  historical_50k is the highest score on that task here** — GPT-6 Luna 84.7, the forest 76.5 —
  for $0.016, with the caveats in "In short": best of four variants on the same pairs, against
  an untuned forest.
- **Extra questions in the same call cost nothing in match quality.** The four-question call
  scores the best F1 at 0.5 on customer pairs (97.1) and also returns same-household at 97.1
  F1 (tuned) and placeholder-contact at 93.5 F1 per record. The dedicated contact profiling of
  section 9 still wins on the last: it finds junk values at 100% precision and recall because it
  sees how often a value recurs across the whole file, which a single pair cannot show.
- **The three-way choice matches the yes/no question on matching** and scores 97.7 F1 on
  same-household. Neither household figure is comparable to section 9's 90.2, which is for
  whole households across the full file, not for hard pairs.

So the uplift is real and cheap: **criteria plus structured fields**, with the cut-off learned
from a few hundred labelled pairs, and extra questions riding along free.

### The part that matters for customer matching

I built the same kind of test from person records — `scripts/make_person_llm_task.py` samples
660 hard pairs from historical_50k (250 positives where the two records' names differ;
410 negatives that share a surname and have >0.75 name similarity) — and ran the identical
prompt, then scored the **same 660 pairs** with classical matchers (`scripts/person_task_baselines.py`).

| Method on the same 660 person pairs | P | R | F1 | Accuracy |
|---|---|---|---|---|
| Llama-3.1-8B-Instruct, zero-shot | 80.0 | **1.6** | **3.1** | 62.6 |
| GPT-4o-mini, zero-shot ($0.009) | 89.7 | 38.4 | 53.8 | 75.0 |
| GPT-4o (2024-08-06), zero-shot ($0.14) | **99.2** | 50.8 | 67.2 | 81.2 |
| Jev Router, zero-shot ($0.65) | 96.8 | 72.4 | 82.8 | 88.6 |
| Jev 1.13 decision model, P > 0.5 ($0.0095) | 91.5 | 64.8 | 75.9 | 84.4 |
| GPT-6 Luna, zero-shot ($0.07) | 95.0 | 76.4 | **84.7** | **89.6** |
| Rule: name Jaro–Winkler > 0.9 AND same DOB | 91.7 | 13.2 | 23.1 | 66.7 |
| Random forest on similarity features, disjoint training clusters | 62.4 | 98.8 | **76.5** | 77.0 |

The 8B model answered "No" to **637 of 660** pairs. It is not a parsing artefact — the raw replies
are bare "No"s, and the misses are exactly the cases record linkage exists to handle:

```
Record 1: 'i wyatt 1746-08-03 weeford b75 5sp architect'
Record 2: 'j wyatt 1749-08-03 weeford b75 5sp architect'          -> "No"   (same person)

Record 1: 'oliverio goldsmith 1728-11-10 elphin'
Record 2: 'olivier goldsmith elphin m24 4ng'                       -> "No"   (same person)
```

Note the reversal. On product pairs the same model, same prompt, same temperature says "Yes"
to everything (precision 42–57%); on person pairs it says "No" to everything (recall 1.6%). A
general-purpose LLM has no calibrated prior about how much a name, a date of birth or an
address is *allowed* to differ between two records for the same customer — and that prior is
the entire content of the task. A random forest over string-similarity features, trained on a
few thousand pairs from other people entirely, gets 76.5 F1 on the same pairs.

**The frontier models show the same reversal, only less extreme.** GPT-4o says "Yes" to 93–99% of
matching products but to only 51% of matching people, and when it does say "Yes" to a person
pair it is right 99.2% of the time. Its accuracy (81.2) beats the forest's (77.0) because 62% of
these pairs are non-matches and it gets nearly all of those right. F1, which is about finding
the matches, is 67.2 against 76.5. GPT-4o-mini is further along the same line: 38% recall.
Three of GPT-4o's 660 replies were hedges on true matches ("The records provide limited
information…"), which the paper's parser counts as "No"; that is under 1.5 points of recall
and does not change the picture.

GPT-4o's gap is not scale alone. Zero-shot, it brings a prior about what "the same person"
means that is far stricter than these records need: a changed year of birth or a dropped first
name is, to GPT-4o, usually a different person. **GPT-6 Luna is the first model here to beat
the forest (84.7 vs 76.5)**, at 95% precision, and its short visible explanations suggest why —
it reasons about which differences are plausible clerical drift.

One caution on that number. historical_50k is built from real historical figures, and 7 of
Luna's 50 visible explanations cite outside knowledge ("…Henry de Vere, 18th Earl of Oxford,
whose birth date was 1593-02-24…"). That knowledge cuts both ways — it rejected two true matches
because "the historical Oliver Goldsmith died in 1774" — and its reasoning is hidden, so the net
effect cannot be measured from this task. A real customer file offers no such help, which is
what the next test controls for.

### Customer-style person records, where no model can know the people

`scripts/customer_person_llm_task.py` builds the same kind of task from the synthetic
two-source customer file (`customer_data.py`): 660 pairs, 250 positive, same prompt. Positives
are the same simulated person with the name written differently; negatives are different people
sharing a surname with name similarity > 0.75 — mostly household members. The records carry what
a customer file carries: name, DOB where the source has it, address, email and phone, including
the junk contacts (`xxx@xxx.com 1111111111`) and role names in name fields ("lady of house"). The
random forest is trained on hard pairs drawn from a disjoint half of the simulants.

| Method on the same 660 synthetic customer pairs | P | R | F1 | Accuracy |
|---|---|---|---|---|
| GPT-4o-mini, zero-shot ($0.010) | 98.1 | 80.4 | 88.4 | 92.0 |
| GPT-4o (2024-08-06), zero-shot ($0.17) | 93.8 | 96.8 | 95.3 | 96.4 |
| Jev 1.13 decision model, P > 0.5 ($0.010) | 95.9 | 94.0 | 95.0 | 96.2 |
| Jev Router, zero-shot ($0.23) | **99.6** | 93.6 | 96.5 | 97.4 |
| Random forest on similarity features, disjoint simulants (free) | 96.1 | **97.6** | 96.8 | 97.6 |
| GPT-6 Luna, zero-shot ($0.027) | 99.2 | 95.2 | **97.1** | **97.9** |

The picture changes completely. With contact fields to go on, GPT-4o is 28 points better than on
historical_50k and within 1.5 of the forest; Luna and the forest are level (97.1 vs 96.8, well
inside the ±1.5 a 250-positive test can resolve). (Luna's score on people it cannot know does
not show that its historical_50k lead is free of recognition - that would need historical_50k
with the names swapped - but the forest-level result here is at least not memorisation.)

**For customer matching, then:** the earlier conclusion of this section — that a zero-shot LLM
is not a matcher — was drawn from genealogy-style records alone and does not survive this test.
What holds is narrower:

1. **On records with good contact fields, a trained forest is as good as the best LLM and
   free.** An LLM adds nothing there except the cost of a call per pair.
2. **On contact-poor, noisy records, a current model beats the forest** — Luna 84.7, and Jev
   87.1 with written criteria, structured fields and a cut-off tuned on a few hundred labelled
   pairs, against 76.5 (a forest with no tuned cut-off and unlike-the-task training pairs; see
   the caveat in "In short") — and older LLMs do not. The obvious slot is the arbiter for the
   uncertain middle band that section 7 gives Ditto, and section 7 tested exactly that: Jev
   there scored 82.97 held out, below the forest alone (84.68). Being best on hard pairs in
   isolation did not make it best in the pipeline.
3. **Measure on your own records before choosing.** The same model moved 28 points between two
   person tasks built the same way. No public benchmark stands in for a specific customer file.

The other two LLM uses the 2025–26 literature supports are labelling training data (Steiner &
Bizer 2026 show Ditto trained on GPT-5.2 labels ≈ Ditto trained on human labels), which section 7
tests, and selecting among blocked candidates (ComEM, COLING 2025), which remains untested here.

---

## 7. RF vs Ditto on person records, and what clustering does to both

`scripts/person_em_build.py`, `scripts/person_ditto.py`, `scripts/person_head_to_head.py`.

Sections 4–6 left two gaps: no transformer had been run on person data, and every number was
pairwise, while a customer file needs *clusters* (golden records). This closes both.

**Setup.** historical_50k, split by person so no individual appears in two splits: 60% of
clusters for training, 15% validation, 25% test. Records are serialised in Ditto's own
`COL … VAL …` format over first name, surname, DOB, birth place, postcode, occupation and
gender. Train 12,000 pairs, validation 3,000, and the test split keeps **every** blocked
candidate pair among its 12,880 records — 152,772 pairs covering 77,704 true pairs across
1,289 people, an 82.1% blocking ceiling. Both models see identical pairs. Ditto is the
authors' `DittoModel`/`DittoDataset` with 10% warmup added, after what section 5 found.

### The finding: your pairwise threshold will destroy your clusters

The clustering pass takes every edge above a threshold, forms connected components, and scores
the resulting partition. For the random forest:

| Threshold | Pairwise P | Pairwise R | Pairwise F1 | Clustered F1 | Clusters | Largest | ARI |
|---|---|---|---|---|---|---|---|
| 0.30 (best pairwise) | 93.4 | 77.7 | **84.8** | **0.45** | 742 | **8,200** | 0.003 |
| 0.60 | 97.2 | 72.4 | 83.0 | 1.97 | 1,259 | 3,818 | 0.018 |
| 0.75 | 98.6 | 66.6 | 79.5 | 39.8 | 1,695 | 421 | 0.397 |
| 0.85 | 99.1 | 60.4 | 75.1 | 68.3 | 2,103 | 195 | 0.683 |
| 0.90 | 99.3 | 55.8 | 71.5 | 78.8 | 2,405 | 127 | 0.788 |
| 0.95 | 99.6 | 48.0 | 64.8 | **83.5** | 3,033 | 36 | **0.835** |

At the threshold that maximises pairwise F1, the matcher is **93.4% precise** — and transitive
closure still collapses **8,200 of 12,880 records into a single blob**. Clustered F1 is 0.45.
The model is not bad; the pipeline is. At 6.6% false-positive edges, a graph this dense is
past its percolation point, and a handful of wrong links is enough to chain unrelated people
together through shared surnames and birth years.

Getting usable clusters costs 20 points of pairwise F1: threshold 0.95, where pairwise F1 falls
to 64.8 but clustered F1 reaches 83.5 and the largest cluster is a plausible 36 records.

Three things follow, and they are the most directly useful results in this report:

1. **Tune the threshold on the clustering metric, not the pairwise one.** They disagree by
   0.65 of threshold here, and the pairwise-optimal choice is catastrophically wrong.
2. **Precision is worth far more than recall once you cluster.** Recall lost to a high
   threshold costs you linearly; precision lost costs you super-linearly through closure.
3. **Connected components is a bad clusterer at any threshold you would choose for matching.**
   It has no notion of cluster cohesion, so one bad edge merges two entities permanently. This
   is why production systems use size caps, correlation clustering, or hierarchical merging
   (custmatch uses a size cap and the clustered threshold; it tried correlation clustering and
   dropped it) —
   and why "we got 95% precision" is not by itself evidence that a customer file will come out
   clean.

### RF vs Ditto, head to head

Same pairs, same splits, same clustering pass.

| | RF pairwise | Ditto pairwise | RF clustered (best) | Ditto clustered (best) |
|---|---|---|---|---|
| Precision | 93.4 | **98.2** | 96.4 | 96.1 |
| Recall | 77.7 | **80.1** | 73.7 | **93.3** |
| F1 | 84.8 | **88.2** | 83.5 | **94.7** |
| Adjusted Rand | — | — | 0.835 | **0.947** |
| Largest cluster | — | — | 36 | 50 |

**The transformer wins on person records, and by far more than the pairwise numbers suggest.**
+3.4 F1 pairwise, **+11.1 clustered**, +0.112 ARI. It earns that through precision at the top of
its score range: at threshold 0.998 Ditto's accepted edges are 99.84% precise, and on a graph
that gets closed transitively, that difference compounds.

**Correction.** An earlier version of this section reported Ditto's best clustered F1 as 88.1.
That was the top of a threshold grid that stopped at 0.95. Ditto's scores saturate near 1 — 40%
of all pairs score above 0.95 — so the useful thresholds are 0.995–0.9995, and the grid never
reached them. With the tail included the optimum is **94.66 at 0.998**. The forest's optimum
(0.95) was inside the old grid and is unchanged; above it the forest only loses recall.

The threshold sensitivity is the bigger practical gap:

| Threshold | RF clustered F1 | Ditto clustered F1 |
|---|---|---|
| 0.05 | 0.24 | 26.7 |
| 0.30 | 0.45 | 62.9 |
| 0.50 | 0.92 | 71.5 |
| 0.70 | 20.0 | 77.6 |
| 0.90 | 78.8 | 84.3 |
| 0.95 | **83.5** | 88.1 |
| 0.99 | 70.2 | 92.7 |
| 0.998 | 58.1 | **94.7** |
| 0.9995 | 57.4 | 94.1 |

The forest is unusable as a clusterer below 0.7 and works only in a narrow band around 0.95.
Ditto degrades gracefully and is already at 62.9 where the forest is at 0.45. If you cannot tune the threshold
carefully — and in production, on data whose error profile drifts, you often cannot — that
robustness is worth more than the headline F1.

### Clustering recovers recall that blocking threw away

Look at Ditto's clustered recall: **93.3%** at its best threshold (95.0% at 0.95), against a
blocking ceiling of **82.1%**. That is
not an error. Transitive closure infers pairs that blocking never proposed — if A–B and B–C are
both candidates and both match, A–C is recovered even though no blocking key ever put A and C
together.

So the section 4 conclusion — that blocking recall is a hard ceiling — is only true pairwise.
With a clustering pass, a precise matcher climbs back over it: 11 points of recall here that
blocking had discarded. That inverts the usual advice. Rather than widening blocking (more
candidate pairs, quadratic cost, more chances to make a false link), it can pay to keep
blocking tight, run a high-precision matcher, and let closure do the reaching.

### What this costs

The forest trains in seconds on CPU and scores 152,772 pairs instantly. Ditto took ~30 minutes
to train and **100 minutes to score the same pairs** on this laptop — about 25 pairs/second.
For a real customer file with millions of candidate pairs that is not viable without a GPU.

### The cascade, measured

`scripts/cascade.py`. The obvious production shape is a cascade: score every pair with the
forest, and spend Ditto only where the forest is unsure. Every pair with forest score `rf`
is **rejected** if `rf <= lo`, **accepted** if `rf > hi`, and otherwise sent to Ditto; the
resulting edges are clustered exactly as above. It needs no new training or inference — both
models' scores on the identical 152,772 test pairs are already on disk.

The forest is a good rejector and a poor acceptor. Scores of 0.01 or less cover 39% of pairs
and hold only 628 of 63,824 true candidate pairs. But even above 0.99 it accepts 50 false edges,
and closure turns each one into a merge. Picked on the full test set:

| Pairs sent to Ditto | lo | hi | Clustered F1 | ARI |
|---|---|---|---|---|
| 0% (forest alone) | — | — | 83.53 | 0.835 |
| 19.8% | 0.2 | 0.95 | 89.47 | 0.895 |
| 24.6% | 0.2 | 0.98 | 92.15 | 0.921 |
| 29.7% | 0.2 | 0.995 | 93.52 | 0.935 |
| **44.3%** | **0.2** | **never** | **95.40** | **0.954** |
| 100% (Ditto alone) | — | — | 94.66 | 0.947 |

Those are picked on test, like the rest of this section, so they are optimistic. The honest
check splits the test people into two halves, tunes the cascade *and* Ditto-alone's threshold on
one half, and scores both on the other:

| Cascade, tuned on the other half | Sent to Ditto | Cascade F1 | Ditto alone F1 |
|---|---|---|---|
| Forest only rejects (A→B) | 61.3% | 96.34 | 96.38 |
| Forest only rejects (B→A) | 81.1% | 95.47 | 94.46 |
| ≤ 30% budget (A→B) | 28.2% | 95.14 | 96.38 |
| ≤ 30% budget (B→A) | 27.8% | 91.92 | 94.46 |
| ≤ 20% budget (A→B) | 19.9% | 90.52 | 96.38 |
| ≤ 20% budget (B→A) | 18.9% | 77.32 | 94.46 |

Three conclusions:

1. **Use the forest as a veto, never as an acceptor.** Letting it only reject matches Ditto
   alone out of sample (−0.04 and +1.0) while skipping 19–39% of Ditto's work held out (56%
   picked on the full test set, where the veto is `rf <= 0.2`): 39% on half B with the same veto; 19% on
   half A, where tuning picked `lo = 0` (reject only pairs the forest scores exactly 0). The small gain
   on the full set is an ensemble effect: the veto removes false edges Ditto would have kept.
2. **Letting the forest accept costs points, and the cost is unstable.** At a 30% budget the
   held-out loss is 1.2–2.5 points; at 20% it is 6–17, depending on which half you tune on.
   Every auto-accepted false edge goes straight into closure with no second opinion.
3. **The saving is real but bounded:** about 45 minutes of Ditto instead of 100 on this
   laptop. The cascade makes Ditto cheaper; it does not make it cheap.

### Can a zero-shot model replace Ditto in the band? No

`scripts/jev_cascade.py`. Section 6 found Jev — TypeSafe's decision model, with written
criteria and structured fields — at 87.1 F1 on 660 hard historical_50k pairs, ahead of Luna and
the forest. The obvious next step is a pipeline with no deep-learning training at all: the forest
vetoes as above, and Jev judges the 67,630-pair band instead of Ditto. Jev scored the whole band
for $1.65 (~$0.000024 a pair, ~17 minutes at 16 parallel calls). Same pairs, same clustering;
thresholds are tuned on one half of the test people and scored on the other:

| Clustered F1, 152,772 pairs | Picked on test | Held out (A→B / B→A) | Mean held out |
|---|---|---|---|
| Forest veto, then Ditto (above) | **95.40** | 96.34 / 95.84* | **96.09*** |
| Forest veto, then mean of Jev and Ditto | 94.53 | 96.50 / 94.86 | 95.68 |
| Ditto alone | 94.66 | 96.38 / 94.46 | 95.42 |
| Forest veto, then mean of forest and Jev | 82.26 | 90.71 / 82.86 | 86.78 |
| Forest alone | 83.53 | 88.30 / 81.06 | 84.68 |

| Forest veto, then Jev | 74.89 | 88.42 / 77.51 | 82.97 |

\* This script fixes the veto at `rf <= 0.2`, the value picked on the full test set, so its
"held out" veto rows include one test-picked parameter. With the veto also tuned on the other
half (the table above) the B→A cell is 95.47, not 95.84.

**It does not work.** On its own in the band Jev is *worse* than the forest it replaces; averaged
with the forest it gains two points with a wide swing between halves; averaged with Ditto it adds
nothing. The ranking explains it: across the band Jev's AUC is **0.934**, the forest's 0.930 and
Ditto's **0.994**. That gap looks modest pairwise, and it is exactly the gap this section's first
table shows closure punishing — every false edge Jev passes can chain two people together, and
over 67,630 pairs a 0.93-AUC scorer passes thousands.

So the two results do not conflict. The 660-pair task measures pairwise F1 on a balanced set of
deliberately hard pairs; this measures what the pairs do to a customer file. **A zero-shot model
that is best on a hard-pair benchmark can still be the worst choice inside the pipeline.** For
clustering, the matcher has to be precise across the whole band, and here only the model trained
on this data is. That is the section's opening lesson again — precision first — measured on an LLM.

### Can an LLM replace the hand labels? Only where its labels are near-perfect

`scripts/jev_labels.py`. The use of LLMs the recent literature supports (Steiner & Bizer 2026) is
labelling training pairs for a supervised matcher. Here Jev — criteria + structured fields, nothing
tuned on true labels — labels every training pair, and the forest (same features, same settings)
trains on Jev's labels instead of the truth. Hard labels take P > 0.5; soft labels enter each pair
twice, as a match weighted p and a non-match weighted 1 − p; a third variant picks Jev's cut-off on
300 randomly chosen hand-labelled pairs. Same test pairs and held-out clustering protocol as above.

| | Customer pipeline (15,444 pairs labelled, $0.41) | historical_50k (12,000 pairs, $0.28) |
|---|---|---|
| Jev label accuracy at 0.5 | **98.9%** (P 98.3, R 99.0) | 91.3% (P 97.7, R 73.4) |
| Forest on true labels | **98.53** | **84.68** |
| Forest on Jev hard labels | 97.99 | 74.09 |
| Forest on Jev soft labels | 98.03 | 72.87 |
| Forest on Jev labels, cut-off from 300 hand labels | 97.99 (cut-off 0.5) | 71.88 (cut-off 0.35: P 91.8, R 86.0) |

**On customer-style records it works: no hand labels, half a point lost.** Jev labels 98.9% of the
training pairs correctly, and the forest trained on those labels scores 97.99 held out against
98.53 on the truth, for $0.41. The 300 hand labels pick 0.5 anyway.

**On contact-poor records it fails, and more labels do not fix it.** Jev's labels are 97.7% precise
but miss 27% of true matches — the over-strictness of section 6 again — and the forest learns that
strictness: 74.09 against 84.68. Lowering the cut-off with 300 hand labels recovers recall (86%) at
the cost of precision (92%), and the forest gets *worse* (71.88): false match labels teach it to merge
people, which closure punishes far more than missed ones. Precision first, again — now in the
labels.

So LLM labelling is a real saving exactly where the task is already easy for the LLM, and not
where a supervised matcher is most needed. Measure the LLM's label accuracy on a few hundred of
your own pairs first: here ~99% was enough and ~91–93% was not.

## 8. Are shared and fake contact values detectable without labels?

`scripts/shared_value_detection.py`. Two failure modes that look identical at first glance —
one value carried by many records — but which need opposite treatment.

### Householding

**FEBRL cannot show this problem at all.** Of its 7,341 distinct addresses, 1,762 appear on more
than one record and **zero** are shared across different people; its SSN-like id behaves the
same way (4,561 repeated values, none spanning two entities). One person per address, by
construction.

historical_50k does show it, using postcode as an address proxy:

| Postcode | Records | Distinct people | Distinct surnames | Same-entity pair % |
|---|---|---|---|---|
| se1 7sg | 34 | 5 | 10 | 25.0 |
| sw1h 9aa | 28 | 4 | 6 | 32.0 |
| se1 8xz | 28 | 6 | 11 | 16.9 |
| pl1 3dq | 27 | 2 | 8 | 48.2 |

Only **25%** of the record pairs sharing the most common postcode are the same person. A rule
that treats address agreement as strong evidence is wrong three times in four on exactly the
values that fire most often.

### Disguised missing values

The academic name for `test@test.com` and `0000000000` is **disguised missing data** (Hua &
Pei, KDD 2007): syntactically valid, so no null check catches them, but semantically absent.

Neither public dataset has an email or phone field, so I injected them into FEBRL — 4% of
records given a placeholder, 1.5% given genuine household-style sharing. An unsupervised
detector separated them cleanly: `test@test.com` and `0000000000` flagged (400 records each),
of whose record pairs **0.01%** are the same person, while 75 household-like values (2–4
records, low surname diversity) were kept separate.

### The signature

Frequency alone cannot tell them apart; the diversity of the surrounding fields can.

| | Records per value | Co-field diversity | Treatment |
|---|---|---|---|
| Real personal identifier | 1–2 | low | full weight |
| Household share | a few | **low** (same surname or address) | household evidence, not identity |
| Junk / disguised missing | dozens+ | **high** (nothing agrees) | drop the value |

Section 9 puts this to work, where the same detector reaches 100% precision and recall on junk
values and 96.9% recall on genuinely shared household contacts.

## 9. A customer-matching process that handles fake contacts and households

`scripts/customer_data.py`, `scripts/customer_pipeline.py`.

Built on **pseudopeople**, because it is the only public option with both `simulant_id`
(identity truth) and `household_id` (household truth) — you cannot otherwise tell an
over-merge from a household co-occurrence. Two sources with deliberately different fields,
as in real MDM:

- **CRM** = Decennial Census 2020: names, DOB, residential address, 10,231 records
- **Billing** = W-2/1099 2020: names, SSN, mailing address, employer, 9,903 records

No shared strong key: no DOB in billing, no SSN in the CRM. 10,735 people, 4,305 households,
6,712 people present in both sources. Email and phone were injected with a labelled mix —
50% personal, 25% household-shared, 15% junk placeholders (`test@test.com`, `0000000000`,
`5555555555`, …), 10% missing — plus a 10% chance a person's contact differs between sources.

### The pipeline

| Stage | What it does |
|---|---|
| 1. Profile contacts | Classify every email/phone value as personal / household / junk from value frequency, co-field diversity and syntax. No labels. |
| 2. Block | Multi-pass on name, address and contact, with hub suppression; junk values never become blocking keys. |
| 3. Features | Similarity features; contact agreement weighted by how *rare* the value is (`1/(1+log n)`), junk treated as missing, household contacts down-weighted to 0.35. |
| 4. Match | Random forest over candidate pairs, trained on a disjoint half of the people. |
| 5. Cluster | Connected components, threshold tuned on the **clustering** metric. |
| 6. Households | A separate layer: each customer placed at its modal address, households formed by address — *not* by closure. |

### Results

| | Pathology-aware | Naive |
|---|---|---|
| Candidate pairs | **48,759** | 1,064,490 |
| Blocking recall | 99.5% | 99.7% |
| Pairwise F1 | 98.16 | 98.22 |
| Clustered F1 | **97.81** | 97.39 |
| Adjusted Rand | **0.978** | 0.974 |
| False merges | **85** | 98 |
| Junk contact detection | **100% P / 100% R** | not attempted |
| Household contact detection | 57.9% P / **96.9% R** | not attempted |
| Household partition | **90.2 F1**, ARI 0.902 | not attempted |

**Junk detection is exact**: all 8 junk emails and all 7 junk phones found, nothing else
flagged. The rule that does it is `frequency ≥ 8 AND surname-diversity > 0.5 AND
address-diversity > 0.5`, plus syntactic patterns. The address-diversity clause is what
separates junk from a large household — a big family is diverse in surname but *not* in
address; `test@test.com` is diverse in both.

**Household-shared contacts**: 96.9% recall at 57.9% precision, over the 444 values actually
shared by two or more people. The discriminator that made this work is **first-name
diversity** — John and Jane share a household address, whereas one person's duplicate records
across two systems share a first name. Recall is the metric that matters here: the cost of
missing a shared contact (trusting it as identity evidence) is far higher than the cost of
being over-cautious with one.

**Households**: 90.2 F1 against `household_id`, at 88.2% recall against a ceiling of
89.5% — the share of true household pairs that agree on an exact address. So the household
layer is essentially at the limit of what the address field supports. (An earlier version
reported 89.6: each customer's household is their most common address, and ties were broken
by iterating a Python set, whose order changes with per-run string hashing. Ties now go to the
address seen first, and the result is identical across hash seeds.)

### Two things this run taught me that I did not expect

**1. The supervised matcher largely defends itself.** The naive pipeline — contacts trusted as
keys, no junk detection — still reached 97.39 clustered F1 with its threshold tuned pairwise,
and **97.79** with it tuned on clustered F1 like the aware pipeline's 97.81. A random forest
trained on data that *contains* junk contacts learns on its own that an email match with
mismatched names means little. Tuned the same way, the pathology handling is worth about
nothing in F1; the 0.4 difference in the table comes from how the naive threshold was chosen.
(Both thresholds were picked on the test people's truth; held out, the aware pipeline scores
98.53 - the Ditto comparison below.)

Where it is decisively worth it is everything else: **22× fewer candidate pairs** (1.06M → 49k,
because junk values form enormous blocks - against a naive version with no block-size cap),
a junk list you can feed back to form validation (100% precise here by construction: this
file's junk values were written by the same author as the junk patterns), a household layer
you cannot otherwise build, and weights that are auditable rather than implicit in a forest.

**2. Whether the pairwise threshold is dangerous depends on graph density.** Section 7 found a
93.4%-precise matcher collapsing 8,200 records into one cluster on historical_50k. Here the
same mistake costs almost nothing — the largest cluster is 9 records, and pairwise-tuned
clustering lands within 0.5 F1 of cluster-tuned. The difference is records per entity:
historical_50k has ~10 with dense blocking, this file has ~2. **A hypothesis from these two
files, which differ in many ways at once:** chaining is a percolation effect, so the risk
grows with how many records per customer you hold. A file with one row per customer per system
would then be fairly safe; a file with years of interaction history would not.

### Ditto on these records

`scripts/customer_ditto.py`. Ditto had only been run on historical_50k, where it beats the forest
by 11 clustered F1. Here it is trained on the pipeline's own training people (85%, with 15% held
back to pick the epoch; 12,108 pairs, 3 of 5 epochs, ~45 minutes on the laptop) and scores the
pipeline's own 14,997 test pairs. It sees the fields the forest's features use, with contacts the
profiler flags as junk blanked, as the forest's features already treat them — so the matcher is
the only difference. Thresholds are tuned on one half of the test people and scored on the
other:

| Customer pipeline, 14,997 test pairs | Picked on test | Held out (A / B) | Mean held out |
|---|---|---|---|
| Random forest (the pipeline above) | 97.81 | 98.49 / 98.58 | 98.53 |
| Ditto alone | 98.69 | 99.00 / 99.28 | **99.14** |
| Forest veto, then Ditto | **98.78** | 99.12 / 99.16 | **99.14** |

**Ditto helps here too, but by under a point** — against 11 on historical_50k — and on both
independent halves. The forest row reproduces the pipeline's 97.81 exactly, so the comparison is
like for like. (The held-out figures sit higher than the picked-on-test ones because each half
drops the pairs that cross into the other, and with them some chances to merge wrongly.) The
gap is small because the forest has little left to miss: with exact addresses, emails and phones
on most records, the easy evidence is already decisive, which is also why the best zero-shot LLMs
and the forest tie on these records in section 6. Section 11 prices what the remaining point is
worth.

## 10. The match graph in Kuzu, and structure-aware clustering

`scripts/kuzu_graph.py`. The person-record graph — 12,880 records, 152,772 candidate edges —
loaded into an embedded Kuzu database, each edge carrying its RF and Ditto probability, all 12
similarity features, and the ground-truth label for audit.

**The port is faithful.** Kuzu's `algo` extension runs weakly-connected-components over a
filtered projection, so the match threshold becomes a `WHERE` clause. It reproduces the scipy
numbers exactly: 0.45 clustered F1 at 0.30, 83.53 at 0.95.

```
CALL PROJECT_GRAPH('G', {'Record': 'n.rec_id >= 0'}, {'CANDIDATE': 'r.rf_prob > 0.95'})
CALL weakly_connected_components('G') RETURN node.rec_id, group_id
```

### What the graph store bought that scipy did not

**A diagnosis.** One query over accepted edges, grouped by surname, found the cause of the
giant component:

| Surname | Accepted edges |
|---|---|
| *(blank)* | 3,801 |
| baronet | 1,320 |
| moore | 425 |
| jones | 350 |

A blank surname and the title "baronet" — an occupation leaking into a name field — generate
more accepted edges than the four commonest real surnames combined. That is the same
hub/junk-value pattern as §8, found here by a two-line query instead of a re-run.

**Provenance on any merge.** Every wrong merge can be inspected with its features attached:

| Record A | Record B | prob | surname_sim | dob_exact |
|---|---|---|---|---|
| charlie barkley 1759-01-01 | rachel barkley 1743-01-01 | 0.89 | 1.00 | 0 |
| henry young 1842-02-01 | george young *(no dob)* | 0.86 | 1.00 | 0 |

Same surname, different first name, conflicting or missing DOB — siblings and spouses, exactly
the household-adjacent confusions from §8. In production this is what makes a targeted unmerge
possible: you can find the single edge responsible rather than rebuilding the cluster.

### Bridges: clustering that uses graph structure

A **bridge** is an edge whose removal splits a component — a single point of failure, where one
wrong link merges two whole groups. That is precisely the percolation mechanism. So: build the
graph at a permissive threshold, but require any *bridge* to clear a much higher bar, and
iterate (removing bridges creates new ones).

Both rules tuned on the same fine grid (`scripts/cascade.py`):

| Model | Best plain connected components | Best bridge-aware | Δ |
|---|---|---|---|
| Random forest | 83.53 (th 0.95) | **84.39** (base 0.90, bridges ≥ 0.995) | +0.9 |
| Ditto | 94.66 (th 0.998) | 94.80 (base 0.998, bridges ≥ 0.999) | +0.1 |
| Cascade, forest veto | 95.40 (th 0.995) | 95.51 (base 0.98, bridges ≥ 0.999) | +0.1 |

**Correction.** This section first reported bridges lifting Ditto from 88.10 to 92.04. That
compared a bridge rule allowed to demand 0.99 against a plain threshold capped at 0.95, so most
of the "gain" was just a stricter threshold. Tuned fairly, bridges are worth about 0.1 on Ditto
and 0.9 on the forest. The idea is sound — the edges it cuts really are the ones chaining
people together — but a well-calibrated matcher with a well-chosen threshold has already
dropped most of them. Bridge-aware clustering helps a weaker matcher a little; it is not a
substitute for tuning the threshold on the clustering metric.

### The limit: structure cannot rescue a low-precision matcher

At the pairwise-optimal threshold 0.30, where the RF has 0.665 false edges per record, nothing
worked:

| Fix | Clustered F1 | Largest cluster |
|---|---|---|
| Plain connected components | 0.45 | 8,200 |
| Bridge-aware | 0.73 | 6,353 |
| Hub suppression (blank/baronet) | 1.10 | 4,732 |
| Both together | 1.44 | 4,138 |

Only 324 of the accepted edges were bridges. Above the percolation threshold the false edges
form a dense web, not a chain, so there is no small set of cuts that separates it. The same
fix applied to Ditto at the same base threshold gives 79.8, because Ditto's false-edge density
is far lower.

**So the ordering is: precision first, structure second.** Get the false-edge density below the
percolation point — which is a matcher and blocking problem — and only then does structure-aware
clustering add anything — and on a well-tuned matcher that is under a point. Applied the other
way round it buys nothing.

## 11. Golden records: does the merged record say the right thing?

`scripts/golden_record.py`.

Every benchmark in sections 3–10 — and every benchmark in the literature surveyed in section 2
— scores only **linkage**: which records belong to the same customer. None of them scores
**survivorship**: given a cluster of noisy records, what should the surviving record contain?
That is half of what a customer master actually does, and it had gone untested here.

pseudopeople closes the gap, because it can regenerate the identical population with noise
disabled (`config=psp.NO_NOISE`), giving the true value of every field for every person.

### How much is actually recoverable

| Field | Raw records correct | Best survivorship rule | Ceiling (true value present in the cluster) |
|---|---|---|---|
| first_name | 96.15 | **97.29** | 98.57 |
| last_name | 97.05 | **98.13** | 98.91 |

With perfect linkage handed in, merging recovers about **half** of the available error on
names — first_name 96.15 → 97.29 against a ceiling of 98.57 — and the remaining ~1.4% is
unrecoverable because *no record in the cluster holds the true value*. No survivorship rule
can invent information that is not there.

### Why modal voting underperforms here

| Strategy | All fields correct (oracle clusters) | first_name | last_name |
|---|---|---|---|
| most_complete (modal, then trusted source) | 90.38 | **97.29** | **98.13** |
| most_common (modal) | 90.34 | 97.26 | 98.10 |
| longest | 89.73 | 97.17 | 97.82 |
| first_seen / source_priority | **91.38** | 96.66 | 97.79 |

This file has **1.9 records per person**. With two records and a disagreement there is no
majority to take — modal voting degenerates to a coin flip, which is why it beats
first-record-wins on names by only ~0.6 points. Survivorship rules earn their keep when
entities carry many records; on a two-source file they barely matter.

Two honest caveats on that table:

- `first_seen` and `source_priority` are identical here because the CRM rows are concatenated
  first, so the "first" record is always the CRM one.
- They lead on *all fields correct* only because of how I defined truth: the truth table takes
  the census (residential) address, while billing holds a mailing address that legitimately
  differs. Any rule preferring CRM is therefore favoured on the two address fields. **The name
  fields are the clean comparison**, and there the modal rules win.

### Linkage error vs survivorship error

| | All fields correct |
|---|---|
| Predicted clusters (our pipeline, 97.8 clustered F1; includes the forest's training records) | 90.46 |
| Oracle clusters (perfect linkage) | 91.38 |

Perfect linkage would buy **0.9 points** of golden-record accuracy (1.1 on test customers
only, section 9's Ditto run: 90.41 against 91.52). The other ~8.6 points of
error are noise in the source data that survivorship cannot undo. That is worth knowing before
spending another month on the matcher: at this level of linkage quality, **the matcher is no
longer the bottleneck — the source data is.**

That was a bound; section 9's Ditto run lets it be measured with a real, better matcher. On the
pipeline's test customers (`customer_ditto.py golden`, the same survivorship code):

| Clusters from | All fields correct | first_name | last_name |
|---|---|---|---|
| Random forest (98.53 held-out clustered F1) | 90.41 | 96.75 | 97.65 |
| Forest veto, then Ditto (99.14) | 90.93 | 97.05 | 97.90 |
| Perfect linkage | 91.52 | 97.37 | 98.08 |

Ditto recovers **half of what perfect linkage could add** — +0.5 of a possible +1.1 points —
for a fine-tuned transformer and ~45 minutes of laptop compute. The bound holds with a real
matcher: past ~98 clustered F1, a better matcher moves the merged record by tenths of a point,
and the ~8.5 points of error left are in the source data.

## 12. What had to change to run this on a laptop, and what it costs

| Deviation | Reason | Effect on comparability |
|---|---|---|
| Ditto `max_len` 128 instead of the paper's 256 | At 256 a training step takes **76 s** on this machine (it exceeds RAM and swaps); at 128 it takes **0.9 s** | Truncates the longest records. Mainly affects Abt-Buy (long descriptions) and Company; the structured sets serialise well under 128 tokens |
| Ditto eval batch `batch_size*2` instead of `*16` | The 512-row eval batch was the single biggest memory spike | None — inference only |
| `apex` fp16 removed, device `mps`, `AdamW` from `torch.optim` | apex is CUDA-only | fp32 instead of fp16; if anything slightly more accurate, and slower |
| spaCy `en_core_web_lg` freed after preprocessing | It stayed resident (~1 GB) through training | None |
| One run per dataset (`run_id 0`) instead of the paper's averaged repeats | Time | Single-run variance: treat single runs as ±2 F1 (section 5); on Beer and iTunes one flipped prediction moves F1 3–7 points |
| Local Llama-3.1-8B-Instruct (4-bit) for the first LLM pass | The `OPENAI_API_KEY` in the environment returned 401 | Different model class; compared against published 8B numbers. GPT-4o and GPT-4o-mini were later rerun directly (section 6); GPT-4 remains cited |
| GPT models via OpenRouter, served by Azure, not OpenAI's API | The only key available; the account requires zero data retention, which excludes OpenAI's own endpoint | Same pinned snapshots; results land within 1.5 F1 of published on all ten runs |
| GPT-6 Luna and Jev Router without `temperature`, 2,000-token answer cap (8,000 for re-asks) | Reasoning models reject `temperature`; their thinking counts against the cap | Not bit-reproducible; Jev's model choice can change over time. Cut-off replies were re-asked, 10 of 128 still empty and scored "No" |

**Machine note.** Throughput here is dominated by memory, not by the GPU. With Docker
Desktop's VM holding 10 GB of the 16 GB, any job of mine above ~4 GB pushes the machine into
swap and everything slows by 10–60×. Two of my own jobs running at once was enough to take a
13.5-second Ditto epoch to ten minutes. If you want to rerun this, run one job at a time, or
stop Docker first. Two specifics worth knowing if you hit the same wall:

- PyTorch's MPS caching allocator grew to ~11 GB of driver memory while only ~2 GB of tensors
  were live. `torch.mps.empty_cache()` per epoch keeps it bounded.
- Ditto pads with token id 0, which is `<s>` for RoBERTa, and passes no attention mask. So any
  change that increases padding actively hurts accuracy: bucketing the padded length to a
  multiple of 32 cost ~30 points of validation F1 on Beer before I reverted it.
- **The `--dk` knowledge injector caches its output as `<file>.dk` and reuses it whenever the
  file exists and is non-empty — including a half-written one from an interrupted run.** This
  silently cost me a Walmart-Amazon run: the cached "training set" held 203 of 6,144 pairs, the
  run finished in 16 minutes instead of two hours and scored 28.5 F1, and nothing in the output
  said anything was wrong. I patched `transform_file` to treat a cache as valid only when its
  line count matches the input. **If you kill a Ditto run during preprocessing, delete the
  `.dk` files before restarting**, or check them:
  `for f in data/er_magellan/*/*/*.txt; do [ -f "$f.dk" ] && echo "$(wc -l <"$f") $(wc -l <"$f.dk") $f"; done`

## 13. What is still open

Updated October 2026. Of the next steps this section first listed, the NCVR benchmark has since been
run on the Leipzig files up to all 5 million records, LLM labelling was tested (section 7), and
blocking became a research thread of its own (guide, "Blocking, and what Splink, dedupe and Zingg
taught" and "Larger files"). What remains:

1. **Validate on a real customer file.** Every result here and in the guide is on public or
   generated data, and the generated files' errors were written by the same author as the fixes
   that handle them. One real file, with a few hundred labelled pairs, would test more than any
   further benchmark.
2. **Blocking at millions of records.** On all 5 million NCVR records the keys chosen on a
   200,000-person sample stopped working - blocks outgrow the size limit and true pairs are never
   compared - and clustered F1 fell from 95.6 to 84.5; splitting oversized blocks and more random
   labels won back 2.9 points (guide, "Larger files"). Keys and limits that adapt to the file's
   size are the open problem.
3. **Real drift: NCVR from the raw snapshots.** The Leipzig benchmark has real names but synthetic
   errors in four fields. Pairing two of the State Board of Elections' snapshots by NCID would give
   real moves, name changes and typos - the contact-poor case where section 7 found a transformer
   worth 11 points. It is real personal data: not downloaded, pending a decision to.
4. **Test whether tight blocking plus closure beats wide blocking** (section 7's suggestion, from
   clustered recall exceeding the blocking ceiling), and whether chaining risk grows with records
   per customer (section 9's hypothesis, from two files that differ in many ways at once).
5. **LLM candidate selection** (ComEM, COLING 2025): choosing the match among a blocked set rather
   than judging pairs one at a time. Untested.
6. **Close the GPT-4 row, if the reproduction table needs it.** GPT-4o and GPT-4o-mini reproduce and
   Luna beats the published GPT-4 row, so this only completes the table. `gpt-4-0613` retires
   2026-10-23 and costs ~$21 for the five product sets; `llm_zeroshot_openrouter.py --model
   openai/gpt-4 --budget 25` runs it. Not run: it spends money for no new finding.
7. **Real-time matching.** A proof of concept matched records one at a time in about 20 ms against a
   saved run, with 95.6% of records ending in the customer a batch run gives; one writer is needed
   to avoid duplicate customers (design/service.md). A replay test against batch at scale is next.
