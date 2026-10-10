# custmatch: the research

What works for matching customer records, measured. This report is the evidence behind
custmatch: each chapter answers one question - which matcher, how to set the threshold, what to
do about fake and shared contacts, how far it scales, how it compares with other tools - and
gives the experiments, their numbers and their caveats. How to *use* the tool is in
[guide.md](guide.md); this is why it works the way it does.

**How to read it.** The findings come first, each pointing to the chapter that holds the
evidence. Chapters 2-9 are the questions that shaped the tool; chapter 10 reproduces
published results the rest builds on; chapter 11 lists what the tool adopted and what it tried
and dropped; chapter 12 covers the service; chapter 13 what is still open. Every chapter names the scripts that reproduce it
([reproducing.md](reproducing.md) has the commands), and the test suite checks every number
here against `results/*.json`.

**Where it ran.** An Apple M1 Pro laptop (16 GB) for most of it, and cloud machines on Modal for
the runs of millions of records. Hosted language models (GPT-4o, GPT-4o-mini, GPT-6 Luna, the
Jev router and decision model) ran through OpenRouter in September 2026 for $7.26 in total;
GPT-4 is cited, not rerun (about $21). Hosted models are as served then (Jev: snapshot
`typesafe/jev-1.13-20260917`) and may have changed since. Most experiments ran between
September and October 2026; corrections are marked where a later check changed a result.

**Scoring.** Matching is scored by *pairs*: precision is the share of pairs put together that
are one person, recall the share of true pairs put together, F1 their balance. **Clustered**
scores count every pair of records inside the customers produced - after links are joined up -
and are the figure that matters for customer data; **pairwise** scores judge each compared pair
alone. Unless a table says otherwise, numbers are clustered F1 on a 0-100 scale.

## The findings

### In brief

1. **Judge the threshold on whole customers, not pairs.** Joining accepted pairs into customers
   turns a few false links into giant customers: a random forest at its best *pairwise*
   threshold merged 8,200 of 12,880 records into one customer. The threshold has to be chosen on
   the customers it produces, and precision is worth more than recall (chapter 2).
2. **A random forest is enough for customer data.** On records with addresses, emails and phones
   a transformer (Ditto) adds under a point; on genealogy-style records with no contact details
   it adds eleven. Averaging the forest with CatBoost adds 0.4 on average, up to 1.8 on hard files (chapters 2-3).
3. **Fake and shared contacts can be told apart without labels,** by who shares them: a
   placeholder is shared by people who agree on nothing else, a family email by people with one
   surname or address (chapter 5).
4. **Labels decide the result.** About 1,000 are needed; active learning matters most on sparse
   records; a language model can label pairs only where its labels are near-perfect (chapter 4).
5. **Blocking sets the ceiling.** A pair it never proposes is never matched, and at millions of
   records it is the main limit again (chapter 6).
6. **Matching is half of a golden record.** Merging recovers about half the recoverable errors in
   a field; past about 98 clustered F1 the source data, not the matcher, is the limit (chapter 7).
7. **Against exact-identifier matching (a CDP),** custmatch finds far more of each customer -
   recall 86.2 against 64.3 - at slightly lower precision, and with a precision target sends
   a tenth as many messages to the wrong person (chapter 8).
8. **Against other tools,** it is the most accurate on customer data (97.99 against Splink's
   78.88 at a million records); Splink is faster once its large blocks are skipped, and dedupe
   is as accurate but about 90 times slower (chapter 9).
9. **Published results mostly reproduce,** with one trap: Ditto can collapse silently to "every
   pair matches" when trained without warmup (chapter 10).
10. **A zero-shot language model is a good judge of hard pairs and a poor matcher in the
    pipeline:** its errors chain through customers like any other false link (chapters 2, 10).

### In detail

**The field's published comparisons need care.** The classical baseline in the most-cited
deep-learning comparison is understated - a straightforward similarity-feature classifier
matches or beats it on all 12 datasets, by up to 24 F1 (chapter 10) - and FEBRL, the person
dataset most people reach for, is saturated: rules score 97.7 F1 and three matchers ≈99.9
(chapter 3). Use historical_50k or NCVR to rank methods on people.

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
paper's 74.67 (chapter 10).

**Graph structure helps less than it first appeared.** Requiring *bridges* — edges whose removal
splits a component — to clear a higher bar adds 0.9 to the forest but only 0.1 to a well-tuned
Ditto. An earlier +3.9 was an artefact of the threshold grid above. At 0.665 false edges per
record nothing rescues the graph: precision first, structure second.

**Clustering recovers recall that blocking discarded.** Ditto's clustered recall is 93.3%
against an 82.1% blocking ceiling — closure infers pairs no blocking key ever proposed. That
suggests a precise matcher plus closure can make up for tight blocking; it was not tested
against wider blocking (chapter 3 found wider blocking helped every pairwise method).

**The full process is in `scripts/customer_pipeline.py`** — contact profiling → blocking with
hub suppression → frequency-weighted features → classifier → clustering → household layer. On a
two-source pseudopeople file (20k records, 10,735 people, 4,305 households) it gets **98.53
clustered F1** held out (97.8 with the threshold picked on the test set) and **90.2 F1** on
households, with 22× fewer candidate pairs than a naive version that had no block-size cap.
Its accuracy gain over that naive version is about nil when both are tuned the same way (97.81
against 97.79): the contact handling buys fewer pairs and no junk chaining, not F1. It finds
the junk contacts perfectly, but that is true by construction - the file's junk values were
written by the same author as the junk patterns (chapter 5).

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
point of all-fields-correct records (1.1 on test customers only; the 0.9 in chapter 7 scores
clusters that include the forest's training records). Past ~98 clustered F1 the source data,
not the matcher, is the bottleneck.

**With no labels**, use Splink (Fellegi–Sunter). With its documented settings it scores 82.79
clustered F1 on historical_50k (chapter 9); the 98.9 precision at 43.6 recall of chapter 3
is this report's own untuned Splink configuration and understates it. Seeding a matcher from
Splink's confident matches did not work (chapter 9: they are only the easy extremes).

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
pairs unlike the task's; trained in-distribution (chapter 2) the forest ranks the hard band
about as well (AUC 0.930 against 0.934). Extra questions in the same call (same household? placeholder
contact?) come free and do not hurt the match answer. Jev Router, the product that uses Jev to
pick another model per request, tied Luna on quality (±2 F1) at 4–10× the cost.

**But a zero-shot model does not belong in the clustering path.** Put Jev in the cascade instead
of Ditto — the forest vetoes, Jev judges the 67,630-pair uncertain band ($1.65) — and clustered
F1 falls to 83.0, below the forest alone (84.7), against 95.9 with Ditto (veto tuned held out). Its ranking across the
whole band (AUC 0.934 vs Ditto's 0.994) is not precise enough once transitive closure chains
records through every false edge. Best on 660 hard pairs, worst in the pipeline: benchmark the
matcher where it will be used.

### How custmatch compares, and when it does not

On a synthetic two-source customer file it reaches **97.3 clustered F1 from 1,000 labelled pairs**
(Splink's best: 84.4), **98.6 with active learning**, and households at **90.9 F1**:

| Compared on the same data | custmatch | Alternative |
| --- | --- | --- |
| Synthetic two-source customer file, 20k records, 1,000 labels: clustered F1 | **97.3** | Splink's best: 84.4 |
| Australian customers + web events, many sign-ups: precision / recall | 93.5 / **86.2** | CDP-style exact matching, tuned for precision: **95.7** / 64.3 |
| The same, few sign-ups | 91.3 / **82.4** | **92.8** / 56.3 |
| For contacting people, `"min_precision": 0.97`: records sent to someone else's email, many / few sign-ups | **0.05% / 0.08%** | CDP tuned for precision: 0.58% / 0.94% - while finding about 6 to 10 points more matches |
| Couples who separate: the leaver's new records merged with the ex | **0.4%** | CDP-style, tuned: 3.8% |
| North Carolina voters (names and places only), 200,000 people, 3 draws: clustered F1 | **95.6 (94.7-96.2)** | Splink, given the same labels: 93.9 |
| The synthetic file copied to 1,006,700 records, one laptop: clustered F1 / seconds / peak memory | **97.99** / 71.0 / **3.64 GB** | Splink 5, large blocks skipped: 78.88 / **21.6** / 5.96 GB |
| The synthetic file, 20,134 records: clustered F1 / seconds / peak memory | 97.38 / **5.4** / **0.35 GB** | dedupe: **97.75** / 499 / 8.5 GB |

The advantage is largest where customer-data problems exist; on clean, name-only data such as
the voter file the two are close, and Splink there learned from labels custmatch's own model
chose. Splink is faster once its large blocks are skipped; dedupe matches custmatch's accuracy
on the customer file but is about 90 times slower. On the other tools' own datasets custmatch
leads on noisy person data; on dedupe's organisation records dedupe wins one, and Splink the
other unless custmatch's `max_block` is raised as its warning advises (chapter 9). The Australian rows are three
independently generated populations, against a CDP tuned on the truth - generous to it
(chapter 8, "Reassessed for marketing"). Three conditions:

- **custmatch needs good labels.** With 300 random labels and no active learning, or with 5% of
  labels wrong, its precision swung between datasets from the 70s to the high 90s - often worse
  than the CDP, which needs no labels. `summary.json` warns when labels are weak.
- **Its default threshold is tuned for overall accuracy,** and makes more wrong merges between
  strangers than the CDP (similar names, sparse records), though far fewer within households. For
  contacting people use `"min_precision"` and `"contact_confidence"`: safer than the CDP, at the
  cost of finding fewer matches.
- **Its threshold is judged on the randomly drawn labels.** With only a dozen matches among them
  the estimate is coarse; since 0.1.0 custmatch takes the middle of the thresholds those labels
  cannot tell apart (this fixed a voter draw that had dropped to 85.4), and `summary.json` warns
  below 30 random matches.

On that customer file it reaches **97.3 clustered F1 from 1,000 labelled pairs** (Splink's best:
84.4), **98.6 with active learning**, and households at **90.9 F1**. The synthetic and
Australian files were generated for this project, so their errors are ones the tool was designed
around - see the caveats in each chapter. On five benchmarks (four public, plus that synthetic file),
averaged over three label draws, it beats Splink's unsupervised result on four and is 0.3 behind
on febrl3 (measured before 0.1.0's threshold rule). A million records take about 1.7 minutes on a laptop (94 s with `"blocking":
"fixed"`), and ten million 37 to 57 minutes and 34 GB on a 16-core cloud machine - measured
on copies of a 20,000-record file, so blocks grew less than they would in a real file of that size.

---

## 1. Data, and the work it builds on

Which datasets to test customer matching on, and the published work people compare against.
Person and customer records differ from the product and citation pairs most papers report on:
names drift, contact values are shared within families or faked, and the output is a set of
customers, not a set of pairs.

### The test data that matters

#### Person / customer records (closest to "customer matching")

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

#### The standard entity-matching benchmarks (what papers report on)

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

### The papers people compare against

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
EM. Its own paper reports no accuracy numbers, which is exactly why chapter 3 exists.

---

## 2. Match whole customers, not pairs

The central finding. A matcher scores pairs of records; a customer file needs groups. Joining
every accepted pair into customers (transitive closure) turns a few false links into giant
customers, so the threshold has to be chosen - and judged - on the customers it produces.

### RF vs Ditto on person records, and what clustering does to both

`scripts/person_em_build.py`, `scripts/person_ditto.py`, `scripts/person_head_to_head.py`.

The person baselines (chapter 3) and the reproductions (chapter 10) left two gaps: no transformer had been run on person data, and every number was
pairwise, while a customer file needs *clusters* (golden records). This closes both.

**Setup.** historical_50k, split by person so no individual appears in two splits: 60% of
clusters for training, 15% validation, 25% test. Records are serialised in Ditto's own
`COL … VAL …` format over first name, surname, DOB, birth place, postcode, occupation and
gender. Train 12,000 pairs, validation 3,000, and the test split keeps **every** blocked
candidate pair among its 12,880 records — 152,772 pairs covering 77,704 true pairs across
1,289 people, an 82.1% blocking ceiling. Both models see identical pairs. Ditto is the
authors' `DittoModel`/`DittoDataset` with 10% warmup added, after what chapter 10 found.

#### The finding: your pairwise threshold will destroy your clusters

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

#### RF vs Ditto, head to head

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

#### Clustering recovers recall that blocking threw away

Look at Ditto's clustered recall: **93.3%** at its best threshold (95.0% at 0.95), against a
blocking ceiling of **82.1%**. That is
not an error. Transitive closure infers pairs that blocking never proposed — if A–B and B–C are
both candidates and both match, A–C is recovered even though no blocking key ever put A and C
together.

So the chapter 3 conclusion — that blocking recall is a hard ceiling — is only true pairwise.
With a clustering pass, a precise matcher climbs back over it: 11 points of recall here that
blocking had discarded. That inverts the usual advice. Rather than widening blocking (more
candidate pairs, quadratic cost, more chances to make a false link), it can pay to keep
blocking tight, run a high-precision matcher, and let closure do the reaching.

#### What this costs

The forest trains in seconds on CPU and scores 152,772 pairs instantly. Ditto took ~30 minutes
to train and **100 minutes to score the same pairs** on this laptop — about 25 pairs/second.
For a real customer file with millions of candidate pairs that is not viable without a GPU.

#### The cascade, measured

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

#### Can a zero-shot model replace Ditto in the band? No

`scripts/jev_cascade.py`. Chapter 10 found Jev — TypeSafe's decision model, with written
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

### The match graph in Kuzu, and structure-aware clustering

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

#### What the graph store bought that scipy did not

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

#### Bridges: clustering that uses graph structure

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

#### The limit: structure cannot rescue a low-precision matcher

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

---

## 3. Which matcher

Random forests, gradient boosting, transformers (Ditto) and tabular foundation models, on the
same pairs. The forest is custmatch's default: cheap, robust with a thousand labels, and on
customer-style records within a point of a transformer. Zero-shot language models as matchers
are in chapter 10.

### Person matching: FEBRL4 and historical_50k

`scripts/febrl_person_matching.py`, `scripts/historical50k_dedupe.py`. No published F1 exists
for these two under a common protocol (the survey found no 2023–26 paper reporting
transformer or LLM F1 on FEBRL or NCVR), so these are new baselines rather than reproductions.
Scoring is pairwise P/R/F1 against **all** true pairs, so blocking misses count against recall.

#### FEBRL4 (5,000 × 5,000 records, 5,000 true links)

| Method | P | R | F1 |
|---|---|---|---|
| Deterministic rules (exact SSN-id, or name+DOB) | 100.0 | 95.6 | 97.7 |
| recordlinkage ECM (unsupervised Fellegi–Sunter) | 100.0 | 100.0 | **99.99** |
| Splink 4 (unsupervised EM, fuzzy levels) | 100.0 | 100.0 | **99.99** |
| Random forest trained on FEBRL3, tested on FEBRL4 | 99.8 | 100.0 | 99.9 |

**FEBRL4 is saturated.** Everything scores ≈100, so it cannot rank methods. It is fine as a
smoke test for a pipeline, useless as a benchmark. Use it to check that your blocking and
comparison setup is wired correctly, then move on.

#### historical_50k (50,578 records, 5,156 people, 303,961 true pairs)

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
its documented settings (chapter 9, "On Splink's own datasets") Splink scores 82.79
clustered F1 on this dataset; the numbers here understate it. Its loss here looks like blocking
and threshold rather than scoring, though Splink's own blocking ceiling was not measured. The last row makes the point
bluntly — the same random-forest predictions score 79.6 F1 against all true pairs but 87.9
against the pairs blocking actually retrieved. Before tuning a matcher on data like this,
measure the recall ceiling of your blocking; otherwise you are optimising the wrong half of
the pipeline. Widening the blocking from six passes to nine moved every method up (Splink
57.8 → 60.6, RF 77.0 → 79.6) without touching the matcher at all.

### Which classifier

The random forest (scikit-learn, 300 trees) is custmatch's default pairwise classifier; the
one alternative is the forest averaged with CatBoost (below). Until 0.1.0
`"matcher_model"` also offered histogram gradient boosting (`"hgb"`), CatBoost, TabPFN v2 (a
tabular foundation model that needs torch and a GPU) and `"auto"` (fit several, keep the best
cross-fitted estimate). A review on six datasets removed them: each model trained on the same
label files - per dataset three draws of 1,000 random labels and of 300 random + 700 active ones
- with the forest as the reference, run in parallel on Modal (`scripts/modal_models.py`,
`results/model_review.json`). Lighter alternatives were tried in the same run: ExtraTrees,
LightGBM and XGBoost, and TabICL, an open tabular foundation model like TabPFN. The review ran
while the match weight was on by default (since made opt-in), with the current threshold rule;
TabPFN with its default four ensemble members. Clustered F1, random / active labels:

| Dataset | Forest | hgb | ExtraTrees | LightGBM | XGBoost | CatBoost | TabPFN v2 | TabICL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| febrl3 | 99.99 / 99.99 | 99.77 / 99.94 | 99.90 / 99.99 | 98.94 / 99.94 | 99.63 / 99.93 | 99.60 / 99.93 | 99.92 / 99.99 | 99.94 / 99.99 |
| febrl4 | 99.98 / 99.99 | 99.83 / 99.99 | 99.97 / 99.99 | 99.35 / 99.99 | 99.46 / 99.99 | 99.81 / 99.99 | 99.99 / 99.99 | 99.98 / 99.99 |
| fake_1000 | 93.20 / 99.03 | 90.89 / 97.71 | 92.02 / 98.48 | 69.53 / 98.15 | 89.77 / 98.19 | 90.70 / 98.80 | 95.63 / 99.06 | 96.39 / 99.01 |
| synthetic | 97.50 / 98.87 | 97.11 / 98.73 | 97.54 / 98.70 | 97.24 / 98.66 | 96.85 / 98.75 | 97.58 / 98.72 | 97.58 / 98.72 | 97.85 / 98.94 |
| Australian, sparse | 77.72 / 82.03 | 69.97 / 80.88 | 67.65 / 79.36 | 69.79 / 80.95 | 77.10 / 79.12 | 76.66 / 82.14 | 78.74 / 82.17 | 79.46 / 80.42 |
| historical_50k | 89.11 / 88.52 | 77.05 / 85.97 | 88.22 / 86.63 | 75.21 / 86.26 | 87.40 / 89.66 | 90.29 / 90.63 | 90.55 / 89.88 | 91.33 / 90.81 |
| Mean / worst against the forest | | -2.34 / -12.06 | -1.46 / -10.07 | -4.33 / -23.67 | -0.84 / -3.43 | -0.09 / -2.50 | +0.52 / -0.15 | +0.68 / -1.60 |
| Seconds per run (mean) | 23 | 24 | 19 | 16 | 12 | 14 | 161 (GPU) | 267 (GPU) |

None of the lighter models matches the forest: hgb, ExtraTrees and LightGBM fall far behind with
random labels on the dense and sparse files, and XGBoost is behind on average. CatBoost wins only
on historical_50k and loses on fake_1000 and the sparse file. The two foundation models are the
only consistent gains - TabPFN +0.52 on average and never more than 0.15 behind, most with
random labels (fake_1000 +2.42, historical_50k +1.44) - but half a point on average does not pay for
torch, a GPU and runs 7 to 12 times as long; TabICL gains a little more on average and loses
1.60 on the sparse file with active labels. An earlier bake-off on a laptop
(`scripts/matcher_bakeoff.py`, the threshold rule before 0.1.0, TabPFN with one ensemble member)
reached the same picture: no model won everywhere. The forest stays the default; a config naming
a removed model is refused with a message saying so.

**The forest and CatBoost, averaged** (`"matcher_model": "forest_catboost"`, opt-in). Bagged
trees and boosted trees make different mistakes, so their average can beat both. The same review
setup - six datasets, the same label files, three draws of each kind, on Modal
(`scripts/modal_models.py --models forest,catboost,forest_catboost --out results/ensemble.json`)
- with the forest and CatBoost rerun alongside, on the current code. Clustered F1, random /
active labels:

| Dataset | Forest | CatBoost | Forest + CatBoost |
| --- | --- | --- | --- |
| febrl3 | 99.62 / 99.99 | 99.60 / 99.99 | 99.59 / 99.99 |
| febrl4 | 99.90 / 99.99 | 99.94 / 99.99 | 99.91 / 99.99 |
| fake_1000 | 92.66 / 99.05 | 91.54 / 99.03 | 92.97 / 99.03 |
| synthetic | 97.54 / 98.96 | 97.49 / 98.54 | 97.61 / 98.93 |
| Australian, sparse | 71.73 / 81.49 | 71.62 / 81.83 | 73.53 / 81.65 |
| historical_50k | 87.45 / 88.10 | 88.60 / 89.55 | 88.74 / 89.45 |
| Mean / worst against the forest | | +0.10 / -1.12 | +0.41 / -0.03 |
| Seconds per run (mean) | 18 | | 23 |

The average gains +0.41 clustered F1 on average and is never more than 0.03 behind the forest
on a dataset's mean (single draws go to -0.26 on febrl3 and -0.76 on the sparse file); it
gained on historical_50k in all six draws (+0.96 to +1.71). The sparse file's gain varies
between draws (-0.76 to +3.54), so its size is less certain than its sign. The active labels
were chosen by the forest, which if anything favours the forest. It stays opt-in because it
costs a 100 MB dependency and about 30% more run time, it has not yet been timed at a million
records, and the service's per-feature score breakdown covers the forest only.

---

## 4. Labels

Labels are the most important input. Language models can label pairs for a fraction of the
cost - but only where their labels are near-perfect, which is why custmatch gates them on a
check against your own labels.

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
but miss 27% of true matches — the over-strictness of chapter 10 again — and the forest learns that
strictness: 74.09 against 84.68. Lowering the cut-off with 300 hand labels recovers recall (86%) at
the cost of precision (92%), and the forest gets *worse* (71.88): false match labels teach it to merge
people, which closure punishes far more than missed ones. Precision first, again — now in the
labels.

So LLM labelling is a real saving exactly where the task is already easy for the LLM, and not
where a supervised matcher is most needed. Measure the LLM's label accuracy on a few hundred of
your own pairs first: here ~99% was enough and ~91–93% was not.

### Tried in custmatch, and dropped

custmatch once had a `label` command built on this: Jev labelled pairs through OpenRouter, but only
after labelling a few hundred of your own hand-labelled pairs at least 98% correctly. It was tried
on synthetic data to see what the hype was about. In validation (before rich features), 2,000 Jev
labels gated on 300 hand labels cost $0.06 and scored 95.85 clustered F1 on all records, 97.34 on
people outside the labelled pairs - no better than active learning with hand labels, which keeps
the data in house. Sending customer records to a third party is a security risk, so the command was
removed; the code lives on in `scripts/jev_labelling.py` for the scripts that produced these
numbers.

---

## 5. Customer data: fake contacts, households and sparse records

The problems that make customer data different: placeholder and shared contact values,
households, sparse web sign-ups, and the hard cases (twins, couples, two John Smiths) collected
into a scorecard.

### Are shared and fake contact values detectable without labels?

`scripts/shared_value_detection.py`. Two failure modes that look identical at first glance —
one value carried by many records — but which need opposite treatment.

#### Householding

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

#### Disguised missing values

The academic name for `test@test.com` and `0000000000` is **disguised missing data** (Hua &
Pei, KDD 2007): syntactically valid, so no null check catches them, but semantically absent.

Neither public dataset has an email or phone field, so I injected them into FEBRL — 4% of
records given a placeholder, 1.5% given genuine household-style sharing. An unsupervised
detector separated them cleanly: `test@test.com` and `0000000000` flagged (400 records each),
of whose record pairs **0.01%** are the same person, while 75 household-like values (2–4
records, low surname diversity) were kept separate.

#### The signature

Frequency alone cannot tell them apart; the diversity of the surrounding fields can.

| | Records per value | Co-field diversity | Treatment |
|---|---|---|---|
| Real personal identifier | 1–2 | low | full weight |
| Household share | a few | **low** (same surname or address) | household evidence, not identity |
| Junk / disguised missing | dozens+ | **high** (nothing agrees) | drop the value |

Chapter 5 puts this to work, where the same detector reaches 100% precision and recall on junk
values and 96.9% recall on genuinely shared household contacts.

### A customer-matching process that handles fake contacts and households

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

#### The pipeline

| Stage | What it does |
|---|---|
| 1. Profile contacts | Classify every email/phone value as personal / household / junk from value frequency, co-field diversity and syntax. No labels. |
| 2. Block | Multi-pass on name, address and contact, with hub suppression; junk values never become blocking keys. |
| 3. Features | Similarity features; contact agreement weighted by how *rare* the value is (`1/(1+log n)`), junk treated as missing, household contacts down-weighted to 0.35. |
| 4. Match | Random forest over candidate pairs, trained on a disjoint half of the people. |
| 5. Cluster | Connected components, threshold tuned on the **clustering** metric. |
| 6. Households | A separate layer: each customer placed at its modal address, households formed by address — *not* by closure. |

#### Results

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

#### Two things this run taught me that I did not expect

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

**2. Whether the pairwise threshold is dangerous depends on graph density.** Chapter 2 found a
93.4%-precise matcher collapsing 8,200 records into one cluster on historical_50k. Here the
same mistake costs almost nothing — the largest cluster is 9 records, and pairwise-tuned
clustering lands within 0.5 F1 of cluster-tuned. The difference is records per entity:
historical_50k has ~10 with dense blocking, this file has ~2. **A hypothesis from these two
files, which differ in many ways at once:** chaining is a percolation effect, so the risk
grows with how many records per customer you hold. A file with one row per customer per system
would then be fairly safe; a file with years of interaction history would not.

#### Ditto on these records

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
and the forest tie on these records in chapter 10. Chapter 7 prices what the remaining point is
worth.

### Households, fake contacts and placeholders

What the published practice suggests, each idea scored against the synthetic file's true
households and contact classes (`scripts/household_research.py`, 1,000 random labels):

- **Contacts profiled over customers.** Before matching, a shared email or phone is called a
  household contact when records with different first names carry it - but one person with a
  nickname or typo in two sources looks like two people. Re-profiling after matching, counting
  distinct *customers*, raised household-contact precision from 57.9% to 82.1% (100% with
  perfect matching) at about 96% recall. Junk detection was already 100/100.
- **Standardised and fuzzy addresses** (as the Census Bureau's address units): suffixes,
  directions and unit designators normalised alone changed nothing on this file; matching the
  street fuzzily within one house number took household F1 from 90.15 to 91.34, recall from
  88.05 to 90.10.
- **A missing unit** filled from the only unit at that address, and **merging on a shared
  household contact plus surname** across addresses, capped at 7 customers (the rule in patents
  US6985926 and US11860909B2): +0.03 together, now the default.
- **Rejected:** discarding address groups over 7 as institutions, as US Bank's patent does. On
  this file group quarters are real households and it cut household F1 to 22.5.

Household F1 in the tool's validation is now 90.9 (90.0 before these changes; 91.3 before two fixes from a code
review - not merging streets that differ in a direction word, and not
treating two blank surnames as the same - which cost about half a point on this file).

**Fake emails and phones.** The research lists reserved fictional numbers (US xxx-555-0100 to
0199, UK and Australian drama ranges), numbering-plan validity, and open lists of disposable
and role email domains. With `"placeholders": true` numbers in the US fictional range are
blanked too; off by default, like the rest of placeholder detection. Validity rules were
not adopted: on the synthetic file 1,570 records carry numbers that break the North American
plan (the generator ignores it), and an invalid number carried by one person still identifies
them. What makes a contact useless as evidence is being shared by unrelated people, which the
profiler already measures.

**Placeholder names and addresses** (`"placeholders": true`, `scripts/placeholder_research.py`).
Pattern rules (known fake full names, placeholder words, keyboard runs, a character repeated four
or more times, house number 0, "main / test / fake / any street") plus the diversity rule used
for junk contacts: a full name on 5 or more records with mostly different dates of birth and
addresses, or an address on 15 or more records with mostly different surnames and dates of
birth. Deliberately *not* flagged, because each hit real people in the benchmarks: digits in
names (typos - 2,230 historical_50k records), single letters (initials), honorifics and
suffixes ("sir", "iii"), surnames such as Tester and Guest, and house numbers 1234 or 9999.

| | Result |
| --- | --- |
| Flags on clean data | 0 on febrl3, historical_50k and fake_1000; 23 on the synthetic file, all genuine (surnames "none", "occupant", "xxx" - the same person's other records carry a real one) |
| Detection, 3% of records given a fake name and 3% a fake address | names P 96.42 / R 100 (the misses in precision are those 23 genuine ones); addresses P 100 / R 100 |
| Matching on that file | clustered F1 93.90 -> 94.86; households 87.79 -> 90.32 |
| Matching on the clean synthetic file | clustered F1 97.28 -> 97.29; households 90.94 -> 90.94 |

It helps where placeholders exist and costs nothing measurable where they do not. It stays
opt-in only because no benchmark here has real-world placeholder data; turn it on for any file
filled in by staff or web forms with mandatory fields.

### Sparse records: first name plus email or mobile

Outside the US there is usually no SSN, and retail channels capture different fields: a web
sign-up gives a first name and an email, a loyalty app a first name and a mobile, a store a full
name and an address. No public benchmark has that shape with ground truth, so
`scripts/au_customer_data.py` generates one for Australia: 18,478 records of 9,721 people in
5,200 households across web, app and store; 37% of records have no surname. Names follow real
frequencies (US Census surnames, Social Security given names by birth year, and Chinese,
Indian, Italian, Vietnamese, Greek, Filipino and Lebanese names in roughly Census proportions),
with nicknames, anglicised names (Wei -> Kevin), family-name-first order, one-name people,
married-name changes, typos, mobiles in every format, changed and recycled numbers, shared
family emails and mobiles, Gmail dots and +tags, mistyped domains, junk contacts (0400 000 000,
ACMA's fictional 0491 570 xxx, test@test.com), unit addresses written 3/12, Unit 3 or U3, and
day-first dates. It is a stress test of our own assumptions, not a substitute for your data:
check on a few hundred labelled pairs from your own file.

`scripts/au_validate.py` runs custmatch on it as a user would, over three label draws (mean
+- spread):

| Setup | Clustered F1 | No-surname records | Households |
| --- | --- | --- | --- |
| As before, 1,000 random labels | 54.93 +- 3.75 | 49.62 | 38.41 |
| As before, 300 random + 700 active | 70.07 +- 3.73 | 64.50 | 45.75 |
| `"country": "AU"`, 1,000 random labels | 70.22 +- 1.08 | 70.06 | 46.80 |
| **`"country": "AU"`, 300 random + 700 active** | **81.69 +- 0.74** | **78.74** | **53.74** |
| Ceiling: every true candidate pair accepted | 93.27 | | 66.47 with true identities |

- **Use active learning** (`custmatch sample --active`). Only about 5% of candidate pairs are
  matches here, so 1,000 random labels hold about 50 of them; active learning finds about 400.
  With `"country"` it scored 81.69 against 70.22 with random labels. Before 0.1.0's threshold
  rule a single draw could still go wrong (without `"country"`, one active-learning draw scored
  49.08); now the worst of three is 64.80.
- **Set `"country"`.** With active learning, removing one step at a time costs: the English nickname list 5.90, phone format 5.13, email cleaning 1.83, day-first dates 1.36, the Australian / British nickname list 1.27, the email user name 0.91, the postcode read off addresses 0.77.
  Every step helped in this rerun; in earlier ones, made while a cross-language name list from
  Wikidata (since removed) was also on, email cleaning, the email user name and the postcode
  looked neutral or harmful. Three draws cannot rank the small effects: across all the reruns
  only phones and the English nicknames were clearly positive every time. Phones are the
  big one: the same mobile written 0412 345 678 and +61 412 345 678 was two different numbers.
  The English nickname list is independent of the generator (carltonnorthern/nicknames, US given
  names), so its gain is not circular; the Australian / British list shares forms with the
  generator (Bec, Mick, Con, Joe), so its gain here partly is.
- **Junk contacts on sparse records** were being misread. The profiler measured surname and
  address diversity counting blanks as a shared value, so `na@na.com`, typed by 223 unrelated
  web customers with no address, looked like one household's email. Blanks now count as unknown
  (this also changed 79 of fake_1000's 424 email classes; results below are rerun with it). And
  common fake mobiles - long runs of one digit (0400 000 000), 0412 345 678, ACMA's fictional
  ranges - are junk by pattern.
- **Most of the rest cannot be matched.** 20% of same-person record pairs share nothing any
  blocking key can see (a web record with an email against an app record with a mobile, no
  surname, no date of birth). Households are capped by addresses: 52.2% of people have one on
  any record, so even perfect matching gets 66.47 household F1. Asking for a mobile at the till,
  or a surname at sign-up, would do more than any matcher change.

Seeded runs are not bit-for-bit repeatable: the forest sums its trees in whatever order its
threads finish, and the tiny differences can change which pair active learning picks next.
Read differences under about half a point between configurations as noise.

**Names in another script.** A second build of the file (`au_customer_data.py --scripts`) writes
40% of Chinese and Lebanese customers' store records in Chinese characters or Arabic script -
256 records, everything else identical. `"country"` transliterates them (see the column notes
above). For the people concerned, clustered F1 with active learning was 68.46 without
transliteration and 77.54 with it; the same people scored 78.85 when every name was in Latin
script, so transliteration recovers 9.08 of the 10.39 points lost (87%). It is a small group (256
records); the share recovered moved with each rerun (60% while the Wikidata name list was on). The consonant-skeleton rules were written with this
file's 25 Arabic names in view, so treat the Arabic half as a demonstration; Chinese needs no
such rules (one of the 50 surnames, 曾, transliterates as "ceng" rather than "zeng").

**Households without addresses.** A customer with no address can only join a household through
a shared household contact. `"household_postcode_join": true` also lets it join the one address
household with its surname in its postcode (web sign-ups give a postcode; `"country": "AU"`
reads one off the end of store addresses). With true identities it raised household F1 from
66.47 to 67.68 but cut precision from 95.46 to 92.13 - the same surname in the same postcode is
often relatives nearby - so it is off by default. Two customers with no surname no longer count
as sharing one when merging households on a shared contact.

### Scenarios: a scorecard of hard cases

`examples/scenarios/` is a US customer file built to test, case by case, the things that go
wrong in customer matching (`scripts/scenarios.py build`). It holds 1,000 ordinary people
in households - couples sharing addresses, phones and family emails, grown children at home,
with typos, nicknames, missing fields and mistyped birth dates - and 26 scenarios, each
repeated 10 times with different people. `expected.csv` gives the right answer for every
scenario pair. custmatch is trained on labels from the ordinary records only. It is a development set, not
a held-out test: building it found two gaps that were then fixed (below), so its scores flatter
the tool. A repeat passes when every pair in it comes out right; the table
gives the share passed, mean of three label draws (`scripts/scenarios.py score`):

| Scenario | Answer | 1,500 random labels | + `"twin_guard"` | 500 random + 1,000 active labels | active + `"twin_guard"` |
| --- | --- | --- | --- | --- | --- |
| A typo in the first name (Jonathon / Jonathan) | same | 100% | 100% | 100% | 100% |
| A nickname (Bill / William) | same | 100% | 100% | 100% | 100% |
| First and last name swapped | same | 100% | 100% | 100% | 100% |
| A new surname after marriage; same date of birth and email | same | 100% | 100% | 100% | 100% |
| Moved house: a new address and phone; same name, date of birth and email | same | 100% | 100% | 100% | 100% |
| Gmail with dots and a +tag (j.smith+shop@gmail.com / jsmith@gmail.com) | same | 100% | 100% | 100% | 100% |
| One phone in different formats (+1 206 555 1234 / (206) 555-1234); no email | same | 100% | 100% | 100% | 100% |
| Day and month of birth swapped | same | 100% | 100% | 100% | 100% |
| One record has only a first name and email (a web sign-up) | same | 100% | 100% | 100% | 100% |
| First initial only, with the same email | same | 100% | 100% | 100% | 100% |
| A double-barrelled surname on one record (Garcia-Lopez / Garcia) | same | 100% | 100% | 100% | 100% |
| Case, spaces and punctuation (O'BRIEN  JOHN / obrien john) | same | 100% | 100% | 100% | 100% |
| Accents on one record (José / Jose, Zoë / Zoe) | same | 100% | 100% | 100% | 100% |
| Apartment written differently (12 Main St Apt 4 / 12 Main St #4) | same | 100% | 100% | 100% | 100% |
| Both records sparse: first name, surname and phone only | same | 100% | 100% | 100% | 100% |
| Twins: same surname, birthday, address and phone; different first names | different | 0% | 100% | 0% | 100% |
| Father and son with the same name and address (Sr / Jr); different birth years | different | 100% | 100% | 100% | 100% |
| A couple sharing surname, address, family email and phone | different | 100% | 100% | 100% | 100% |
| Two John Smiths: same name, different birthdays, addresses and phones | different | 100% | 100% | 100% | 100% |
| Strangers with the same mobile (a reissued number) | different | 100% | 100% | 100% | 100% |
| Strangers who all typed test@test.com and 555-555-5555 / 0000000000 | different | 100% | 100% | 100% | 100% |
| Unrelated people at one address | different | 100% | 100% | 100% | 100% |
| A record with one person's name and another's email and phone must not join the two | different | 100% | 100% | 100% | 100% |
| Sisters at one address, both recorded by first initial only | different | 100% | 100% | 100% | 100% |
| Nameless sign-ups, each with their own email, all typing one made-up mobile | different | 100% | 100% | 100% | 100% |
| A bought gold mobile ((212) 222-2222): a sign-up with only a first name and it | same | 100% | 100% | 100% | 100% |
| **Clustered F1 on the background records** | | **97.86** | **97.66** | **99.44** | **99.24** |

- **Everything but twins passes with ordinary labels.** Name variation, moves, marriage,
  contact formats, spouses, father and son, two John Smiths, reissued phones, junk contacts,
  roommates and a record built to chain two people together are all handled.
- **Nameless sign-ups sharing a made-up mobile** were linked as one person in every draw before
  contact profiling read the other contact (0% passed; `default_before_contact_junk` in
  scenarios.json, the code at ad62c08 on the same file and labels): with no names, nothing
  disagreed but the emails. Ten different emails on one mobile now make it junk, and every
  repeat passes.
- **A bought gold mobile** ((212) 222-2222) on a sign-up with only a first name was never linked
  while numbers that look made up were junk on sight (0%; `default_before_patterned_numbers`,
  the code at bc0301a on the same file and labels): the number was the only link, and it was
  thrown away. People buy such numbers, so a pattern now needs strangers to confirm it, and
  every repeat passes.
- **Twins are linked every time** without help: they share everything a model counts as
  strong evidence, and twins are too rare for random labels to teach it otherwise.
  `"twin_guard": true` keeps apart records with the same surname and full birth date whose
  first names are written out, clearly different and not nicknames of each other. It fixed
  every twin repeat for about 0.2 F1 here, and cost 0.07 on the sparse Australian file
  (81.69 to 81.62). A steward's `same` override still wins.
- **A sign-up with only a first name and an email** is the most fragile case: a blank surname
  counts as disagreement, and few random labels cover such a record. With random labels it
  passed 100% of repeats in this build, and 60% to 100% by draw in the previous one; with active
  learning, every repeat in both. In
  earlier runs, made while a Wikidata name list (since removed) was on, random labels missed it
  in up to 90% of repeats and active learning (`custmatch sample --active`) fixed it every time;
  the list made no measurable difference elsewhere, so read this as a fragile case either way.
  Active learning lifted the background F1 to 99.44. An option scoring blanks as unknown made it
  worse (0%) - a blank value the labels never showed is no better understood as "unknown" - and
  was removed in 0.1.0.
- Building the file found two gaps, now fixed: accented names (Ándréw) missed their nickname
  roots, and the first build, with no mistyped birth dates among the ordinary records, taught
  the model that any birth-date difference means two people (day-and-month swaps then passed
  10%). Real files have such errors, and labels that include them teach the model to forgive them.

---

## 6. Blocking and scale

Blocking decides which pairs are ever compared; a pair it never proposes can never be matched.
This chapter covers what blocking costs and loses, why dense files score lower, and how far
one machine goes - from a laptop to ten million records.

### Blocking, and what Splink, dedupe and Zingg taught

The leading open-source matchers (chapter 9) each do something custmatch's first
blocker did not. These are now options - each measured on all five benchmark datasets with rich
features (`scripts/beat_splink.py`), clustered F1 with 1,000 random labels and, in brackets,
300 random + 700 active:

| Dataset | Old blocking: pairs / F1 random (active) | `"blocking": "fixed"` (split) | `"blocking": "learned"`, 99% | Re-cut over 30 (`max_cluster`) | Learned + disagreement, active |
| --- | --- | --- | --- | --- | --- |
| fake_1000 | 50,129 / 92.46 (99.08) | 7,329 / 95.54 (98.17) | 1,683 / 93.60 (95.66) | 92.46 (99.08) | 95.66 |
| febrl3 | 65,001 / 99.42 (99.99) | 64,828 / 99.86 (99.99) | 6,563 / 99.38 (99.99) | 99.42 (99.99) | 99.99 |
| febrl4 | 61,269 / 99.84 (99.99) | 59,949 / 99.82 (99.99) | 4,823 / 98.06 (99.97) | 99.84 (99.99) | 99.94 |
| historical_50k | 547,050 / 87.02 (86.20) | 672,502 / 84.85 (86.20) | 315,711 / 83.76 (86.19) | 87.79 (86.69) | 87.69 |
| synthetic | 48,759 / 97.28 (98.61) | 48,884 / 97.36 (98.74) | 24,032 / 97.66 (97.64) | 97.28 (98.61) | 98.89 |

- **`"blocking": "fixed"`** (Zingg): the same kind of keys as rules, but a block larger than
  `max_block` is split with the next key (first letters of the first name, birth year, street...)
  instead of dropped; records without that key (a two-letter first name) stay together as their
  own piece. It fixed fake_1000's 173-record London block without any hand tuning
  (95.54 against 92.46 with random labels; with active learning 98.17 against 99.08). It is
  level on the synthetic file and the febrl sets, and costs 2.17 on the dense historical_50k with random
  labels, where splitting keeps more pairs than dropping. Use it when large blocks are ordinary
  common values (a city), not shared contacts.
- **`"blocking": "learned"`** (dedupe): a greedy set cover picks the cheapest rules from a library
  (exact, first three letters, Soundex, year and year-month of birth, and pairs of these) that
  cover `blocking_recall` (default 0.95; 0.99 above) of your labelled matches. It generates 2 to
  30 times fewer candidate pairs, for F1 changes from +1.1 to -3.3 with random labels - a speed
  option for large files. Like dedupe it learns on a sample (labelled records plus 50,000 others), which at 1M
  records chose rules giving 679,400 pairs. The rules are learned from all your labelled matches, including the
  ones that later judge the threshold, so the cross-fitted estimate in `summary.json` is
  somewhat optimistic with learned blocking: matches the rules miss are, by construction, rare
  among your labels and less rare in the rest of the file.
- **`sample --active ... --strategy disagreement`** (dedupe): half of each active batch comes from
  plausible pairs blocking did *not* propose that the forest calls matches; with learned
  blocking, those labels teach the blocker what it misses. In this single draw it scored
  98.89 on the synthetic file and 87.69 on historical_50k (plain active learning
  98.61 and 86.20); before the blocker fixes it scored 79.45 on historical_50k.
  A result that flips between versions is not a conclusion either way.
- **`"max_cluster": 30`** (dedupe): a customer larger than this is re-clustered at stricter
  thresholds until the pieces fit. +0.77 on historical_50k and no change elsewhere, where no customer
  reaches 30 records. Every run also writes a per-record `confidence` in `clusters.csv`: the
  mean score of its links, or for a record left on its own, one minus its strongest link.
- **Diagnostics** (Splink): every run writes `blocking_report.json` - pairs and new pairs per
  rule, the largest blocks by key, blocks split or dropped - and `custmatch blocking CONFIG`
  prints it before you label anything. `summary.json` has `stage_seconds` for each stage.
- **Speed** (dedupe, Splink): the new blocker builds integer keys and pairs the records of each
  block in vectorised numpy steps (until 0.1.0 a DuckDB self-join, about 2 s faster at a million
  records, dropped to save the dependency). At 1M records blocking takes 7.3 s and a whole run
  with `"fixed"` 94 s, against 101 s with the default blocker (`results/custmatch_scale*.json`).

None of these is the default: each wins somewhere and loses somewhere. The default blocking is
the one the report measured.

**A match weight of custmatch's own** (`"match_weight_feature": true`, opt-in;
custmatch/matchweight.py). Until 0.1.0 an option ran Splink's unsupervised model and gave its
match weight to the forest. custmatch now computes such a weight itself, with no Splink: each
field of a pair gets a comparison level (missing, disagree, close, exact), u is counted on a
million random record pairs, m is fitted by expectation maximisation over all candidate pairs
without labels, and an exact agreement is weighed by how common the agreeing value is (term
frequency). The forest learns from your labels how far to trust it. Any pair can be scored, so
the in-cluster check, `custmatch add` and `explain` reuse the saved model.

Three lessons shaped it. EM fits both classes on the candidates - with the non-match class fixed
at random-pair rates, the match class took every candidate, because blocking makes non-matching
candidates agree far more often than random records do. Fields a person changes - surname,
address, email, phone, and extra fields such as postcode or city - count only when they agree,
as in Fellegi-Sunter practice for time-varying fields and the many-valued features of MDM
systems: the first version, which counted every disagreement, learned from generated files where
nobody moves that a different address or phone meant a different person, and the "moved house"
and "married name" scenarios failed in up to all of their draws. And a bare initial counts as no
evidence rather than as a rare name, which had merged sisters recorded as "L. Jones".

Forest alone against forest with the weight, on the same labels - three draws, random / active
labels (`scripts/modal_models.py --models forest,forest_match_weight`, `results/match_weight.json`):

| Dataset | Forest | + match weight |
| --- | --- | --- |
| febrl3 | 99.62 / 99.99 | 99.99 / 99.99 |
| febrl4 | 99.90 / 99.99 | 99.97 / 99.99 |
| fake_1000 | 92.66 / 99.05 | 93.71 / 99.03 |
| synthetic | 97.54 / 98.96 | 97.66 / 98.97 |
| Australian, sparse | 71.73 / 80.72 | 75.56 / 81.44 |
| historical_50k | 87.45 / 88.09 | 88.51 / 88.71 |

It gains most where labels are thin: +3.83 on the sparse Australian file and +1.06 on
historical_50k with random labels, and is at most 0.02 behind anywhere. But it costs a
behaviour the forest alone gets right in nearly every repeat (`scripts/scenarios.py`, three draws,
share of each scenario's 10 cases handled correctly):

| Scenario | Forest | + weight | Forest, active | + weight, active |
| --- | --- | --- | --- | --- |
| Moved house | 100% | 100% | 100% | 100% |
| A new surname after marriage | 100% | 100% | 100% | 100% |
| Sisters at one address, first initial only | 100% | 100% | 100% | 20 to 100% |
| Only a first name and email (a web sign-up) | 90 to 100% | 0 to 10% | 90 to 100% | 0 to 30% |

A record with only a first name and an email has few fields to agree on, so its total weight is
low however strong the email match, and the forest learns to trust the total. Giving it the
weight per field as well did not help. So the weight stays opt-in: use it when labels are few and
mostly random and your records are full; leave it off where web sign-ups with a first name and
an email are common.

### Dense files: why historical_50k scores lower

historical_50k is the hardest benchmark here: about ten records per person, half of them without
a surname or a birth date, names such as "tom baron chudleigh" or just "sir", and corrupted
dates. Two limits add up (`scripts/historical_blocking.py`, `scripts/historical_labels.py`):

- **Blocking.** With exact keys alone, a perfect matcher could reach only 93.34
  clustered F1: many people's records share no key at all (a blank surname, Tom against Thomas,
  a mistyped date). Similarity blocking on the names within a birth place
  (`"lsh_blocking": {"fields": ["first_name", "last_name"], "with": "birth_place"}`) lifts that
  ceiling to 96.81 for 13% more candidate pairs. The historical_50k benchmark
  config has used it since 0.1.0: over three label draws the forest scores 86.60 with
  1,000 random labels and 87.99 with active ones (`scripts/matcher_bakeoff.py`),
  against 85.68 and 87.02 with the exact keys alone under the same threshold rule.
- **The matcher.** More labels help only a little. With 1,000 / 3,000 / 6,000 random labels the
  forest scored 86.08 / 86.24 / 87.44 with the exact keys and
  87.91 / 89.17 / 88.53 with similarity blocking (two draws each), and
  even the best threshold in hindsight reached only 89.83. The remaining errors carry little
  evidence: wrongly joined pairs mostly share a surname and a birth place and nothing else, and
  many true pairs disagree on place or date.

Tried without gain: the GB country profile, for its nicknames (86.73 against
86.35); comparing whole names by word overlap; and accepting weaker links only where a third
record backs them up (worse: 84 to 86). On a dense file of your own where one person's records
often end up as several customers, try similarity blocking on the names, with a field that keeps
blocks small, and compare the cross-fitted F1 in `summary.json`. Labels cannot show what blocking
misses: they are drawn from the candidate pairs.

### Larger files

**Speed.** On a million records - the synthetic file copied 50 times with copy-specific names
and contacts, so blocks do not grow as a real file's would: a throughput test on partitioned
data - custmatch took 111 seconds with default settings and 100 with `"blocking": "fixed"`
(`results/custmatch_scale*.json`). In an earlier run, not saved to `results/`, Splink took about
28.5 minutes on the same file. Most of that gap is candidate pairs (about 24.7 million for
Splink against 2.4 million): the junk contact values are shared across all 50 copies, and
custmatch drops those hub blocks while Splink, as configured, did not - an unequal setup, so
compare per-pair speed, where the two were within about 1.5x. A faster language would not change this picture: the forest and clustering
already run in compiled code, and the time goes on how many pairs are compared.

**Larger files** (`scripts/modal_scale.py`, `results/scale_large.json`): the same copies, on a
cloud machine with 16 cores and 128 GiB, with 1,000 random labels, run before and after the memory
redesign (numpy blocking, chunked features and predictions). The same code ran up to 40% slower on
one cloud run than the other, in stages the redesign did not touch, so the times are a range:

| Records | Candidate pairs | Full run (two runs) | Peak memory, before / after the redesign | Households, golden records, outputs | Clustered F1 |
| --- | --- | --- | --- | --- | --- |
| 2.0 million | 4.9M | 6 min | 7.5 / 7.7 GB | 43% | 97.04 |
| 5.0 million | 12.2M | 16 to 23 min | 17.6 / 17.6 GB | 45% | 97.55 |
| 10.1 million | 24.4M | 37 to 57 min | 33.4 / 33.7 GB | 47% | 96.89 |

Ten million records fit on one machine, with the same accuracy. On these copies - about 2.4
candidate pairs per record - memory is dominated by the records and the working tables around them,
so the redesign, which cut the cost per candidate pair from 288 to 155 bytes on 7 million NCVR pairs
(14 pairs per record; `scripts/memory_profile.py`), left it about where it was: roughly 3.3 GB per
million records, so a 16 GB laptop tops out near four million. (The record table itself is about
200 MB per million: pandas 3 stores text as Arrow strings.) The last stage - households, golden
records and writing the outputs - is over half the run at ten million and grows faster than the
file, the place to optimise next.

**Faster stages, same results (Tier 1, 0.1.0).** Golden records for the default rule are chosen for
every customer at once; household addresses are cleaned once per distinct value and their fuzzy
street comparison runs only between streets that could merge (it grew with the square of the
file); small batches are scored tree by tree instead of through the forest's thread pool; feature
columns and contact weights are prepared once per run. Every output stayed identical. On a laptop
at a million records, three runs each: a median of 98 s before, 73 s after. On Modal at ten
million: 57 minutes before, 38 after, the forest stage 942 s to 433 s - measured on different days,
and Modal's machines vary: run side by side at two million, stages whose code did not change took
43% longer on one container than the other. Peak memory rose about 11% (7.6 to 8.5 GB at two
million, side by side), from caching converted columns during scoring.

A second round, also with identical outputs, rewrote the household address merging (each street
once, in numpy steps, instead of every similar pair - a thousand near-identical streets had half a
million), factorised blocking keys column by column, and assembled golden records and link
evidence column by column. Ten million records then took 31 minutes, the last stage 796 s (from
1612 s originally), with the same clustered F1 and peak memory back to 34.0 GB: releasing the
scoring caches before the last stage removed the rise.

**One real file of millions: the full NCVR benchmark** (`scripts/modal_ncvr_full.py`): all five
sources, 5,000,000 records of 3,500,840 people with real name and postcode frequencies,
labelled as a user would (300 random, then 700 by active learning). It ran on the same machine
and took 3.2 hours, most of it the seven active-learning rounds (21 to 22 minutes
each, every round rescoring all 69 million candidate pairs) - the final run
was 28 minutes, at 55 GB. It scored **84.53** clustered F1 (precision
90.2, recall 79.6), against 95.63 on 200,000 of the same people. Two
things that were fine on the sample broke at full size, and `summary.json` warned of both:

- **Blocks grow with the file.** The keys chosen on 200,000 people (postcode plus an initial)
  make blocks of a few dozen there; with 3.5 million people many exceed `max_block` and are
  skipped, so true pairs are never compared and recall falls.
- **Matches are rarer among random pairs.** Only 11 of the 300 random labels were matches, too
  few to judge the threshold (the warning asks for at least 30).

Tune blocking and the label count on the full file, not a sample. Two reruns after the memory
redesign:

| Full NCVR run | Clustered F1 | Precision / recall | Random matches among the labels | Peak memory |
| --- | --- | --- | --- | --- |
| As above, before the memory redesign | 84.53 | 90.2 / 79.6 | 11 | 55.1 GB |
| The same, after it | 84.33 | 89.8 / 79.5 | 13 | 18.6 GB |
| Oversized blocks split (`"blocking": "fixed"`), 1,000 random labels | 87.19 | 87.7 / 86.7 | 30 | 26.4 GB |

The redesign cut peak memory by 66% at the same accuracy. Splitting blocks instead of
dropping them, with enough random matches to judge the threshold, won back 2.9 of the points lost
against the 200,000-people sample - recall rose from 79.5 to 86.7 - and no warning fired; the
rest of the gap is still open. (Both reruns' times are left out: they were slowed by a defect in the
new blocker, since fixed, that scanned every block entry for each of about 50,000 skipped blocks.
On the full file the fixed blocker takes about 5 to 8 minutes, against about 9 for the old one.)

### What had to change to run this on a laptop, and what it costs

| Deviation | Reason | Effect on comparability |
|---|---|---|
| Ditto `max_len` 128 instead of the paper's 256 | At 256 a training step takes **76 s** on this machine (it exceeds RAM and swaps); at 128 it takes **0.9 s** | Truncates the longest records. Mainly affects Abt-Buy (long descriptions) and Company; the structured sets serialise well under 128 tokens |
| Ditto eval batch `batch_size*2` instead of `*16` | The 512-row eval batch was the single biggest memory spike | None — inference only |
| `apex` fp16 removed, device `mps`, `AdamW` from `torch.optim` | apex is CUDA-only | fp32 instead of fp16; if anything slightly more accurate, and slower |
| spaCy `en_core_web_lg` freed after preprocessing | It stayed resident (~1 GB) through training | None |
| One run per dataset (`run_id 0`) instead of the paper's averaged repeats | Time | Single-run variance: treat single runs as ±2 F1 (chapter 10); on Beer and iTunes one flipped prediction moves F1 3–7 points |
| Local Llama-3.1-8B-Instruct (4-bit) for the first LLM pass | The `OPENAI_API_KEY` in the environment returned 401 | Different model class; compared against published 8B numbers. GPT-4o and GPT-4o-mini were later rerun directly (chapter 10); GPT-4 remains cited |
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

---

## 7. Golden records

Matching is only half the job: the golden record must say the right thing. How much a merged
record recovers, and why the source data, not the matcher, becomes the limit.

### Golden records: does the merged record say the right thing?

`scripts/golden_record.py`.

Every benchmark in chapters 2-10 — and every benchmark in the literature surveyed in chapter 1
— scores only **linkage**: which records belong to the same customer. None of them scores
**survivorship**: given a cluster of noisy records, what should the surviving record contain?
That is half of what a customer master actually does, and it had gone untested here.

pseudopeople closes the gap, because it can regenerate the identical population with noise
disabled (`config=psp.NO_NOISE`), giving the true value of every field for every person.

#### How much is actually recoverable

| Field | Raw records correct | Best survivorship rule | Ceiling (true value present in the cluster) |
|---|---|---|---|
| first_name | 96.15 | **97.29** | 98.57 |
| last_name | 97.05 | **98.13** | 98.91 |

With perfect linkage handed in, merging recovers about **half** of the available error on
names — first_name 96.15 → 97.29 against a ceiling of 98.57 — and the remaining ~1.4% is
unrecoverable because *no record in the cluster holds the true value*. No survivorship rule
can invent information that is not there.

#### Why modal voting underperforms here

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

#### Linkage error vs survivorship error

| | All fields correct |
|---|---|
| Predicted clusters (our pipeline, 97.8 clustered F1; includes the forest's training records) | 90.46 |
| Oracle clusters (perfect linkage) | 91.38 |

Perfect linkage would buy **0.9 points** of golden-record accuracy (1.1 on test customers
only, chapter 5's Ditto run: 90.41 against 91.52). The other ~8.6 points of
error are noise in the source data that survivorship cannot undo. That is worth knowing before
spending another month on the matcher: at this level of linkage quality, **the matcher is no
longer the bottleneck — the source data is.**

That was a bound; chapter 5's Ditto run lets it be measured with a real, better matcher. On the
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

---

## 8. Matching for marketing: against a CDP

Customer data platforms (CDPs) match deterministically, on exact identifiers. For marketing,
a wrong merge sends one person's message to someone else - so this chapter measures both
coverage and wrong-person contacts, against a CDP tuned on the truth.

### Deterministic CDP matching vs custmatch

This first comparison used one generated population and F1; "Reassessed for marketing" below
repeats it on three populations with the measures a marketer cares about, and supersedes it.

Customer data platforms such as Twilio Segment resolve identity deterministically: two
profiles merge when they share an exact identifier - a user ID, email, phone or cookie - with
limits on how many values of each a profile may hold. Many sites make accounts optional, so
how much a CDP can link depends on how many visitors sign up. `scripts/cdp_comparison.py`
reimplements Segment's documented rules (user ID limit 1, others 5; on a limit, the incoming
event's lowest-priority identifier is dropped and the match retried; case-insensitive values;
its recommended blocked values) and runs them and custmatch on the same records and events: the
sparse Australian file plus generated web events, at two sign-up rates. Web and app records
carry the cookie of the device they were made on, as a CDP sees them (about half of all
records; some on a shared family laptop). High: 70% of people have
an account, and 46% of records carry a user ID. Low: 15% and 10%. Both have the same
family laptops and call-centre agents as "Cookies and device IDs". "Well configured" means
cleaned identifiers, one email and one phone per profile, and junk blocked - including every
value held by more than ten records, as an admin reviewing the commonest values would.
Mean of three runs:

| Method | High sign-up: F1 (precision / recall) | Low sign-up: F1 (precision / recall) | Among records with no email, phone or user ID, low sign-up: F1 | Largest profile |
| --- | --- | --- | --- | --- |
| Segment-style, defaults, identifiers as written | 18.4 (11 / 60) | 6.7 (4 / 50) | 0.0 | 245 |
| Segment-style, defaults, identifiers cleaned | 20.8 (12 / 70) | 8.1 (4 / 62) | 0.0 | 245 |
| Segment-style, well configured | 80.2 (92 / 71) | 74.6 (89 / 64) | 0.0 | 8 |
| custmatch | 89.5 (92 / 87) | 87.2 (92 / 83) | 82.0 | 27 |

- **Out of the box, deterministic matching collapses.** Placeholder emails that store staff type
  for customers without one - noemail@noemail.com, na@na.com, the store's own address - each
  joined over a hundred people into one profile; Segment's default blocked values do not include
  them. Most of a CDP's identity work is finding and blocking such values.
- **Well configured, it is precise where identifiers exist, and blind elsewhere.** It cannot
  link two records unless an identifier joins them, so a person who used a different email in
  each system, or a record with only a name, stays apart: it scored 0 on records with no email,
  phone or user ID, where custmatch scored about 82 - by construction: those
  records are all store records, which carry no cookie, and they hold only 29 true pairs, so
  the custmatch figure is noisy.
- **Fewer sign-ups hurt deterministic matching more:** it lost about 6 points from high to low sign-ups, custmatch about 2. With few accounts there are few user IDs to join on, and the
  fuzzy evidence - names, birth dates, near-identical contacts - carries more of the weight.
- **Family emails and phones remain a cost** for deterministic matching even when well
  configured: two people sharing one email are one profile. custmatch profiles such values as
  shared and weighs them accordingly.
- **The caveat:** a CDP with a logged-in user ID on nearly every event and record does better
  than either scenario here. The comparison is generous to deterministic matching in one way
  too: its tuning blocked junk with knowledge of this file.

#### Reassessed for marketing: wrong-person contacts

F1 weighs a wrong merge the same as a missed one. In marketing a wrong merge is worse - it sends
one person's offers or details to someone else, often a former partner - and that complaint is
why many marketers prefer deterministic matching. `scripts/cdp_reassess.py` reruns the
comparison with that in view, on three independently generated populations
(`scripts/au_customer_data.py --seed`), one label draw each:

- **The CDP tuned on the truth,** over value limits of 1, 2 and 5 emails and phones, blocking of
  values held by more than 3, 5, 10 or 20 records, and one or five cookies per profile. Two
  settings are shown: the one with the best F1 (one email, one phone, values on more than 5
  records blocked) and the most precise (the same, values on more than 3 records blocked, one
  cookie per profile). No CDP administrator has the truth to tune against, so this is generous.
- **custmatch as a user would run it:** its default threshold, and `"min_precision": 0.97` -
  the setting, not a threshold picked afterwards - on the same 1,000 labels (300 random, 700
  active). And with worse labels: 5% of them flipped, and 300 random labels with no active
  learning.

"Contacted at someone else's email" is the share of records whose customer's chosen email - the
commonest real one on its records - was never used by that record's person.

| Data | Method | Precision (range over datasets) | Recall | Contacted at someone else's email | Wrong pairs: same household | Wrong pairs: strangers |
| --- | --- | --- | --- | --- | --- | --- |
| Many sign-ups | CDP-style, tuned for F1 | 92.3 (92-93) | 70.4 | 1.45% | 504 | 189 |
| Many sign-ups | CDP-style, tuned for precision | 95.7 (96-96) | 64.3 | 0.58% | 262 | 79 |
| Many sign-ups | custmatch, default threshold | 93.5 (91-96) | 86.2 | 0.86% | 237 | 487 |
| Many sign-ups | custmatch, `min_precision` 0.97 | 98.3 (98-99) | 58.1 | 0.05% | 8 | 114 |
| Many sign-ups | custmatch, 5% of labels wrong | 91.6 (83-97) | 81.2 | 0.93% | 62 | 849 |
| Many sign-ups | custmatch, 300 random labels only | 81.5 (72-89) | 80.5 | 2.93% | 607 | 1713 |
| Few sign-ups | CDP-style, tuned for F1 | 88.3 (88-89) | 63.1 | 2.06% | 707 | 286 |
| Few sign-ups | CDP-style, tuned for precision | 92.8 (92-93) | 56.3 | 0.94% | 406 | 115 |
| Few sign-ups | custmatch, default threshold | 91.3 (88-94) | 82.4 | 1.65% | 166 | 776 |
| Few sign-ups | custmatch, `min_precision` 0.97 | 97.8 (97-98) | 46.7 | 0.08% | 14 | 112 |
| Few sign-ups | custmatch, 5% of labels wrong | 82.5 (69-95) | 78.7 | 1.99% | 84 | 2069 |
| Few sign-ups | custmatch, 300 random labels only | 80.6 (73-88) | 73.5 | 2.50% | 487 | 1680 |

**No method wins on every count:**

- **custmatch at its default** finds 16 to 26 points more of each person's records than the CDP
  settings, but it is 1.5 to 2 points less precise than the precision-tuned CDP and sends more
  records to someone else's email (0.86% against 0.58% with many sign-ups, 1.65% against 0.94%
  with few). It makes about three to seven times as many wrong merges between strangers (similar
  names on sparse records), and far fewer within households. Its default is for finding
  customers, not for contacting them.
- **custmatch with `min_precision` 0.97** is the safest for contacting people: about 98%
  precision and a tenth or less of the wrong-person emails of the most precise CDP setting - but it
  finds about 6 to 10 points fewer matches than that setting. Safety is bought with missed matches, as with any
  method.
- **Couples are the CDP's weak point,** as practitioners report: most of its wrong merges are
  within a household (a family email, a shared laptop's cookie).
- **custmatch needs good labels.** With 300 random labels, or 5% of labels wrong, its precision
  swung from about 70 to the high 90s between datasets and between reruns of the same one -
  unreliable, and often worse than the CDP. (These rows are one label draw per population: a
  controlled rerun moved such a setup's precision by up to 15 points with nothing changed but the
  run, so read them as ranges, not values.)
  A deterministic CDP needs no labels. `summary.json` warns when the labels are random-only or
  hold too few matches.

**What this cannot show.** The populations are generated, and their error rates and shared
contacts are our assumptions; without family emails the CDP's precision rises to 93-96
(`scripts/au_customer_data.py --no-shared`, one dataset). One label draw per dataset. A CDP with
a logged-in user ID on nearly every record would do better than either scenario here. The
academic record-linkage literature agrees in direction: probabilistic linkage gives a better
trade-off between missed and false matches when identifiers have errors, and deterministic
linkage fewer false matches at the cost of many missed ones (Tromp et al., Journal of Clinical
Epidemiology 2011). Much of "probabilistic" matching's reputation in marketing comes from device
graphs that link people by IP address and behaviour - a different technique, measured at 13 to
16% accuracy for IP-to-email links - not from matching on names and contact details.

#### Couples who separate

The commonest complaint: a couple shared a home and perhaps a family email; they separate; one
moves out, and the new records are matched to the old household, so offers or personal details
reach the ex. `scripts/separation_research.py` builds that case on the many-sign-ups CDP data of
three generated populations: in each, half the couples (two-person households, and adults
sharing a family email) separate - 3,420 in all. The one who leaves has half their records made
after the split, with a new address and postcode, made on their own new device, and - habits
outlast relationships - the family email kept on half of those that had it. Every record carries
a date, the post-split ones newest; after the split the family email and the old home are the
ex's. Over the leavers' 3,265 post-split records, mean of the three populations, one label draw each:

| Method | Merged with the ex | Ex's email, brought in by matching | Ex's email, on the record itself | Post to the ex's address | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| CDP-style, tuned, commonest details | 3.77% | 1.81% | 1.78% | 1.75% | 92.4 | 70.2 |
| CDP-style, tuned, newest details (last write wins) | 3.77% | 1.38% | 1.78% | 1.50% | 92.4 | 70.2 |
| custmatch, default threshold | 0.37% | 1.30% | 1.78% | 1.32% | 88.4 | 86.3 |
| custmatch, contact safety | 0.37% | 0.58% | 1.69% | 1.32% | 88.4 | 86.3 |
| custmatch, contact safety + newest details | 0.37% | 0.59% | 1.78% | 1.29% | 88.4 | 86.3 |
| custmatch, contact safety + `min_precision` 0.97 | 0.06% | 0.58% | 1.69% | 0.83% | 98.4 | 66.0 |
| custmatch, contact safety + newest + `min_precision` 0.97 | 0.06% | 0.53% | 1.75% | 0.83% | 98.4 | 66.0 |

- **Matching the leaver to the ex** is where the methods differ: the CDP did it to 3.4, 4.4, 3.5%
  of post-split records in the three populations - a family email, or a household device used
  before the split - and custmatch to 0.8, 0.3, 0.0%; with `min_precision` almost never.
- **Most of the remaining risk is not a matching error.** It is the leaver's own details going
  stale: their earlier records - correctly matched to them - carry the family email and the old
  address, and some post-split records still carry the family email themselves. Contact safety
  (a personal email preferred over a shared one) cut the ex's email brought in by matching from
  1.3% to 0.6%; choosing the newest details (dates and `"most_recent"` survivorship, or a CDP's
  last-write-wins) added little on top. A leaver whose only address on file is the shared one will be written
  to there by any system until they give a new one.
- **The family email on a record itself** (1.8%) can only be flagged, not fixed: `contacts.csv` marks
  a household-shared email or phone (`email_shared`), so a campaign can skip or confirm it.
- **Not like-for-like:** custmatch's contact-safety rows pick a contact per record
  (`contacts.csv`); a CDP has one email per profile. And about ten post-split records make a
  percentage point in each population, so differences under half a point are within noise.

---

## 9. Against other tools

custmatch against Splink, dedupe and others, on the same records and labels - including each
tool's own datasets - and on a public benchmark of real voter names.

### Compared with other open-source tools

A feature comparison as of 2026-09-26; Splink and dedupe were also run, below. Zingg was not.
custmatch is the only one of these that tunes its threshold on the clustered result, and the
only one with built-in household and junk-contact handling. Since this comparison it has gained
active learning, per-link explanations, incremental matching and a million-record run; it still
lacks a no-labels start and distributed scale.

**At a million records, against Splink 5** (`scripts/head_to_head.py --copies 50`,
`results/head_to_head.json`). The synthetic customer file copied 50 times (1,006,700 records),
one laptop (Apple silicon, 16 GB), one tool at a time, the same 1,000 labels. Splink 5.0.0 on
DuckDB, configured as its documentation recommends: blocking rules mirroring custmatch's keys,
name and email comparisons with term-frequency adjustment, u by random sampling, m by EM or
from half the labels, the threshold chosen on the labels, Splink's own clustering. Splink's time
is its own training, prediction and clustering, not loading or writing results:

| 1,006,700 records | Seconds | Peak memory | Candidate pairs | Precision | Recall | Clustered F1 |
| --- | --- | --- | --- | --- | --- | --- |
| custmatch (the whole run: also households, golden records, outputs) | 71.0 | 3.64 GB | 2.4 M | 98.22 | 97.75 | **97.99** |
| Splink, blocks over 60 records skipped, m from labels | **21.6** | 5.96 GB | 14.5 M | 79.75 | 78.03 | 78.88 |
| Splink, blocks over 60 records skipped, EM | 37.0 | 5.70 GB | 14.5 M | 75.28 | 71.16 | 73.16 |
| Splink, blocking as above with no cap, m from labels | 503.7 | 5.59 GB | 24.7 M | 66.47 | 78.03 | 71.79 |
| Splink, blocking as above with no cap, EM | 531.5 | 5.33 GB | 24.8 M | 75.28 | 71.16 | 73.16 |

Without a cap, placeholder contacts (`a@a.com`, `9999999999`, each on about 20,000 records)
give Splink's email and phone rules 2.4 billion comparisons, and DuckDB spills to disk. Skipping
those blocks - what checking Splink's `n_largest_blocks` suggests - makes it the faster tool:
22 seconds against custmatch's 38 for loading, blocking and the forest (the rest of custmatch's
71 is households, golden records and outputs, which Splink does not produce). custmatch is 19
points more accurate, on both precision and recall: Splink's model cannot discount shared
household values and placeholders, which this file is full of. At 20,134 records (one copy) the
gap was 13 points (97.38 against 84.19) and the two took 5.4 and 4.4 seconds.

**On each other's home data, with dedupe** (`scripts/home_data_benchmark.py`,
`results/home_data_benchmark.json`). Splink's four bundled datasets and dedupe's two examples
(github.com/dedupeio/dedupe-examples). All three tools learn from the same labelled pairs
(custmatch's sampler, seed 1, answered from the truth). dedupe 3.0.3 trains on them through its
training file - not its interactive console - and clusters at its documented threshold, 0.5; it
uses its examples' settings on its own data and fields mirroring Splink's comparisons on
Splink's. It samples at random without a seed, so it ran three times: the mean, and the range
where runs differed. Splink uses its documented settings on its own data
(`scripts/splink_datasets_benchmark.py`, the threshold from the labels) and plain string
comparisons on dedupe's, which document none. custmatch uses its defaults. Clustered F1:

| Dataset | Records | custmatch | Splink | dedupe (3 runs) |
| --- | --- | --- | --- | --- |
| fake_1000 (Splink's) | 1,000 | 87.11 | 58.36; **92.52** with its tutorial's looser blocking | 70.26 (70.12-70.53) |
| febrl3 (Splink's) | 5,000 | 99.42 | **99.63** | 98.11 |
| febrl4 (Splink's) | 10,000 | **99.84** | 99.83 | 99.11 |
| historical_50k (Splink's) | 50,578 | **87.02** | 76.82; 82.79 at its documented threshold | 80.02 (77.51-81.43) |
| csv_example (dedupe's: childcare sites) | 3,337 | 86.95 | 64.59 | **91.37** (86.72-93.70) |
| patent_example (dedupe's: patent applicants) | 2,379 | 75.88 (6.93 without the large-block check); **87.26** with `"max_block": 300` | 80.19 | 49.66 |

dedupe's two examples hold organisations, not people: custmatch reads the organisation's name as
a surname, with no first name. On the patent file one applicant has 676 records, and custmatch
skips any block of more than 60 records (`max_block`) as a likely hub: before the large-block
check ("How it decides") only 3.3% of the true pairs were ever compared and it scored 6.93. The
check, on by default, sees that the oversized company-name blocks are one entity each and
compares them: 75.88. Its run also warned about the blocks it still skipped ("... raise
"max_block" if these values are legitimately common"); following that, `"max_block": 300`
scored 87.26, ahead of Splink and dedupe. Splitting the oversized blocks instead (`"blocking": "fixed"`) reached only 14.12: this
file has no second key to split them by. Splink compares every pair in its blocks, whatever
their size. dedupe wins on its childcare sites.
On people, custmatch leads on the noisy and dense files and the three are close on the febrl
sets. dedupe's errors are missed matches - its precision was 96.9 to 100 everywhere, its recall
as low as 33.0 at the default threshold.

dedupe is the closest rival on accuracy and much the slowest: on the synthetic customer file at
20,134 records it scored **97.75** against custmatch's 97.38, in 499 seconds and 8.5 GB
against 5.4 seconds and 0.35 GB, and its peak memory was 4.0 to 9.2 GB on the six datasets of
1,000 to 50,578 records. A million records was not attempted on a 16 GB laptop.

Caveats. The synthetic file was generated for this project, so its difficulties - placeholders,
households, sparse records - are the ones custmatch was designed around. An expert could
configure Splink or dedupe better than these documented setups, and the configurations are in
the scripts for anyone to improve. custmatch and Splink ran once per dataset, on one label draw.

**Benchmarked against Splink** on the same synthetic file, scored identically
(`scripts/splink_vs_custmatch.py`), clustered F1:

| | Clustered F1 |
| --- | --- |
| Splink, no labels, at p > 0.9 / p > 0.99 | 1.41 / 29.76 |
| Splink, no labels, best threshold (picked on the truth) | 83.91 |
| Splink, threshold chosen on the same 1,000 labels | 83.03 |
| Splink, m-probabilities from 500 labels | 84.43 |
| custmatch, 1,000 random labels | **97.28** |

Splink runs in 7 seconds but cannot separate household members: same surname, same address
and a shared family email outweigh a different first name, and unsupervised training learns
households rather than people. Its match probabilities also pile up at 1.0; thresholds must be
set on match weight (the best was about 20, probability 0.999999).

| Tool | Licence | Matching | Threshold tuned on | Labels | Scale |
| --- | --- | --- | --- | --- | --- |
| custmatch | Apache 2.0 | forest with rich features, optional Splink score and Ditto, gated LLM labelling | clustered result | active learning, or LLM behind a check | one machine, 1M records in under 2 min |
| [Splink](https://github.com/moj-analytical-services/splink) | MIT | Fellegi-Sunter (unsupervised) | pairs | none | DuckDB, Spark |
| [Zingg](https://github.com/zinggAI/zingg) | AGPL-3.0 + paid tiers | supervised | not documented | active learning | Spark, Snowflake |
| [dedupe](https://github.com/dedupeio/dedupe) | MIT | logistic regression | user-set | active learning | one machine |
| [recordlinkage](https://github.com/J535D165/recordlinkage) | BSD-3 | EM or supervised | not found | optional | small to medium |
| [pyJedAI](https://github.com/AI-team-UoA/pyJedAI) | Apache-2.0 | unsupervised or supervised, embeddings | not found | optional | one machine |
| [fastLink](https://github.com/kosukeimai/fastLink) (R) | GPL-3 | Fellegi-Sunter | not found | none | one machine |

**On Splink's own datasets, with Splink's own settings** (`scripts/splink_datasets_benchmark.py`).
Splink runs its official v4.0.17 example notebooks verbatim; custmatch gets the same fields and
Splink's blocking rules through its config. Clustered F1 against each dataset's ground truth:

| Dataset | Splink, documented | Splink, best threshold (picked on truth) | custmatch, 1,000 random labels | custmatch, 300 random + 700 active |
| --- | --- | --- | --- | --- |
| febrl3 (5k, dedupe) | no threshold documented | 99.79 | 99.92 | **99.99** |
| febrl4 (5k + 5k, link) | 99.58 | 99.95 | 99.97 | **99.99** |
| historical_50k (50k, dense) | **82.79** | 82.87 | 82.08 | 78.00 |
| fake_1000 (1k, very noisy), tutorial's loose blocking | 92.52 | 92.52 | 88.19 | **94.45** |

That table is custmatch before its two matcher options. custmatch's fake_1000 row uses a config
tailored as Splink's tutorial is: the same loose blocking, `max_block` 200 and fuzzy date of
birth and email. With its default config it scored 76.00 / 78.38, and Splink with the
tutorial's first, tighter blocking scored 58.11.

**With rich features and the Splink feature** (removed in 0.1.0; `scripts/beat_splink.py`, same labels and seeds;
random / active labels):

| Dataset | Splink | custmatch, rich + Splink feature, 1,000 random | custmatch, rich + Splink feature, 300 + 700 active |
| --- | --- | --- | --- |
| febrl3 | 99.79 (best threshold) | **99.99** | 99.95 |
| febrl4 | 99.58 | **99.99** | **99.99** |
| historical_50k | 82.79 | 86.57 | **87.19** |
| fake_1000 | 92.52 | 93.89 | **98.35** |
| synthetic customers | 84.43 | 96.77 | **98.86** |

In this single label draw, with 1,000 random labels, custmatch scored at or above Splink on
every dataset, by 3.8 points on the dense
historical_50k; active learning added more everywhere except the dense file and febrl4. Over
three draws (`scripts/matcher_bakeoff.py`, rich features, no Splink feature; the threshold rule
before 0.1.0) the forest averaged
99.50 / 99.83 / 93.36 / 97.54 / 86.29 on febrl3 / febrl4 / fake_1000 / synthetic /
historical_50k: ahead of Splink on four, 0.29 behind on febrl3. Two caveats: Splink here uses
no labels and custmatch 1,000, and the rich features were developed on these same datasets, so
none of them is a held-out test of the design. Rich features alone (the default) score 99.42 / 99.84 / 87.02 / 92.46 / 97.28 on
the same five. Two ideas did not work: drawing half of each active batch at random did not fix
dense files, and a near-zero-label route (100 hand labels gating 900 LLM labels from Jev) scored
97.21 / 75.26 / 68.15 / 96.93 on febrl4 / historical_50k / fake_1000 / synthetic (before the
sparse-junk fix; not rerun, as it costs LLM calls) - behind Splink on
three, because a 100-pair check is too small to catch a labeller that misses matches. Splink
still needs no labels at all; custmatch needs about 1,000 to beat it.

Senzing is a commercial product rather than open source; check its current licence terms for
evaluation limits. Ditto and Magellan are research code without recent releases.

Gaps closed: the Splink benchmark, active learning, explanations, incremental matching, a
million records on one machine (contact profiling was vectorised: 7 s to 0.1 s at 20k), and
beating Splink on dense data (rich features, then the Splink feature, now custmatch's own match weight).

Gaps still open:

- **Starting with no labels.** Seeding custmatch with Splink's 2,000 most confident calls gave
  labels that were 99.85% correct and a forest that scored 19.93: the seeds are only the easy
  extremes, never the hard household cases. Labels must be representative, not just right.
  Use 300 hand labels plus active learning, or gated LLM labels.
- **Distributed scale.** At 1M records blocking takes 14 s of 101 (default settings). Ten million
  records ran on one 128 GiB machine in 37 minutes
  (33 GB at peak); beyond what fits in one machine's memory - roughly 30
  million records at that rate - a distributed backend would be needed.
- **Active learning on dense files** is inconsistent: on historical_50k it lost to random labels
  with rich features alone (86.20 against 87.02) and won with the Splink feature on (87.19
  against 86.57). One draw each. Over three draws with similarity blocking it won on average
  (87.99 against 86.60), and with the match weight it won narrowly (88.71 against
  88.51). On dense files, compare both on your own data.

### A public benchmark: North Carolina voters (NCVR)

The Leipzig NCVR benchmark (Saeedi et al., University of Leipzig; CC BY 4.0) holds real names
from the North Carolina voter roll in five sources of a million records each, with duplicates
whose values were corrupted by a generator (20% of records, two changes each: "mar6ha litttle",
"millers ceeek", postcode "28|73"). Four fields only - first name, surname, town and postcode -
so it is a test of sparse, name-only matching at scale; its errors are synthetic. The data is
not in this repository (it is real people's names); `scripts/ncvr_leipzig.py` says where to
download it. Each run takes a random sample of people with all their records across the five
sources, 300 random + 700 active labels from the truth, and scores against the true people;
the ceiling accepts every true pair blocking proposes.

| Sample, blocking keys | Draws | Records | Clustered F1 | Precision | Recall | Ceiling F1 | Pairs compared | Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20,000 people, default keys | 3 | 28,534 | 95.51 | 99.74 | 91.64 | 95.64 | 0.4M | 10 s |
| 20,000 people, + postcode and initial keys | 3 | 28,534 | 99.22 | 99.57 | 98.88 | 99.46 | 0.5M | 12 s |
| 200,000 people, default keys | 1 | 285,812 | 89.77 | 99.00 | 82.11 | 90.36 | 2.2M | 51 s |
| 200,000 people, + postcode and initial keys | 3 | 285,713 | 95.63 | 98.13 | 93.27 | 97.42 | 7.2M | 121 s |

- **The matcher is not the limit; blocking is.** custmatch scores within about half a point of
  the ceiling - the best any matcher could do with the pairs blocking proposed - at 99.7%
  precision on 20,000 people, and within two points on 200,000. The missing recall is pairs
  never compared.
- **The common miss:** both names corrupted, town and postcode intact. Postcode alone cannot
  catch it: a postcode holds thousands of people, so the block is skipped as too big. A key of
  postcode plus a name's first letter can:

```json
  "extra_blocking": [["postcode"], ["postcode", "first_name:first1"], ["postcode", "last_name:first1"],
                     ["town", "last_name:soundex"]]
```

  `extra_blocking` keys take the blocking transforms: `first1`, `first3`, `soundex`, `year`.
- **Larger files need it more.** At 200,000 people more blocks grow past the size limit and
  recall falls with the default keys; the narrower keys recover most of the pairs (ceiling
  90.4 to 97.4) at three times the comparisons, and F1 rose from 89.8 to
  95.6. The default keys were run on one draw at this size, and the full benchmark (five
  million records) was not run.

**Against Splink.** Splink 4 (`--splink`) ran on the same samples with the same blocking keys -
DuckDB has no soundex, so its town key uses the surname's initial, which proposes more pairs -
name comparisons with term-frequency adjustment, town by Jaro-Winkler and postcode by edit
distance. Clustered F1, mean (range) over the draws:

| Postcode and initial keys | Draws | custmatch | Splink, m from all labels, p > 0.99 | Splink, m from all labels, threshold from labels | Splink, m from the 300 random labels, p > 0.99 | Splink unsupervised, best in hindsight |
| --- | --- | --- | --- | --- | --- | --- |
| 20,000 people | 3 | 99.22 (99.0-99.4) | 98.01 (97.8-98.1) | 97.68 (96.9-98.4) | not run | 84.97 (84.4-85.6) |
| 200,000 people | 3 | 95.63 (94.7-96.2) | 93.94 (93.7-94.2) | 88.34 (85.9-92.0) | 79.24 (79.2-79.4) | 63.95 (63.6-64.2) |

- **custmatch led on every draw:** by 1.0 to 2.3 points at 200,000 people. Before 0.1.0's
  threshold rule one draw's threshold came out too strict (85.44 F1, though blocking had
  proposed the pairs), and Splink led on average; see "How it decides".
- **Splink's labels were not its own.** "m from all labels" uses all 1,000, 700 of which
  custmatch's model chose as the most informative; given only the 300 random ones Splink scored
  about 79. Splink's own unsupervised training (EM) did not cope with four corrupted fields.
- On 20,000 people (three draws) custmatch led by about 1 point too. (The 20,000-people Splink figures are from the run before the
  Wikidata name list was removed; the custmatch figures beside them are current.)

Why custmatch's advantage is small or absent here, when it was 13 points on the customer file
(97.2 against Splink's 84.4 given labels): NCVR is the kind of problem Fellegi-Sunter models
handle well - four independent fields with generated typos. custmatch's main advantages need
customer data to work on: junk and shared contacts recognised, households, nicknames and
country cleaning, and the threshold chosen on whole customers to stop chaining. NCVR has no
emails, phones or households. On clean, name-only data, Splink given good labels is as good or
better.

**Two ideas from anonlink** (CSIRO Data61's linkage toolkit):

| Variant | F1, 20,000 people (3 draws) | Precision | F1, 200,000 people (1 draw) | Precision | Ceiling, 200,000 |
| --- | --- | --- | --- | --- | --- |
| Postcode and initial keys | 99.22 | 99.57 | 96.04 | 97.93 | 97.35 |
| + one record per source | 99.35 | 99.86 | 96.47 | 99.19 | 97.35 |
| Similarity (LSH) blocking instead | 98.58 | 99.55 | 94.65 | 96.90 | 96.48 |
| LSH blocking + one record per source | 98.71 | 99.85 | 95.42 | 98.96 | 96.48 |

- **One record per source per person** (`"unique_sources": true`, or a list of sources). Each
  NCVR source is a list of different voters, so a customer holding two records from one source
  is two people; it is cut at its weakest link, as a steward's `different` would cut it, and
  `add` refuses such joins. Precision rose by 0.3 points on 20,000 people and by 1.3 on 200,000,
  where same-name strangers are commoner; no customer is larger than five records, one per
  source. Use it for a source that truly holds one record per person: a voter roll, a loyalty
  scheme, one account per customer.
- **Similarity blocking** (`"lsh_blocking"`): MinHash locality-sensitive hashing of the names'
  letter pairs, so names with typos in both still meet without hand-picked keys - the idea of
  anonlink's blocklib, on plain text. It found nearly as many true pairs as the postcode keys
  (ceiling 96.48 against 97.35 at 200,000 people) with fewer comparisons, and scored
  close to them: 98.58 against 99.22 on 20,000 people. (Before 0.1.0's threshold rule one draw
  dropped to 89.94, which made it look worse than it is.) Hand-picked keys still did a little
  better here; similarity blocking needs no knowledge of the file.

**What that exposed: thresholds from few random matches.** custmatch chooses the threshold on
the randomly drawn labels only - the actively chosen ones are deliberately hard and would bias
it. On NCVR only about one random candidate pair in 25 is a match, so 300 random labels hold a
dozen or so, and the recall estimate cannot tell a wide range of thresholds apart. Until 0.1.0
the strictest of them was taken, which cost real recall on some draws; now the middle one is
(guide "How it decides"), which fixed those draws. With few random matches, label more random
pairs: `summary.json` warns below 30.

---

## 10. Reproducing published results

custmatch is built on published results; these chapters check they hold. Magellan's
classical baseline, Ditto's transformer and zero-shot LLM matching (Peeters, Steiner & Bizer)
were rerun from their authors' code, with what reproduced and what did not.

### What reproduced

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

### Reproduction 1 — Magellan (Mudgal et al., SIGMOD 2018)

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

### Reproduction 2 — Ditto (Li et al., PVLDB 2021)

`scripts/run_ditto_all.sh`, using the authors' own code from `megagonlabs/ditto` with the
minimum changes needed for Apple Silicon (see chapter 6). Configuration follows the paper:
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

#### The failures are training collapses, not bad scores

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

#### The fix: 10% warmup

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

#### What this means if you are reproducing Ditto

1. **Check for the collapse explicitly.** Compare each run's F1 against 2p/(1+p) for that
   dataset's positive rate. If it is sitting on that number, the run is dead, not merely weak —
   and nothing in Ditto's output will tell you.
2. **Run more than one seed.** The published numbers are best-of-20; a single run is not
   comparable to them, and the small datasets swing hardest.
3. **Treat `--da` as suspect** until you have a no-`--da` control.

#### Where the small datasets stand

Beer and iTunes-Amazon improved a lot with MixDA off (55.6 → 80.0 and 63.8 → 82.4) but stay
below the published 90.46 and 97.80. Their test splits hold **14** and **~27** positive pairs,
so one flipped prediction moves F1 by 3–7 points, and the published figure is the best of
twenty runs. Fodors-Zagats, the third tiny dataset, reached 97.7 against 100 — it is the easy
one, near-duplicate restaurant records that Magellan also solves perfectly.

The takeaway is not that these datasets are hard but that **F1 on a test set with 14 positives
is not a measurement.** Any claim resting on Beer or iTunes-Amazon, in any paper, is carrying
a confidence interval several times wider than the differences usually being argued over.

#### A bug in Ditto's augmentation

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

### Reproduction 3 — zero-shot LLM matching (Peeters, Steiner & Bizer, EDBT 2025)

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

#### The GPT rows, rerun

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

#### Newer models: GPT-6 Luna, and Jev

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
to **85.0 — level with Luna, ahead of the forest, for $0.0095**. That is the property chapter 2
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
  chapter 5 still wins on the last: it finds junk values at 100% precision and recall because it
  sees how often a value recurs across the whole file, which a single pair cannot show.
- **The three-way choice matches the yes/no question on matching** and scores 97.7 F1 on
  same-household. Neither household figure is comparable to chapter 5's 90.2, which is for
  whole households across the full file, not for hard pairs.

So the uplift is real and cheap: **criteria plus structured fields**, with the cut-off learned
from a few hundred labelled pairs, and extra questions riding along free.

#### The part that matters for customer matching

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

#### Customer-style person records, where no model can know the people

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
   uncertain middle band that chapter 2 gives Ditto, and chapter 2 tested exactly that: Jev
   there scored 82.97 held out, below the forest alone (84.68). Being best on hard pairs in
   isolation did not make it best in the pipeline.
3. **Measure on your own records before choosing.** The same model moved 28 points between two
   person tasks built the same way. No public benchmark stands in for a specific customer file.

The other two LLM uses the 2025–26 literature supports are labelling training data (Steiner &
Bizer 2026 show Ditto trained on GPT-5.2 labels ≈ Ditto trained on human labels), which chapter 4
tests, and selecting among blocked candidates (ComEM, COLING 2025), which remains untested here.

---

## 11. What the tool adopted, and what it dropped

The findings the tool adopted, and the features it built and then removed when measurement
on its own pipeline did not support them.

### From this research to custmatch

custmatch, the tool in this repository, was built from these findings. Some it adopted, some it
built and later removed when measurement on its own pipeline did not support them:

| Finding | In custmatch |
|---|---|
| Tune the threshold on clusters, and value precision first (chapter 2) | **Adopted** - the core of the tool: the threshold is chosen by closure-aware F1, cross-fitted over folds, with an in-cluster precision check (guide, "How it decides") |
| Shared and fake contacts are separable without labels (chapter 5) | **Adopted and improved** - contacts are profiled before matching, and household contacts are classified again over *customers* after matching, which raised household-contact precision from 57.9% to 84.5% on the same file |
| Households as a separate layer, by address, not by closure (chapter 5) | **Adopted**, with fuzzy streets and merges on a shared household contact plus surname (chapter 5, "Households, fake contacts and placeholders") |
| A transformer, behind a forest veto (chapters 2, 5) | **Built and removed** - the tool's `--ditto` stage declined on customer-style records and needed 12,000 labels to add under a point on historical_50k (chapter 11, "Removed in 0.1.0") |
| LLM labels instead of hand labels, where they are ~99% right (chapter 4) | **Built and removed** - `custmatch label` labelled pairs only after the model got at least 98% of your checked pairs right; tried on synthetic data, it added little over active learning, and sending customer records to a third party is a security risk |
| A zero-shot LLM as the matcher (chapters 10, 2) | **Not used** - best on hard pairs, worst in the clustering path |
| Structure-aware clustering (chapter 2) | **Not adopted** - worth about 0.1 on a well-tuned matcher; correlation clustering was tried in the tool and removed (chapter 11, "Removed in 0.1.0") |
| Blocking sets the ceiling (chapter 3) | **Measured everywhere** - blocking diagnostics before labelling, ceilings beside every benchmark, similarity blocking and split blocks as options; at millions of records blocking is again the main limit (chapter 6, "Larger files") |
| Survivorship is half the job, and bounded by the source data (chapter 7) | **Adopted** - golden records with per-field rules, source priority, newest value with record dates, and the address surviving as one unit |
| With no labels, Fellegi-Sunter (chapter 3) | Splink is the baseline every result is compared against; custmatch has its own Fellegi-Sunter weight as an optional input to the forest (chapter 6, "Blocking, and what Splink, dedupe and Zingg taught") |

### Removed in 0.1.0

Five options were removed because measurement showed they did not earn their place. Configs that
still name them get a warning in `summary.json`; the research behind them stays in the report.

- **The Ditto transformer stage** (`--ditto`, `"ditto_model"`): a fine-tuned RoBERTa (or
  ModernBERT) model judging the pairs the forest could not rule out. On customer-style records
  it declined every time (forest 98.64 against Ditto 97.65 with 1,000 labels). It helped only on
  the dense historical_50k with 12,000 labels (89.43 against the forest's 88.59; 90.02 with
  ModernBERT), at 90 minutes or more and a large install. Chapter 2 has
  the research.
- **Correlation clustering** (`"clustering": "correlation"`): re-checking every pair inside each
  customer and splitting where that raised agreement. It helped a little on the clean synthetic
  file and hurt badly on noisy ones (fake_1000 93.36 to 86.20, historical_50k 86.29 to 78.97):
  asked about pairs blocking never proposed, the matcher called many of them two people. The
  in-cluster precision check and `max_cluster` are the safer defences against chaining.
- **The ambiguity rule** (`"ambiguous_margin"`): holding a record between two people the model
  judged different. It cost 1 to 6 F1 points and added no stability ("Stable matches as records
  arrive"); the twin guard covers the case that mattered.
- **`"missing_as_unknown"`**: scoring a blank name or street as unknown rather than as
  agreement or disagreement. With no labelled example of a blank the model could not use it: it
  made the first-name-and-email scenario fail every time and was roughly neutral elsewhere.
- **The Wikidata cross-language name list**: 97,606 given-name equivalences (Giuseppe - Joseph).
  No measured gain, because most name variants in customer data are anglicisations (Wei ->
  Kevin) that no list holds. A controlled check - the same code with and without the list,
  three label draws (`scripts/modal_name_list_ab.py`, `results/name_list_ab.json`) - found 80.82
  against 80.85 on the Australian file and -0.05 F1 on average over eight CDP populations.

---

## 12. The service

custmatch-server runs the library as a self-hosted service: one database, the batch run on a
schedule, real-time matching over HTTP and a steward dashboard (server/README.md says how it
works). This chapter is what building it found: why one database, what real-time matching costs and
where it differs from batch, what stewards' decisions are worth, and how the dashboard compares with
Splink's charts and the MDM products. Scripts: `server/scale_test.py`, `server/replay_test.py`,
`server/learning_test.py`, `tests/test_server_rules.py`, and the proofs of concept listed at the end.

**At a million records** (`server/scale_test.py`) the real-time matcher starts in 6 s using 0.46 GB
more, matches a record in 24 ms (median) and looks one up in 7 ms. **Stewards' decisions train the
next run's model** (`server/learning_test.py`): 80.0 -> 88.1 clustered F1 over three review rounds on
the demo, against 84.6 when they only override their own pairs.

### One database, not DuckDB

An earlier version read results through DuckDB, in memory in each process, over Parquet files on S3
published by a manifest. A critique found it the weakest part:

- **The serving workload is point lookups** ("which customer is record X in?", "show customer Y"),
  which a column store over remote Parquet answers slowly and with S3 requests per query, and which
  a database with indexes answers directly.
- **Each process loads its own copy**, so memory and reads multiply with workers; and readers must
  notice a new manifest and switch, which is custom code a database does for free.
- **A DuckDB database file is locked by its writer** - a second process could not open it even
  read-only (`poc/storage_concurrency.py`) - so it can never be the shared state.
- **The manifest has no lock.** Two batch runs could race to publish; a transaction in the catalog
  table cannot.
- **A database was needed anyway** for stewards' decisions.

DuckDB stays useful outside the service: an analyst can query the exported Parquet or Iceberg files
with it. Nothing in the service depends on it.

### Real-time matching

**Measured** (`poc/realtime.py`, the sparse Australian demo, 176 records arriving one at a time on
1,590): 21 ms median, 34 ms at the 95th percentile, 55 ms worst, on a laptop. `custmatch add` for one
record took 0.18 s and grows with the file - fine for batches, not for real time.

What it has to handle, and what was measured:

1. **One writer, enforced.** Without it, two simultaneous records of one new person each saw no
   candidates and each started a customer; with it, one customer. The matcher takes a **lease** - a
   Postgres advisory lock, or a lock row in SQLite - so exactly one process writes. Lookups
   (`write=false`) read the database and keep working if the matcher is down.
2. **A compact, rebuildable index.** Built: blocking keys are 64-bit hashes in a sorted numpy
   array beside their record numbers, the records one columnar DataFrame. At a million records the
   first (dict) version took 23.5 s and 1.37 GB to start; this one 6.0 s and 0.46 GB, and a match
   24 ms median (`server/scale_test.py`). The rebuild time is the matcher's recovery time.
3. **One definition of blocking keys** for batch and real time. Built: `core.blocking_families` is
   used by both, and a test checks the hashed keys give exactly the batch blocker's candidate pairs
   (the server's first copy of the keys had already drifted: it missed the LSH keys).
4. **Features depend on file-wide statistics.** Scoring on a small frame changed name rarity by up to
   6.8 until `rich_features` took the file's record count (`n_records`). What remains is inherent:
   contact weights (up to 0.65) and name rarity (up to 0.45) are scored with the statistics as they
   stand when a record arrives, and batch with the statistics after every record has arrived.
5. **Real-time answers are provisional.** After all 176 arrivals, 95.6% of records were in the
   customer a batch run gives (`custmatch add`, one batch: 96.4%). The batch run is the truth; when it
   moves a record, the change reaches users as a merge or split in the history table, with stable IDs,
   and the API marks real-time decisions as provisional until a batch run confirms them.
6. **The batch run's rules, online.** Built: stewards' overrides (`POST /overrides`, stored in the
   database and read by the batch run too): a "same" merges the two customers at once, a
   "different" stops any later merge across it, and a customer already holding both waits for the
   batch run to split it - the API says so. Trusted IDs join, the twin guard caps a twin's score,
   and a record never joins or merges a customer holding another record of a duplicate-free
   source. A "different", a duplicate-free source and a merge's own conflicts win over a "same", as
   in batch. Merges are stored (`realtime_merges`), replayed when the matcher restarts, and applied
   to every customer ID the API returns until a batch run reconciles them; `tests/test_server_rules.py`
   checks each rule now and after the next batch run. Left to the batch run: cookie stitching and
   `max_cluster` re-cuts. (Building this found `trusted_ids` silently ignored by the library unless the
   column was also an extra field; fixed.)
7. **Merging on one record's say-so over-merges.** `server/replay_test.py` runs a batch over half
   the demo, sends the other half through the matcher one record at a time, then runs a batch over
   everything (`server/replay_test.py --all`, `results/server_replay.json`, five seeds; pairwise
   F1 against the true people, the batch run 81.91). Merging every customer a record links to -
   one record then bridges two people - gave 80.46; merging only at 0.9 or more ("strong", the
   default) 81.67, with 86.78 agreement with the batch run; never merging 81.15. The test suite
   runs the replay with floors on both.
8. **Joining on one link chains people.** A record joined the customer of its best link, so one
   strong link to one record of a customer - often a sparse one, a "joy santos" with no birth
   date - pulled it into a customer whose other records were other people. Now the record is
   scored against the customer's records (up to 25) and joins only if it matches at least half
   of them; otherwise the next customer, or a new one. With "strong" merging, real-time precision
   went from 86.60 to 89.98 for recall 75.69 to 74.80, F1 80.75 to 81.67 - better on four of
   five seeds (0.11 lower on one), and the gap to the batch run from 1.16 to 0.24. A two-record
   customer still joins on one of its two: requiring more than half lifted precision to 92.81
   but cut recall to 69.45 (F1 79.44). Also rejected in a trial: a mean-score rule and a veto on any clear non-match.
   About 18 ms a record either way.

### Erasure from exports

A warehouse export (Parquet or Iceberg) is not built; this is what one would have to handle.
For Iceberg exports, a delete is not enough: after deleting a person's rows, time travel to the
earlier snapshot still returned them, and after expiring snapshots the original data file - still
holding the rows - stayed on disk (`poc/storage_concurrency.py`). Erasing from an export means
deleting the rows, expiring the snapshots **and removing data files no longer referenced**; pyiceberg
0.12 does the first two, the service the third. Plain Parquet exports are simpler: rewrite them, or
keep only the latest.

### Memory and the Arrow-strings question

pandas 3 already stores text as Arrow strings: the loaded table is about 200 MB per million records,
and converting it explicitly saved nothing (`poc/arrow_strings.py`). `pyproject.toml` does not pin
pandas, so a user on pandas 2 gets Python-object strings and more memory; the service image should
pin pandas 3. The batch run's memory is in its working tables (blocking, features, model scores,
outputs) - see the report, "Larger files".

### The dashboard against Splink's charts and the MDM products

Against Splink's charts and dashboards (its gallery's fourteen; what each is for, and ours):

| Splink | Here |
| --- | --- |
| Waterfall chart (each comparison's share of a pair's match weight) | A waterfall in the review queue, on every link of a customer, and on sampled links: the forest's score decomposed along each tree's path (base rate plus each feature's share, which add up to the score; `GET /explain`) |
| Cluster studio (a cluster's network; sample clusters by size or structure) | A customer's records and links drawn as a network (score as width and colour, bridge links dashed, click a link for its waterfall); **Customers** samples the largest, those with the weakest link, the most bridges, the sparsest links, or at random |
| Comparison viewer (example pairs across the score range) | **Links**: a random sample of accepted links in any score band; the review queue holds the uncertain ones |
| Match weight histogram | Candidate pairs by score with the threshold (**Model & data**) |
| Accuracy charts, threshold selection | Estimated precision, recall and F1 against the threshold (cross-fitted, closure-aware: the run now saves the whole sweep) |
| Match weights, m and u parameters | Feature importance (a forest has no m and u; the waterfall is the per-pair view) |
| Parameter estimate comparisons | **Runs**: each run's threshold, estimated precision and recall, labels, and its model's feature importances beside the previous run's |
| Term-frequency adjustment | What agreeing on a name is worth: the rarity feature, ln(records / records with the name), for the commonest, a middling and the rarest names; contact weights (junk counts for nothing, shared for little) |
| Unlinkables | A sample of records each scored against an exact copy of itself: the share that cannot reach each threshold even then (1.8% of the demo at its threshold) |
| Completeness, profile columns | Completeness by source and field; per field the distinct values, the top value's share and the share of values on one record; the most common values (placeholders stand out) |
| Cumulative comparisons from blocking rules | Each blocking key's candidate pairs and how many no earlier key proposed (exact up to 50 million pairs; on the demo, email blocking adds 1 pair the other keys missed); blocks skipped as too large; records never compared |

Splink's charts are files a data scientist opens after a run; these are views in the running
service, next to the decisions they inform.

Against the stewardship features of MDM and matching products, from their own documentation
(Informatica MDM, Reltio, Semarchy xDM, Profisee, Tamr, Senzing, IBM Match 360, Ataccama ONE;
Informatica, IBM and Profisee from page excerpts and marketing pages where the manuals were not
reachable), the most common, and ours:

| Feature (products offering it) | Here |
| --- | --- |
| Potential-match queue, pair review that trains the model (all; TAM, IBM train) | Review; decisions train the next run (`server/learning_test.py`) |
| Manual merge of any two entities (7) | Merge with customer: previewed, applied now, kept by later runs |
| Unmerge / split a record (7) | Split out: the record becomes its own customer now; "different" decisions keep it apart later |
| Merge preview (INF, ATA, IBM) | Every merge, split and decision previewed before it is made |
| Side-by-side comparison with confidence (5+) | Review, Links, Compare |
| Attribute lineage; pin / override a golden value (4-5) | Lineage per golden field; Pin, which beats survivorship in every later run |
| Why matched; why not matched (SEN, REL, INF, ATA) | Waterfall; Compare says whether blocking would ever compare two records |
| Remembered not-a-match, with undo (REL, TAM, ATA, IBM) | Decisions persist; revoke from the Decisions tab |
| Task claiming (INF, REL, TAM, ATA) | Review pairs shown to a steward are held from others for 15 minutes |
| Approval / four-eyes with comments (REL, INF) | `CUSTMATCH_FOUR_EYES=on`; notes on every decision, split, merge and pin |
| Queue filters and bulk actions (REL, TAM, ATA) | Source, model's call and score filters; list mode with bulk decisions |
| Search; find possible matches for a typed-in person (SEN, REL) | Search; Find possible matches (`POST /possible`, saves nothing) |
| Relationship / graph view (REL, INF, IBM, SEM) | The customer's network of links; its household |
| History and audit (REL, INF, SEM) | The customer's run-by-run history and every steward action on its records |
| Steward activity (REL) | Per steward: decisions, overturn rate, approvals, revocations, splits, pins; decisions per day; CSV export |

Not built: priorities and due dates on tasks, notifications to stewards, editing a source record's
values in place (corrections belong at the source), saved searches.

### The proofs of concept

| Script | Shows |
| --- | --- |
| `poc/storage_concurrency.py` | DuckDB file locking; partial reads by glob against a manifest; concurrent Iceberg appends; Iceberg erasure leaving data files |
| `poc/realtime.py` | Online matching latency; candidate and feature equivalence with batch; consistency after arrivals; the duplicate-customer race and the one-writer fix |
| `poc/arrow_strings.py` | Table memory with object and Arrow strings; behaviour of string operations |

---

## 13. What is still open

Updated October 2026. Of the next steps this section first listed, the NCVR benchmark has since been
run on the Leipzig files up to all 5 million records, LLM labelling was tested (chapter 4), and
blocking became a research thread of its own (chapter 6, "Blocking, and what Splink, dedupe and Zingg
taught" and "Larger files"). What remains:

1. **Validate on a real customer file.** Every result here and in the guide is on public or
   generated data, and the generated files' errors were written by the same author as the fixes
   that handle them. One real file, with a few hundred labelled pairs, would test more than any
   further benchmark.
2. **Blocking at millions of records.** On all 5 million NCVR records the keys chosen on a
   200,000-person sample stopped working - blocks outgrow the size limit and true pairs are never
   compared - and clustered F1 fell from 95.6 to 84.5; splitting oversized blocks and more random
   labels won back 2.9 points (chapter 6, "Larger files"). Keys and limits that adapt to the file's
   size are the open problem.
3. **Real drift: NCVR from the raw snapshots.** The Leipzig benchmark has real names but synthetic
   errors in four fields. Pairing two of the State Board of Elections' snapshots by NCID would give
   real moves, name changes and typos - the contact-poor case where chapter 2 found a transformer
   worth 11 points. It is real personal data: not downloaded, pending a decision to.
4. **Test whether tight blocking plus closure beats wide blocking** (chapter 2's suggestion, from
   clustered recall exceeding the blocking ceiling), and whether chaining risk grows with records
   per customer (chapter 5's hypothesis, from two files that differ in many ways at once).
5. **LLM candidate selection** (ComEM, COLING 2025): choosing the match among a blocked set rather
   than judging pairs one at a time. Untested.
6. **Close the GPT-4 row, if the reproduction table needs it.** GPT-4o and GPT-4o-mini reproduce and
   Luna beats the published GPT-4 row, so this only completes the table. `gpt-4-0613` retires
   2026-10-23 and costs ~$21 for the five product sets; `llm_zeroshot_openrouter.py --model
   openai/gpt-4 --budget 25` runs it. Not run: it spends money for no new finding.
7. **Real-time matching at scale.** Built, and replayed against batch runs on the demo (chapter 12);
   a replay at millions of records is next.

For the service:

- **The compact index at ten million records:** its memory and rebuild time, and lookup time with
  blocks near `max_block`, need measuring before committing to a latency target.
- **Warehouse sync and export** are not built, and the format is open: plain Parquet (simple,
  easy to erase) or Iceberg (warehouses read it in place, but needs a catalog and the three-step
  erasure in chapter 12).
- **How far the online path should go:** scoring and joining only, with guards and re-cuts left to
  batch, is simplest.
- **Run retention:** how many previous runs to keep for rollback, against the copies erasure must
  reach.
