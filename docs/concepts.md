# Concepts

What custmatch does, and the ideas behind each step - for anyone new to record matching, or
new to custmatch. It explains; it does not measure. The numbers behind every choice are in the
[guide](guide.md) and the [report](report.md), and each section below says where.

## The problem

A business holds records of the same people in several places: a CRM, a billing system, web and
app sign-ups, a store's point of sale. The same customer appears many times, written
differently each time - "Bill Smith" and "William Smith", a phone with and without its country
code, a typo in the surname, a new address after a move. Some records hold only a first name and
an email. Other records look alike but belong to different people: a husband and wife sharing a
phone, a father and son with one name, two strangers called John Smith.

**Matching** (also called entity resolution, record linkage or deduplication) decides which
records are the same person. custmatch then groups people into **households** and writes one
**golden record** per customer: the best name, address, email and phone across their records.

## The pipeline at a glance

```
records ─► clean & normalise ─► profile contacts ─► blocking ─► compare pairs ─► random forest
                                                                                      │
golden records ◄─ households ◄─ customers ◄─ threshold chosen on whole customers ◄────┘
```

Each step is explained below, in that order.

## 1. Records, sources and the config

A **source** is one file or table: `crm.csv`, `billing.parquet`. A **record** is one row of a
source, identified by the source's name and its `record_id` (`crm:12345`). The config file
maps each source's columns onto custmatch's own fields - `first_name`, `last_name`,
`date_of_birth`, `email`, `phone`, `address` and so on - so files with different column names
can be matched together. Fields custmatch does not know can be compared too, as
**extra fields** (a loyalty number, a postcode, a town), each with a comparison type: `exact`,
`similarity` (fuzzy text) or `edit` (typos in codes and dates).

## 2. Cleaning and country profiles

Before anything is compared, values are put in one form: lower case, spaces trimmed, an address
split into house number, street and unit (`unit 4, 12 main st` and `4/12 main st` are the same).
A **country profile** (`"country": "AU"`, also US, NZ, GB, CA) adds the local rules:

- **Phones** parsed with the country's numbering plan, so `0412 345 678` and `+61 412 345 678`
  become one number. Without it they are two different numbers.
- **Dates** read day-first or month-first as the country writes them.
- **Emails** cleaned: Gmail's dots and `+tags` ignored, common domain typos fixed.
- **Postcodes** read off the end of an address.
- **Nicknames**: Bill is William, Peggy is Margaret. Each first name gets its **roots** - the
  full names it can be short for - and two first names are compatible when their roots meet.
- **Transliteration**: names written in Chinese characters or Arabic script are written in
  Latin letters, so 王伟 can meet "Wang Wei".

## 3. Contact profiling: personal, household and junk values

An email or phone that two records share is strong evidence they are one person - usually. Two
kinds of shared value break that rule, and custmatch looks for both before matching:

- **Junk values**: placeholders typed to get past a mandatory field - `test@test.com`,
  `noemail@noemail.com`, `0400 000 000`, `123 Main St`. Some are recognised by pattern; others by
  behaviour: a value carried by many records whose names and addresses agree on nothing is
  junk. Junk values are ignored, as if blank.
- **Household values**: a family email or a home phone, shared by people with one surname or one
  address. Agreeing on it means "same household", not "same person", so it counts for less.

Everything else is **personal**. Each value gets a class and a weight, and the weight - how much
an agreement on it is worth - falls as the value gets more common. Placeholder names and
addresses ("John Doe", "1 Test St") can be blanked too (`"placeholders": true`). See the guide,
"Households, fake contacts and placeholders".

## 4. Blocking: which pairs to compare

Comparing every record with every other is impossible at scale: a million records make half a
trillion pairs. **Blocking** compares only records that share a **blocking key** - a value, or a
combination of values, that two records of one person usually have in common. The pairs it
proposes are the **candidate pairs**. custmatch's default keys include:

- surname + the first three letters of the first name (`smith|wil`)
- surname + street; house number + street; first name + street
- email; phone (when not junk)
- a nickname root + birth date, from the country profile

and you can add keys of your own (`"extra_blocking"`), using **transforms**: `first1` (first
letter), `first3`, `year`, `soundex`.

**Soundex** is a 1918 phonetic code that gives names which sound alike the same key. It keeps
the first letter and turns the next consonants into digits by sound group - b, f, p, v are 1;
c, g, j, k, q, s, x, z are 2; d, t are 3; l is 4; m, n are 5; r is 6 - drops vowels, merges
repeats, and pads to four characters. Robert and Rupert are both R163; Smith and Smyth are both
S530. As a blocking key it lets a misspelt surname still meet the right one.

**Hubs.** A key shared by too many records - a common surname in a big city, a postcode - would
produce a huge block whose pairs are mostly strangers. Blocks over `"max_block"` records (60 by
default) are skipped. Blank keys (no address at all) are always skipped; a summary warning names
common values that were, so you can raise the limit if they are legitimate.

**Similarity blocking** (`"lsh_blocking"`) finds pairs no exact key would: it hashes the names'
letter pairs (MinHash, locality-sensitive hashing) so that names with typos in both records still
land in a shared bucket.

**The blocking ceiling.** A pair blocking never proposes can never be matched, whatever the
model does. The best result possible with a set of keys - every true candidate pair accepted -
is the ceiling, and on hard files it, not the model, is the limit. See the guide, "Blocking, and
what Splink, dedupe and Zingg taught" and "Dense files: why historical_50k scores lower".

## 5. Comparing a pair: features

For each candidate pair custmatch computes **features** - numbers describing how the two records
compare:

- **Name similarity** by **Jaro-Winkler**, a 0-to-1 score for how alike two strings are that
  forgives transposed letters and rewards a shared beginning (Jonathan / Jonathon: 0.95).
- **Exact agreements**: house number, unit, middle initial, date of birth, SSN.
- **Contact agreements**, with the weight from contact profiling: sharing a personal email counts
  for much more than sharing a household phone.
- **Rich features** (on by default): how rare an agreeing name is (two Zebedees are stronger
  evidence than two Smiths), first and last name swapped, matching initials, and dates graded -
  days apart, same year, day and month swapped, one typo - because a mistyped birth date is
  common and should not separate one person.
- **Edit distance** (Levenshtein): how many single-character changes turn one value into another,
  for codes and dates.
- **Missing values.** For dates, IDs and the rich features a blank is its own state (−1), not
  a disagreement. For names it is not: a blank surname against a filled one counts as
  disagreement, which is why a sign-up with only a first name and an email is the hardest case.

## 6. Labels

custmatch learns what a match looks like from **labelled pairs**: candidate pairs a person has
marked 1 (same person) or 0 (different people). `custmatch sample` writes pairs side by side to a
CSV for labelling. About 1,000 labels is the working target; at least 200 with both matches and
non-matches are required.

- **Random labels** are drawn at random from the candidate pairs. They represent the file
  honestly, so custmatch uses only these to judge its threshold (step 8). But when matches are
  rare, a random batch holds few of them.
- **Active learning** (`sample --active`) picks the pairs the current model is least sure of -
  those near the threshold - 100 at a time. These teach the model far more per label, especially
  on sparse records. Actively chosen pairs train the model but never judge the threshold,
  because they are deliberately unrepresentative. The recommended mix: 300 random, then active
  batches up to about 1,000.
- **LLM labelling** (`custmatch label`) has a language model label more pairs, only if it agrees
  with your own checked labels at least 98% of the time. It sends records to a third party, so it
  needs explicit opt-in.

Labels are the most important input: with few or wrong labels custmatch's precision becomes
unreliable, and `summary.json` warns when the labels look weak.

## 7. The random forest

The **model** turns a pair's features into a probability that the two records are one person.
custmatch uses a **random forest**: 300 decision trees, each trained on a random sample of the
labelled pairs and a random subset of features, and the forest's probability is the average of
the trees' votes. One tree learns rules like "same email and first names compatible → match";
averaging many varied trees gives smooth, robust probabilities and resists overfitting a few
hundred labels. Matches are rare, so the classes are **balanced**: a matching pair counts for
more in training.

Gradient boosting (hgb, CatBoost, LightGBM, XGBoost) and tabular foundation models (TabPFN,
TabICL) were measured against it and did not earn their place; see the guide, "Which
classifier".

**The match weight** (`"match_weight_feature": true`, optional) adds a classic
**Fellegi-Sunter** score as one more feature. For each field it learns, without labels, two
probabilities: **m**, how often two records of one person agree on it, and **u**, how often two
random records do. Agreement adds log₂(m/u) to the score; an agreement on a rare value adds more
(**term-frequency adjustment**). m is fitted by **expectation maximisation** (EM) over all the
candidate pairs, so the weight carries what half a million unlabelled pairs say. Fields people
change - address, phone, email, surname - count only when they agree. See the guide, "A match
weight of custmatch's own", under "Blocking, and what Splink, dedupe and Zingg taught".

## 8. From pairs to customers: the threshold and clustering

The model scores pairs; customers are groups. A pair scoring above the **threshold** is a
**link**, and linked records form customers by **connected components**: if A links to B and B
to C, A, B and C are one customer, even though A and C were never compared.

**Chaining** is the danger in that: a few borderline links can join hundreds of records -
whole families, or strangers - into one giant customer. A threshold that looks good pair by pair
can be badly wrong once links are joined up. This is the central lesson of the research behind
custmatch, and it shapes how the threshold is chosen:

- **Judged on whole customers.** Each candidate threshold is scored by **closure-aware F1**: a
  held-out labelled pair counts as matched only if its two records end up in the same customer
  after clustering, not merely if the pair scored above the line.
- **Cross-fitted**: the labels are split into 4 folds; each fold is scored by a model that never
  saw it, so every random label helps choose the threshold without being judged by a model
  trained on it.
- **An in-cluster precision check**: pairs sampled inside the customers each threshold produces -
  most never compared directly - are scored by the model, to catch chaining the labels cannot see.
- **Ties to the middle**: with few random matches, many thresholds score the same; custmatch
  takes the middle of those it cannot tell apart, not the strictest. See the guide, "How it
  decides".
- **`"min_precision"`** considers only thresholds whose estimated precision meets a target (0.97,
  say) and picks the best of those, for uses where a wrong merge costs more than a missed one
  (step 12). If none meets it, the most precise is used and `summary.json` warns.
- **`"max_cluster"`**: a customer larger than this is re-cut at stricter thresholds.

## 9. Rules that override the model

- **Steward overrides** (`"overrides"`): pairs a person has ruled `same` or `different` win over
  the model, and are kept across runs. `different` splits a customer at its weakest link.
- **Trusted IDs** (`"trusted_ids"`): records sharing a loyalty or customer number are one person.
- **One record per source** (`"unique_sources"`): for a source that holds each person once (a
  voter roll), a customer with two of its records is cut.
- **Twin guard** (`"twin_guard"`): same surname and birth date but clearly different first names
  (not nicknames) are kept apart - twins share everything else a model counts as evidence.

## 10. Households

After people are matched, **households** group customers who live together. Customers sharing a
standardised address are one household; streets are matched fuzzily within one house number (a
typo in "Jacaranda" does not split a family), and address households are joined when their
customers share a household-class contact and a surname. A customer with no address joins a
household only through such a shared contact. See the guide, "Households, fake contacts and
placeholders".

## 11. Golden records and survivorship

A **golden record** is one record per customer, built field by field from the customer's
records. **Survivorship** is the rule that picks each field's surviving value:

| Rule | Picks |
| --- | --- |
| `most_common` | the value most of the customer's records hold |
| `most_complete` | the fullest value (William over Bill, a full date over a year) |
| `most_recent` | the value from the newest record (needs record dates) |
| `first_seen` | the value from the earliest source in the config |
| `longest` | the longest value |
| `source_priority` / `{"prefer": [...], "then": ...}` | a trusted source's value first, then another rule |

The address survives as one unit - number, street and unit from the same record - so a golden
address never mixes two. No rule can recover a value none of the records holds.

## 12. Contacting people safely

Matching for analysis and matching for contact have different costs: a wrong merge that sends
one person's offer to someone else - often an ex-partner - is worse than a missed match.
`"min_precision"` trades recall for precision (step 8), and `"contact_confidence"` chooses a
customer's email and phone only among records joined by strong links, preferring personal
values over household ones. `contacts.csv` lists them. See the guide, "Contacting people safely".

## 13. Over time: new records, stable IDs, drift

- **`custmatch add`** matches new, changed or deleted records against a saved run without
  retraining, keeping existing customers.
- **Stable customer IDs**: a rerun with `--previous` carries customer IDs forward, so a customer
  keeps its ID while its records stay together; merges and splits are logged in `history.csv`.
- **Hysteresis** (`"stability_margin"`, 0.05 by default with `--previous`): a pair's previous
  decision stands unless its score moves by more than the margin, so records do not flip
  between two people as data arrives. See the guide, "Stable matches as records arrive".
- **Monitoring** (`custmatch monitor`): match rates, field fill, score distributions and the
  largest customer compared across runs, with alerts when they drift.
- **Record dates** (`"record_dates"`): when records are dated, evidence ages - an old address
  disagreeing with a new one is expected, and the newest details can win survivorship.

## 14. Cookies and device IDs

Web and app events carry an anonymous **cookie** or device ID, and sometimes an email or phone
when the visitor logs in. **Identity stitching** (`"identity_events"`) treats records that share
identifiers seen with one cookie as one person, with guards against shared devices (a family
laptop, a call-centre screen) that would otherwise join many people. See the guide, "Cookies and
device IDs".

## 15. Explaining and reviewing

- **`links.csv`** lists every link with its evidence (which fields agreed), weakest first.
- **`custmatch explain`** says why two records were, or were not, matched: the score, the
  threshold, the evidence, overrides, and whether blocking ever compared them.
- **`review.csv`** lists pairs just either side of the threshold (`"review_band"`), the ones a
  person should check first.

## 16. Privacy

- **`"hash_fields"`** replaces emails, phones or IDs with keyed hashes (HMAC-SHA256) after
  cleaning, so they are matched for equality but never stored in plain text.
- **`"minimal_outputs"`** keeps names and contacts out of the outputs.
- **`custmatch forget`** erases a person's records from a saved run, for erasure requests.

See the guide, "Privacy".

## 17. Measuring quality

- **Precision**: of the pairs custmatch put together, the share that are truly one person.
- **Recall**: of the pairs that are truly one person, the share custmatch put together.
- **F1**: the balance of the two (their harmonic mean).
- **Pairwise** scores judge each candidate pair alone; **clustered** scores judge the final
  customers, counting every pair of records inside them. Clustered F1 is what matters - it is
  where chaining shows - and the figure the docs quote.
- **The ceiling**: the clustered F1 a perfect model would reach given the blocking (step 4).

Every number in the docs is checked against `results/*.json` by the test suite.

## Glossary

| Term | Meaning |
| --- | --- |
| Active learning | Choosing the pairs to label that the model is least sure of |
| Blocking key | A value records must share to be compared |
| Candidate pair | A pair blocking proposes for comparison |
| Chaining | Borderline links joining many records into one customer |
| Closure-aware F1 | F1 counted after links are joined into customers |
| Connected components | Groups formed by following links: A–B and B–C make A, B, C one group |
| Cross-fitting | Scoring each part of the labels with a model trained on the other parts |
| EM | Expectation maximisation: fitting a model's probabilities without labels |
| Fellegi-Sunter | The classic probabilistic matching model, scoring fields by m and u probabilities |
| Golden record | One best record per customer |
| Hub | A block too large to compare, skipped |
| Hysteresis | Keeping a previous decision unless the evidence moves by a margin |
| Jaro-Winkler | A 0-1 string similarity that favours a shared beginning |
| Levenshtein | The number of single-character edits between two strings |
| LSH | Locality-sensitive hashing: similar values land in the same bucket |
| Random forest | Many varied decision trees whose votes are averaged |
| Soundex | A phonetic code for names: Robert and Rupert are both R163 |
| Survivorship | The rule picking each golden-record field |
| Term frequency | How common a value is; agreement on a rare one counts for more |
| Threshold | The score above which a pair is a link |
| Transliteration | Writing a name from another script in Latin letters |
