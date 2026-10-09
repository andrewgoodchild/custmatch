# custmatch — matching your customer records

`custmatch` runs the customer-matching pipeline measured in [report.md](report.md) on your own files:
it finds which records are the same customer, groups customers into households, flags junk and
shared contact values, and writes one golden record per customer.

On a synthetic two-source customer file (generated for this project, so its errors are ones the
tool was designed around - see the report's caveats) it validates at **97.3 clustered F1 with
1,000 labelled pairs** (`scripts/custmatch_validate.py`), **98.6 when 700 of them are chosen by
active learning**, and households at 90.9 F1. On five benchmarks (four public, plus the
synthetic file), averaged over three label draws, the default configuration with 1,000 labels
beats Splink's unsupervised result (no labels) on four and is 0.3 behind on febrl3. A million
records take about 1.7 minutes on a laptop (94 s with `"blocking": "fixed"`), measured on 50
copies of a 20,000-record file - blocks grow less than in a real file of that size.

## Install

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e .
```

One opt-in model needs an extra: `uv pip install --python .venv/bin/python -e ".[catboost]"`
for `"matcher_model": "forest_catboost"` ("Which classifier" below).

custmatch ships no third-party data. The first run downloads the US nickname list
(carltonnorthern/nicknames, Apache 2.0; 78 KB, pinned and checksum-checked) into
`~/.cache/custmatch`, or the folder `CUSTMATCH_DATA` names. Offline, copy `nicknames.csv` there
yourself, or turn nicknames off with `"normalise": {"nicknames": false}`.

Config keys custmatch does not read (a typo such as `"twin_gaurd"`) are listed in
`summary.json`'s warnings with the nearest known key.

## 1. Describe your files

A JSON config names each source and maps its columns onto the pipeline's. Only `record_id`,
`first_name` and `last_name` are required; map whatever else you have.

```json
{
  "sources": [
    {"name": "crm", "path": "crm.csv",
     "columns": {"record_id": "id", "first_name": "fname", "last_name": "lname",
                 "date_of_birth": "dob", "address": "street_address",
                 "email": "email", "phone": "phone"}},
    {"name": "billing", "path": "billing.parquet",
     "columns": {"record_id": "acct", "first_name": "first", "last_name": "last",
                 "addr_number": "house_no", "addr_street": "street", "ssn": "ssn",
                 "email": "mail", "phone": "tel"}}
  ],
  "source_priority": ["crm", "billing"]
}
```

| Pipeline column | Notes |
| --- | --- |
| `record_id` | unique within its source; outputs name records `source:record_id` |
| `first_name`, `middle_initial`, `last_name` | middle name is cut to its initial |
| `date_of_birth`, `ssn` | compared exactly; leave out if you do not hold them |
| `address` or `addr_number` + `addr_street` + `addr_unit` | one string is split into house number, street and unit |
| `email`, `phone` | phone punctuation is stripped; junk values are detected, not trusted |
| `country` | optional: the record's country (code or name) when a file spans several - see "Country profiles" |

Only `record_id` and `first_name` need values: a blank surname, date of birth or address is
treated as unknown.

**Country profiles.** Say which countries your customers are in, and custmatch reads their
records the way those countries write them:

```json
  "country": "US"
  "country": ["AU", "NZ"]        (several: the first is the default, a `country` column decides per record)
```

| | Dates | Postcode read off addresses | National ID | Nicknames |
| --- | --- | --- | --- | --- |
| `US` | month first | ZIP (98101, 98101-1234) | SSN, checked | English list |
| `AU`, `NZ` | day first | 4 digits | none | English + Australian / British list |
| `GB` | day first | UK postcode (SW1A 2AA) | none | English + Australian / British list |
| `CA` | day first (`"date_order": "mdy"` to change) | Canadian postcode (K1M 1M4) | none | English list |
| any other ISO code | day first | none | none | English list |

Every country also gets its phone numbering plan (`phonenumbers` knows them all), email
cleaning, names across languages and in other scripts, and blocking keys for records with no
surname. **SSN, checked:** a number the US never issues (area 000 or 666, group 00, serial 0000)
or a well-known placeholder (123-45-6789, 078-05-1120, one digit repeated) is blanked rather
than trusted; ITINs (9xx) are kept. Other countries get no national identifier - Australia's
TFN, for one, may not lawfully be used to match customers. The Australian / British nickname
list (`custmatch/data/nicknames_au_uk.csv`, 90 pairs written for this project: Bec, Shazza,
Davo, Lachie, and the Greek- and Italian-Australian Con, Jim, Joe, Sam) adds forms the US list
lacks. To add a country, add a profile to `custmatch/countries.py`.

On the public benchmarks, whose records are already in one clean format, a profile changes
little - mean of three label draws, random / active labels (`scripts/matcher_bakeoff.py` (measured with the threshold rule before 0.1.0, which took the strictest of tied thresholds; not yet rerun)):

| Dataset | Profile | Without | With |
| --- | --- | --- | --- |
| synthetic | `US` | 97.54 / 98.79 | 97.49 / 98.82 |
| febrl3 | `AU` | 99.50 / 99.98 | 99.46 / 99.92 |
| febrl4 | `AU` | 99.83 / 99.96 | 99.84 / 99.97 |
| historical_50k | `GB` | 86.29 / 87.28 | 86.77 / 86.45 |

All within the spread between draws. Its value is on messy files - phones written several
ways, mixed date orders, nicknames, placeholders - as in "Sparse records" below.

In more detail, for files where names are partial and an email or mobile carries the match (see
"Sparse records: first name plus email or mobile" below), the country profile puts phones in one
international format (0412 345 678, +61 412 345 678 and 412345678 agree),
reads dates day-first outside the US, cleans emails (Gmail dots and +tags; a big mail
provider's name mistyped by one letter, gmial.com or hotmail.con - real domains such as ge.com
are left alone), matches nicknames (Mick, Mike -> Michael) and names across languages
(Giuseppe -> Joseph, Kostas -> Konstantinos), transliterates names written
in Chinese or Arabic script, reads the postcode off addresses, and adds blocking keys for
records with no surname.

CSV and Parquet both work. Paths are relative to the config. `source_priority` breaks ties in
the golden record (most common value first, then the higher-priority source).
`examples/synthetic/config.json` is a working example.

**Data that is not shaped like a customer file.** Add your own fields and blocking keys:

```json
  "extra_fields":   [{"name": "birth_place", "compare": "exact"},
                     {"name": "postcode", "compare": "similarity"},
                     {"name": "date_of_birth", "compare": "edit"}],
  "extra_blocking": [["last_name", "date_of_birth"], ["postcode"]],
  "max_block": 200
```

`compare` is `exact`, `similarity` (Jaro-Winkler, for names and places) or `edit` (normalised
edit distance, for dates and codes). Naming a standard column, as `date_of_birth` above, adds a
fuzzy comparison of it - worth it when typos are common: in Splink's `fake_1000` data 58% of
true matches differ in date of birth. Each extra field must also be mapped in `columns`.
`max_block` (default 60) is the size above which a block is skipped as a hub; raise it when a
large block is a legitimately common value such as a city, not a junk contact. A skipped block
whose records the model judges to be one entity is compared anyway ("How it decides").

**Three matcher options.**

- `"rich_features"` (on by default): nine more comparisons for names and dates that drift -
  how rare an agreeing name is, first and last name swapped, matching initials, and graded dates
  (days apart, same year, day and month swapped, a one-character typo). They lifted
  historical_50k from 82.1 to 87.0 clustered F1 and fake_1000 from 88.2 to 92.5, and cost at
  most 0.3 on the febrl sets. `"rich_features": false` turns them off.
- `"match_weight_feature": true` (opt-in): a Fellegi-Sunter match weight, fitted without labels
  on all the candidate pairs, as one more input for the forest (see "A match weight of
  custmatch's own" below). It helps most where labels are thin, but costs the web-sign-up
  scenario (a first name and an email only). It replaces the Splink feature, removed in 0.1.0.
- `"matcher_model": "forest_catboost"` (opt-in; `pip install "custmatch[catboost]"`): the
  forest's and CatBoost's match probabilities averaged. +0.41 clustered F1 on average over six
  datasets, never more than 0.03 behind on a dataset's mean; the gains are on the hard files -
  historical_50k +1.3, a sparse file +1.8 with random labels - for runs about 30% longer (on
  files of up to 50,000 records) and a 100 MB dependency. The
  service's score breakdown (the waterfall) is for the forest alone, so it is not shown with this
  model; feature importances are. The server image includes it only when built with
  `CUSTMATCH_EXTRAS=catboost` (server/README.md). See "Which classifier" below.

**Placeholder names and addresses.** `"placeholders": true` blanks values typed to get past a
mandatory field - "john doe", "test test", "unknown", "123 main st", "1 test st", house number 0 -
and any full name or address carried by many records that agree on nothing else. Only the
flagged part is blanked ("maria unknown" keeps "maria"), and `placeholders.csv` lists every
record touched. Phones in the reserved fictional range (xxx-555-0100 to 0199) are blanked with
them. Off by default (see "Households, fake contacts and placeholders" below).

**Suspect records.** `suspect_records.csv` lists records that look entered in bad faith or by a
bot, for a person to review; matching is not changed. Three reasons:

- *profanity in name / email*: a first name or surname that is, as a whole, a word on the
  LDNOOBW English list (CC BY 4.0, downloaded on first use, pinned and checksummed), or a
  whole word of the email's user part. A word that is a real name is never flagged: 36 of the
  list's 279 single words are the first name or surname of at least one of 5 million North
  Carolina voters - Hooker, Dick, Cumming, Felch, Negro, Bastardo - and are excluded. With that,
  no record was flagged in the voter files, nor, held out, in historical_50k, febrl3, fake_1000
  or the generated customer files (`scripts/suspect_research.py`). Whole fields and whole words
  only: "beaner-young", "na'shota", Scunthorpe and cocktail@ are not flagged.
- *disposable email*: a throwaway-mail domain (mailinator, guerrillamail, 10minutemail...).
- *random-looking email*: a part of the user name of 8 or more characters mixing letters and
  digits, alternating them (k7f2z9) or with under 15% vowels, that shares nothing with the
  record's names (`xk7fq2zr9p@`, not `jsmith84@`). A bot's random phone numbers cannot be told
  from real ones one at a time; a bot's default number is shared, and caught as junk.

It costs 2.4 seconds at a million records. A list that cannot be downloaded skips the
profanity check with a warning in `summary.json`. With `"hash_fields"`, the check runs on the
plain text before hashing. `"suspect_records": false` turns it off.

## 2. Label some pairs

The matcher learns from pairs labelled "same person" (1) or "different" (0). **Label at least
500**: on the synthetic customer file 500 labels gave 97.37 clustered F1 and 1,000 gave 97.28;
3,000 gave 97.80. Dense files want more (see below).

```bash
custmatch sample config.json --n 1000 --out to_label.csv
# fill the `label` column with 1 or 0 - the two records are shown side by side
```

**Better: let the forest choose.** Label 300 random pairs, then ask for the pairs the forest is
least sure about, 100 at a time, appending each batch to your labels:

```bash
custmatch sample config.json --n 300 --out labels.csv                   # label these
custmatch sample config.json --active labels.csv --n 100 --out next.csv  # label, append, repeat
```

With 1,000 labels in total this scored **98.61** clustered F1 against 97.28 for 1,000 random ones,
and it won on every one of three further label draws (98.85 / 98.81 / 98.90 against 97.58 /
97.74 / 97.78) - more than 3,000 random labels achieved (97.80). Stop at 500 and it does not
help yet (96.45 against 97.37). **On dense files it can hurt:** on historical_50k, with about ten
records per person, it scored 86.20 against 87.02 for random labels, and drawing half of each
batch at random (`--mix 0.5`) did not fix that (87.13 against 87.55, with the Splink feature on). Where one person has many
records, label randomly. Actively chosen pairs are marked `by = active`: `run` trains on
them but chooses its threshold only on the random ones, because a threshold judged on hard
pairs alone misjudges the clusters.

Or let an LLM label most of them. Hand-label a few hundred as a check, then:

```bash
custmatch label config.json --check to_label.csv --n 5000 --out labels.csv --max-cost 1.0 \
    --send-to-openrouter
```

**This sends customer records to a third party** (OpenRouter and TypeSafe): names, dates of
birth, emails, phones and addresses - never SSNs unless your config's `"llm_fields"` lists
them. Check you are allowed to share the data before using it; `label` refuses to run without
`--send-to-openrouter`. If a request fails, the pairs labelled so far are kept.

This first has Jev (TypeSafe's decision model, via OpenRouter; `OPENROUTER_API_KEY` in the
environment or `.env`) label your checked pairs. **It refuses to go on if Jev gets fewer than
98% right**, and warns if its precision is under 95%. The report found a forest trained on
99%-accurate LLM labels lost half a point, and one trained on 91%-accurate labels lost eleven.
In validation (before rich features), 2,000 Jev labels gated on 300 hand labels cost $0.06 and scored 95.85 clustered
F1 on all records, 97.34 on people outside the labelled pairs.

## 3. Run

```bash
custmatch run config.json --labels labels.csv --out results/
```

| Output | Contents |
| --- | --- |
| `clusters.csv` | `source, record_id, customer_id, household_id, confidence` for every record |
| `golden_records.csv` | one row per customer: the surviving value of each field |
| `shared_and_junk_contacts.csv` | emails and phones classified `junk` (never used as evidence) or `household` (shared by different customers) |
| `links.csv` | every accepted link: score, the evidence in words, and whether it is a bridge - weakest first |
| `suspect_records.csv` | records that look entered in bad faith or by a bot - profanity, a disposable or random-looking email - for review; matching ignores it |
| `summary.json` | counts, the chosen threshold, its cross-fitted quality, and warnings |
| `state/` | the records, trained forest and threshold, for `custmatch add` |

**Review `links.csv` from the top.** In one check on the synthetic file (not saved to
`results/`), the weakest 10% of links held most of the false merges (160 of 187), so review
there first. Ordering by bridges instead found 44: with about two records per customer most
links are bridges.

## Adding new records: `custmatch add`

```bash
custmatch add new_records.json --state results/ --out results_2/
```

Scores only the pairs that involve a new record, against the saved forest and threshold. A new
record joins the customer it links to, starts a new one, or - if it links two existing
customers - merges them, and `merges.csv` lists every such merge for review. Existing customer
ids never change except by a logged merge. With 10% of the synthetic file added this way,
clustered F1 was 96.82 against 97.13 for a full rerun, in 3.4 seconds instead of 5.2. Part of
that gap is the name-rarity feature: rarity is counted over the records present, so a forest
saved from a run over 90% of the file sees slightly shifted values (without rich features the
gap was 0.04). Contact profiles are recomputed as values spread, but past decisions are not
revisited: rerun `run` periodically.

New records are read with the saved run's settings (its `"country"` normalisation, extra fields
and name features), whatever the new config says beyond its sources, and placeholders are
blanked if the run blanked them. With `"max_cluster"`, a link that would grow a customer past it
is refused and listed in `refused_links.csv`. `add` does not re-cluster existing customers
(the `max_cluster` re-cut applies to `run` only). It loads the
saved model with pickle: only point `--state` at output folders you created (`SECURITY.md`).

## Running it over time

**Review queue.** Every run writes `review.csv`: the pairs whose score is within
`"review_band"` (default 0.1) of the threshold, most uncertain first, with the evidence. Fill in
`decision` with `same` or `different` and feed the rows back as overrides.

**Overrides and unmerge.** `"overrides": "overrides.csv"` names a file of `a, b, decision`
(record keys `source:record_id`; `same` or `different`). `run` and `add` both honour it: `same`
joins the two records whatever the model says; `different` keeps them apart even when other
records would chain them together - the customer is split by cutting the weakest link on the
strongest path between them, which is how you unmerge. `summary.json` counts what was applied.
It may be a list of files. An `add` config's own overrides file is kept with the state, so a
decision made with one batch holds for every later `add`.

**Trusted identifiers.** `"trusted_ids": ["loyalty_id"]` links records that share a value of
that column outright (a customer number, a verified account). A value on more than
`"trusted_max"` records (default 5) is ignored as a placeholder, and a `different` override
still wins.

**Stable IDs and history.** `custmatch run ... --previous results_last_week/` keeps customer IDs
where records overlap: a customer keeps the previous ID it holds most records of. Every run and
`add` writes `history.csv` - customers created, merged or split, records updated or deleted -
extending the previous run's. `--model results_last_week/` reuses that run's trained model and
threshold without labels, for scheduled reruns.

**Updates and deletes.** `custmatch add` treats a record whose key already exists as an update:
its old version is replaced and it is matched again, so a changed address can move it. `--delete
deleted.csv` (columns `source, record_id`) removes records; a customer that loses a record is
re-split on its saved links, so removing the record that joined two groups divides them again.

**Why, and why not.** `custmatch explain --state results/ crm:123 billing:456` says whether
blocking ever compared the two records (and which shared keys were skipped as oversized blocks),
the evidence and score against the threshold, any override, and whether they ended up together
directly or through a chain of other records.

**Which value survives.** Each customer's golden record takes one value per field from its
records. `"survivorship"` sets the rule - one name for every field, or per field with `default`
for the rest:

```json
  "survivorship": {"default": "most_complete", "email": "most_recent", "address": "most_recent",
                   "phone": {"prefer": ["app", "store"], "then": "most_recent"}}
```

| Rule | Picks |
| --- | --- |
| `most_complete` (the default) | The most common value; ties go to the source earliest in `"source_priority"`, then the longest |
| `most_common` | The most common value |
| `most_recent` | The value from the record with the latest `updated_at` (map that column); records without a date fall back to `most_complete` |
| `source_priority` | The value from the source earliest in `"source_priority"` |
| `{"prefer": [sources], "then": rule}` | The first listed source with a value, else the `then` rule (default `most_complete`) |
| `longest` | The longest value |
| `first_seen` | The first record's value, in file order |

`address` is one field for this: the house number, street and unit come together from one
record, never mixed. `"golden_fields"` chooses which fields get a golden value. A misspelt rule
or field stops the run with a message listing the valid ones. Blank values never survive.

**Record dates.** Map each record's date (last updated, or created) to `updated_at` and set
`"record_dates": true`. The matcher then sees how many years apart two records are, so it can
learn that evidence ages: a shared mobile years apart may be a reissued number, and a different
address or surname years later may be a move or a marriage. The same date drives
`most_recent` survivorship.

Measured on a dated build of the sparse Australian file (`scripts/record_dates_research.py`):
1,850 people move, 836 change surname and 1,459 mobiles are reissued to a stranger;
mean of three label draws, 1,000 labels each:

| Measure | Without dates | With `"record_dates"` |
| --- | --- | --- |
| Clustered F1, all records | 82.51 | 83.27 |
| Precision | 93.23 | 92.52 |
| Recall | 74.03 | 75.73 |
| One person's records across a move, kept together (%) | 69.73 | 71.05 |
| Across a surname change, kept together (%) | 62.89 | 63.16 |
| Recycled mobile: owner and stranger wrongly together (%) | 0.33 | 0.17 |

Dates lifted clustered F1 in all six runs - the three label draws above, and one draw on each
of three more dated builds (`--data-seeds`): by 0.5 to 1.2 points, 0.7 on average. Keeping people
together across a move improved in 5 of the six runs but by very different amounts (-0.1 to
+3.4 points), so which kind of change drives the gain is not settled. Reissued mobiles were
rare false merges either way (well under 1% of 4,070 owner-stranger pairs), too few to measure:
custmatch does not join two records on a phone alone when the names
disagree. `"record_dates"` is off by default because it changes the feature set, and a saved
model must match.

**Monitoring.** Every `run` and `add` writes `monitor.json`: the match rate (records in a
customer with others), overall and per source; customer sizes; how full each field is; and the
spread of match scores. `custmatch monitor` lines up outputs in time order and flags drift
between consecutive ones:

```bash
custmatch monitor results/2026-09 results/2026-10 results/2026-11 --out trend.csv --fail-on-drift
```

| Alert | When |
| --- | --- |
| Match rate | Overall or a source's rate moved by more than 5 points |
| Field fill | A field's fill rate moved by more than 10 points: a feed stopped sending a column, or a mapping broke |
| Scores | The score distribution shifted: population stability index above 0.2 |
| Largest customer | It more than doubled: check for chaining |
| Threshold | It changed: a retrained model, so expect IDs to move |

`--fail-on-drift` exits with code 3 when any alert fires, for a scheduler to stop on.

## Stable matches as records arrive

In some systems, as records arrive, a record keeps swapping between two people - usually two
partners - and back. The field calls this order dependence: the result depends on the order
records arrive in. The goal is what Senzing calls sequence neutrality (the same result whatever order records arrive
in), and Senzing holds a record that fits two people equally as "ambiguous" rather than choose.

`scripts/order_dependence.py` streams a slice of the sparse Australian file (1,200 households,
couples sharing surnames, addresses and family emails) into custmatch in 20 batches, and after
each batch compares every record's partners among the records already there. Mean of two
arrival orders:

| Method | Partner changes | Returns to earlier partners | Customer-ID changes | Final clustered F1 |
| --- | --- | --- | --- | --- |
| A full rerun after every batch, model retrained | 820 | 3.0 | 33,971 | 77.54 |
| Rerun with one fixed model | 382 | 2.5 | 39,878 | 77.54 |
| ... and customer IDs carried over (`--previous`) | 382 | 2.5 | 492 | 77.54 |
| ... and hysteresis 0.05 (the default with `--previous`) | 279 | 0.0 | 376 | 77.88 |
| ... and hysteresis 0.10 | 244 | 0.0 | 323 | 78.66 |
| `add` from the first model that labels allowed | 0 | 0.0 | 1,792 | 70.63 |
| `add` with the fixed model | 0 | 0.0 | 76 | 77.65 |

The "fixed model" was trained once on labels over the whole slice, including records that had
not arrived yet - more than a live system would have - and only two arrival orders were run.

- **Retraining causes about half of the partner changes.** A new model and threshold every run
  accounts for 53% of them (820 against 382 with one fixed model). Train deliberately (with new
  labels), then rerun with `--model` or match with `add`.
- **The rest is drift at the threshold:** name-rarity and shared-contact features shift as data
  arrives, nudging borderline pairs across. Hysteresis - keep the previous decision unless the
  score moves by more than a margin - removed about a quarter of them at 0.05 and over a third at
  0.10, with no loss of F1 in this run (77.88 and 78.66 against 77.54). An earlier run of the
  same experiment found 0.10 keeping old mistakes, so treat the size of the effect as uncertain:
  only two arrival orders were run. It is on by default (0.05) whenever `--previous` is given
  (`"stability_margin"` to change or switch off).
- **`add` with a good model never changes a record's partners** and scored level with a full
  rerun here (77.65 against 77.54): the steady state is `add` between occasional reruns.
- **The couple case.** In a second run, 162 records were given only a
  first initial, the couple's surname and their address, each belonging to one partner. Across
  every method they moved between partners 0 times: custmatch links record to record and
  holds a near-tie apart (with a full rerun, 143 of 162 stayed on their own, 18 joined their own
  person, 1 both partners and none the partner alone).
  Our explanation, not tested here: the swapping comes from assigning each record to its single
  best-matching customer and comparing it with that customer's combined profile, which shifts
  as either partner gains records; custmatch does neither. An ambiguity rule (hold a record between two people the model judged
  different) was tried: it cost 1 to 6 points without adding stability, and was removed.

## Cookies and device IDs

Marketing data - web and app events - carries an anonymous cookie or device ID on every event,
and an email or phone only when the visitor logs in or fills a form. Customer data platforms
(CDPs) stitch on this: a cookie seen with an identifier is that person's, so records holding
the identifiers it was seen with are one customer, and its anonymous history is theirs.

```json
  "identity_events": [{"path": "web_events.csv", "cookie": "anonymous_id",
                       "identifiers": {"email": "email", "phone": "mobile"},
                       "exclude": {"column": "channel", "values": ["call_centre"]},
                       "exclude_cookies": "staff_cookies.csv"}]
```

Event values are cleaned exactly as record values are, so they meet. Each run writes
`cookies.csv`: every cookie, the customer it was stitched to, or why not.

**The danger is over-merging** - "identity graph collapse" - where one identifier becomes a hub
that chains many people into one profile. CDPs guard against shared devices (Segment's
example is a store's shared iPad) with value limits and blocked values. custmatch has both,
and one more:

- **Value limit:** a cookie seen with more than `"cookie_max_identities"` (default 1) values of
  one identifier - two emails, two phones - is a shared device and stitches nothing.
- **Blocked traffic:** `exclude` drops events by a column (a call-centre channel) and
  `exclude_cookies` drops known internal cookies. Values profiled as a household's shared
  contact or as junk are never used, and a cookie reaching more than `"cookie_max_records"`
  (default 10) records is ignored.
- **Name check:** a call-centre agent working in their own browser for customers - one
  customer's email, the next customer's phone - passes any per-identifier limit. A cookie
  therefore stitches only when every record it reaches has a compatible first name (the same,
  a nickname, a typo, an initial); otherwise it is reported as `conflicting_names`.
  `"cookie_name_check": false` turns it off. With first names hashed only equal names and
  shared nickname roots count, so it stitches less.
- `exclude_cookies` is a CSV whose first column lists the cookies, under a header row.

Stitched links join records whatever the model says, like trusted IDs; a steward's
`different` still wins.

Measured on the sparse Australian file with generated events (`scripts/cookie_research.py`):
14,544 cookies - each person on one or two devices, logging in with an email or mobile
from their own records - plus 466 family laptops two people log into, 10 call-centre
agents who each served 40 customers and 100 who each served two (one by email, one by
phone). Mean of three label draws, 300 random + 700 active labels, on one generated set of
events - so the spread shows label noise, not how much another population would differ:

| Setting | Clustered F1 | Precision | Recall | Largest customer |
| --- | --- | --- | --- | --- |
| No cookies | 81.49 | 91.31 | 72.55 | 22 |
| Cookies, both guards (the default) | 83.87 | 90.83 | 76.96 | 23 |
| Cookies, no name check | 79.88 | 81.68 | 78.21 | 24 |
| Cookies, no protection | 6.98 | 3.65 | 79.89 | 714 |

- Stitching lifted clustered F1 by 2.2 to 3.0 points on every draw, almost all recall.
- The guards are what make it safe. The value limit stopped 961 cookies and the name check
  926. Without the name check, the light agents and cross-identifier shared laptops
  cost about 9 points of precision and left it below no cookies at all; with no protection the
  heavy agents collapsed hundreds of people into one customer.
- The value limit also refuses a person's own cookie when they use two emails; that is the
  price of the default 1. Raise it if your customers commonly do and your traffic is clean.

## Deterministic CDP matching vs custmatch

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

### Reassessed for marketing: wrong-person contacts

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

### Couples who separate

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

## Contacting people safely

Matching for analysis and matching for contact are different jobs. A merge that is right four
times in five is useful for counting customers; for sending an email, a wrong one reaches the
wrong person. Two settings, and a warning, are for the second job:

- **`"min_precision": 0.97`** picks the most complete threshold whose estimated precision
  (from your labels, checked inside clusters) is at least 97%, instead of the one with the best
  F1. If no threshold reaches it, the most precise one is used and `summary.json` warns. The
  estimate is only as good as the labels behind it. On the CDP scenarios a target of 0.97 gave
  about 98% precision and kept 47 to 58% recall, with a tenth or less of the wrong-person
  emails of a precision-tuned CDP - which found about 6 to 10 points more ("Reassessed for
  marketing"). A lower target keeps more.
- **`"contact_confidence": 0.95`** makes the contact details safe even where a customer is
  joined by weaker links. Emails and phones are chosen only among records joined by links at or
  above that score - a record's own, and records certainly the same person. `contacts.csv` gives
  each record the email and phone to use when acting on it, and the golden record takes its
  contact details from the customer's largest certain group. Matching itself is unchanged: a
  weaker link still joins records into one customer for counting and analysis; it just never
  decides whose inbox is used. Steward `same` decisions, trusted IDs and stitched cookies count
  as certain.
- **A warning when the labels are weak.** custmatch's precision depends on its labels: with 300
  random labels and no actively chosen ones, it was less precise than well-configured
  exact-identifier matching. `summary.json` now warns when every label was drawn at random, and
  when fewer than 30 of the random labels are matches - too few to judge the threshold on.

## Scenarios: a scorecard of hard cases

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
| One record has only a first name and email (a web sign-up) | same | 83% | 83% | 100% | 100% |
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
| **Clustered F1 on the background records** | | **98.12** | **97.92** | **99.39** | **99.19** |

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
  passed 83% of repeats here (60% to 100% by draw), and every repeat with active learning. In
  earlier runs, made while a Wikidata name list (since removed) was on, random labels missed it
  in up to 90% of repeats and active learning (`custmatch sample --active`) fixed it every time;
  the list made no measurable difference elsewhere, so read this as a fragile case either way.
  Active learning lifted the background F1 to 99.39. An option scoring blanks as unknown made it
  worse (0%) - a blank value the labels never showed is no better understood as "unknown" - and
  was removed in 0.1.0.
- Building the file found two gaps, now fixed: accented names (Ándréw) missed their nickname
  roots, and the first build, with no mistyped birth dates among the ordinary records, taught
  the model that any birth-date difference means two people (day-and-month swaps then passed
  10%). Real files have such errors, and labels that include them teach the model to forgive them.

## A public benchmark: North Carolina voters (NCVR)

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

## Privacy

custmatch is for one organisation matching its own customers. It runs where the data already
lives, and it is that organisation's own copy of the data it reads. What it offers is
pseudonymised matching inside that organisation, not privacy-preserving linkage between
organisations (below).

**What `"hash_fields"` protects.** `"hash_fields": ["email", "phone", "ssn"]` replaces those
values with keyed hashes (HMAC-SHA256) as they are read. From then on they exist only as hashes:
in matching, in `state/`, and in every output, including the derived columns (an email's user
part; a hashed first name's nickname roots, each root hashed on its own). The key comes from the
environment variable `CUSTMATCH_SALT` (or the one `"hash_salt_env"` names), never from the
config; use the same key for runs you compare. Recognisably fake values (test@test.com,
0400 000 000) are dropped before hashing, since once hashed they could not be told apart.

**What it does not protect.**

- A hashed field is compared for exact equality only. That suits emails, phones and ID
  numbers; hash names or birth dates and typos, nicknames and swapped days stop matching (the
  nickname list still works, through hashed roots).
- Fields you do not list stay in plain text: usually names, birth dates and addresses, and
  whatever is derived from them (a postcode taken from an address).
- Whoever runs custmatch holds the key and the plain text it was given. Hashing guards
  against the outputs and saved state leaking; it does not hide the data from the operator. A
  key that leaks makes hashed emails and phones guessable by trying likely values.

**Other controls.**

- `"minimal_outputs": true` skips the files that repeat personal data: `golden_records.csv`,
  `shared_and_junk_contacts.csv`, `placeholders.csv`, `suspect_records.csv`, and identifier values
  in `cookies.csv`.
- `custmatch forget erase.csv --state results/ --out results2/` handles an erasure request: the
  records are removed from the customers, the links and the saved state, and the deletion is
  logged by record key only. Delete older output folders yourself.
- `custmatch label` is the only command that sends data anywhere (see "Label some pairs").
- `state/` holds the records; only point `custmatch add` at folders you created (`SECURITY.md`).

**Linking between organisations.** When two organisations must match records without either
seeing the other's - hospitals and registries, agencies, research linkage - that is
privacy-preserving record linkage (PPRL), and custmatch does not do it. The standard technique
encodes names, dates and addresses into Bloom filters that still allow fuzzy comparison;
unhardened encodings have been broken by frequency attacks, so the encoding needs care. Use a
tool built for it, such as CSIRO Data61's open-source anonlink (`clkhash` to encode, `anonlink`
to match). For exact matching between companies on hashed emails and phones, as data clean
rooms do, both sides can hash with an agreed key exactly as `"hash_fields"` does.

## How it decides

- **Contact profiling**: a value carried by many unrelated records (`test@test.com`,
  `1111111111`) is junk and never links anyone; one shared by different first names at one
  address is a household contact and counts for little. "Unrelated" is read from the records'
  surnames and addresses, and also from their *other* contact: people reuse the same made-up
  mobile (867-5309) and it collects their real emails, or the same made-up email and it collects
  their mobiles. An email on 8 or more records with mostly different mobiles - or a mobile with
  mostly different emails - and no shared surname or address is junk. This catches the fakes
  typed on sign-ups with no name, where names cannot disagree (the scenario "Nameless sign-ups
  ... all typing one made-up mobile" below). Only values no one can own are junk on sight
  (0000000000, the 555 area code, the regulators' fictional ranges, test@ addresses). Numbers
  that merely look made up - runs (0411 111111, ...2345678), repeated pairs and triples
  (0412 121212), 867-5309 - are also sold as "gold" numbers, so they need confirming: junk only
  when 3 or more records carry one and they are different people (different names, or with no
  names, different other contacts) not at one address. One buyer's records share her name.
- **Blocking**: records are compared only when they share a name, street, address or trusted
  contact key; oversized blocks are skipped - unless they are one big entity. After training,
  the model scores 50 sampled pairs from each skipped block; a block whose pairs are mostly
  matches (an organisation with hundreds of records, all agreeing) is compared in full, up to
  a budget of a million pairs or the candidate count. Junk (`a@a.com`: people agreeing on
  nothing else) and many people (an apartment building) score as non-matches and stay skipped.
  `blocking_report.json` lists every block checked. On six person benchmarks it kept none and
  changed nothing; on dedupe's patent applicants it lifted clustered F1 from 6.93 to 75.88.
  `"check_large_blocks": false` turns it off.
- **Matcher**: a random forest over name, address, date-of-birth, SSN and rarity-weighted
  contact agreement.
- **Threshold**: chosen **after clustering**. Recall is the share of labelled matches whose two
  records land in the same customer, cross-fitted over 4 folds. Precision comes from the
  clusters themselves: record pairs are sampled *inside* each candidate threshold's customers
  and scored by the forest. Labelled pairs cannot supply it: they are drawn from blocking
  candidates, so they never see the false pairs that chaining creates between records that
  were never compared. On historical_50k that blind spot hid a 242-record false customer behind
  a 91.9 labelled-pair F1; the in-cluster check moved the choice from 0.85 to 0.9 and clustered
  F1 from 70.3 to 82.1. Thresholds the labels cannot tell apart - within half a held-out random
  match's worth of the best estimate - count as tied, and the middle one is chosen (below).
- **Households**: after matching, contacts are profiled again over *customers* - a value is a
  household contact only if different customers share it - and each customer goes to its most
  common standardised address (suffixes, directions and unit designators normalised, streets
  matched fuzzily within the same house number, a missing unit filled from the only unit seen
  there). Households whose customers share a household contact and a surname are merged, never
  above 7 customers. A customer with no address falls back to its household contact.

**Choosing among thresholds the labels cannot tell apart.** Only the randomly drawn labels judge
the threshold (actively chosen ones are deliberately hard and would bias it). When they hold few
matches, the recall estimate is flat across a wide range of thresholds while the precision
estimate keeps creeping up, so "the best estimate, ties to the stricter" drifted to the strict
end and lost real recall: on 200,000 NCVR voters with 8 random matches it chose 0.85 -
85.4 clustered F1 - where 0.6 gave 95.6. Since 0.1.0 every threshold within half a match's
worth of recall of the best (50 / random matches, in F1 points) counts as tied, and the middle of
them is chosen; `"threshold_rule": "strictest"` restores the old rule. `scripts/threshold_capture.py`
recorded custmatch's estimates and the truth at every threshold, and `scripts/threshold_rules.py`
scored rules against the best threshold in hindsight:

| Cases | Rule | Mean F1 lost | Worst case | Better / worse than before |
| --- | --- | --- | --- | --- |
| 15 development cases (NCVR, Australian, synthetic), used to choose the rule | before: strictest of ties | 0.84 | 10.20 | |
| | middle of near-ties | 0.14 | 1.07 | 6 / 5 |
| 24 held-out public benchmark cases (febrl3, febrl4, fake_1000, historical_50k) | before: strictest of ties | 0.60 | 4.67 | |
| | middle of near-ties | 0.27 | 1.75 | 11 / 1 |

Taking the least strict of the near-ties instead was worse than either. The rule cannot conjure
information the labels lack: with few random matches, label more random pairs - `summary.json`
warns below 30.

## Read the warnings

- **A large `largest_customer`** (over about 20 records): look at that cluster. It usually
  means one bad link is chaining different people together.
- **Fewer than 500 labels**: below 500 was not measured. Single draws at 500, 1,000 and 3,000
  labels scored 97.37, 97.28 and 97.80 on the synthetic file - within the spread between draws -
  and sparse files needed active learning far more than more random labels.
- **Jev precision under 95%**: its false "same person" labels teach the forest to merge.

## Removed in 0.1.0

Five options were removed because measurement showed they did not earn their place. Configs that
still name them get a warning in `summary.json`; the research behind them stays in the report.

- **The Ditto transformer stage** (`--ditto`, `"ditto_model"`): a fine-tuned RoBERTa (or
  ModernBERT) model judging the pairs the forest could not rule out. On customer-style records
  it declined every time (forest 98.64 against Ditto 97.65 with 1,000 labels). It helped only on
  the dense historical_50k with 12,000 labels (89.43 against the forest's 88.59; 90.02 with
  ModernBERT), at 90 minutes or more and a large install. [report.md](report.md) section 7 has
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

## Blocking, and what Splink, dedupe and Zingg taught

The leading open-source matchers (GUIDE comparison below) each do something custmatch's first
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

## Dense files: why historical_50k scores lower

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

## Households, fake contacts and placeholders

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

## Sparse records: first name plus email or mobile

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

## Which classifier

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

## Compared with other open-source tools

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
