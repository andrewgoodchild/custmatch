# custmatch

Find the records that are the same customer - across your CRM, billing and web sign-ups -
group them into households, and write one golden record per customer.

**Built for messy customer data.** General-purpose matchers compare fields one at a time and
take an agreeing email or phone at face value. Customer data breaks that: the same email is a
family's, a phone was typed in by a call centre, "noemail@noemail.com" is on a hundred records.
custmatch is built around those problems:

- **Junk and shared contacts are recognised, not trusted.** Placeholder values (test@test.com,
  0400 000 000, noemail@noemail.com) are ignored, and an email or phone shared by a household is
  weighed as household evidence, not proof of one person.
- **Households, not just people.** Spouses, parents and children, flatmates sharing an address
  and a phone are kept as separate customers in one household.
- **Names and formats as customers write them.** Nicknames, typos, swapped names, accents, other
  scripts; phones, dates, emails and postcodes cleaned by country profile (US, AU, NZ, GB, CA).
- **No chaining.** The match threshold is chosen on whole customers, not pairs, so one bad link
  cannot snowball into a giant customer.

It learns from a few hundred labelled pairs (active learning picks the useful ones), explains
every link it makes, and keeps customer IDs stable as new records arrive. Every choice in it
was measured; the research is in this repo.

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
other unless custmatch's `max_block` is raised as its warning advises (docs/guide.md "Compared with other
open-source tools"). The Australian rows are three
independently generated populations, against a CDP tuned on the truth - generous to it
(docs/guide.md "Reassessed for marketing"). Three conditions:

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
around - see the report's caveats. On five benchmarks (four public, plus that synthetic file),
averaged over three label draws, it beats Splink's unsupervised result on four and is 0.3 behind
on febrl3 (measured before 0.1.0's threshold rule). A million records take about 1.7 minutes on a laptop (94 s with `"blocking":
"fixed"`), and ten million 37 to 57 minutes and 34 GB on a 16-core cloud machine - measured
on copies of a 20,000-record file, so blocks grew less than they would in a real file of that size.

## Quick start

```bash
pip install custmatch                 # Python 3.10+ (or from a clone: pip install -e .)
# try it on the bundled demo (1,766 synthetic records, 600 pairs already labelled):
custmatch run examples/demo/config.json --labels examples/demo/labels.csv --out demo_out/

# on your own files: map the columns in a config, label pairs 1 or 0, run
custmatch sample config.json --n 300 --out to_label.csv
custmatch sample config.json --active to_label.csv --n 100 --out more.csv   # the most useful pairs next
custmatch run config.json --labels labels.csv --out results/
```

All example data is synthetic (`examples/README.md`). `config.json` maps your files' columns onto the pipeline's; `examples/demo/config.json` is a
small working example (`examples/synthetic` and `examples/au` need the full generated files -
see docs/reproducing.md). No SSN, or only a first name plus an email or mobile? Add `"country": "AU"`
(or your country's code) and label with `sample --active`: on a sparse Australian test file -
generated here, so its errors are ones the fixes were written for - that took clustered F1 from
54.9 to 81.7 (`examples/au/config.json`, docs/guide.md "Sparse records"). The run writes `clusters.csv` (customer and household per record),
`golden_records.csv`, `links.csv` (every link with its evidence, weakest first) and a
`summary.json` with warnings.

## The service: custmatch-server

The library runs a batch over files. **custmatch-server** runs it as a self-hosted service next to
your data - one Docker image, one database (Postgres, or SQLite for a trial):

- **Source records and their loads** kept in the database, every version of every record;
  files dropped in an inbox loaded and the batch run on a schedule, with health checks and
  alerts.
- **Real-time matching and lookups** over HTTP (`POST /match`, `GET /records/...`), consistent
  with the batch run, which reconciles every real-time decision.
- **A steward dashboard**: the review queue with a breakdown of every score, customers as a
  network of links, merge and split with previews, pinned golden-record values, decisions that
  train the next run, approval by a second steward, the model's accuracy and the data's quality
  - every chart with an explanation of how it is calculated and what good looks like.
- API keys with roles, an audit log of every steward action.

```bash
docker compose -f server/docker-compose.yml up -d --build db api   # then see server/README.md
```

![The review queue: two records side by side, and why the model scored them 60%](https://raw.githubusercontent.com/andrewgoodchild/custmatch/main/docs/images/dashboard-review.png)

[server/README.md](https://github.com/andrewgoodchild/custmatch/blob/main/server/README.md) is the operator guide;
[docs/design/service.md](https://github.com/andrewgoodchild/custmatch/blob/main/docs/design/service.md) the design and its measurements.

## Features

**Key:** ✅ done and measured · ◐ opt-in · ❌ not built yet.
[guide.md](https://github.com/andrewgoodchild/custmatch/blob/main/docs/guide.md) and [report.md](https://github.com/andrewgoodchild/custmatch/blob/main/docs/report.md) hold the numbers.

### Matching

| Feature | Status | Notes |
| --- | --- | --- |
| Learns from your labelled pairs; the threshold is chosen on whole customers, which stops chaining | ✅ | The project's central finding |
| Active learning and LLM-assisted labelling | ✅ | Active learning is essential on sparse data; the LLM sends data to a third party, so it needs explicit opt-in |
| Country profiles: US, AU, NZ, GB, CA, several per file | ✅ | Phones, dates, emails, postcodes, SSN checks, nicknames |
| Name variation: nicknames, typos, swapped names, accents, Chinese and Arabic script | ✅ | |
| Junk and placeholder contacts ignored (test@test.com, 0400 000 000) | ✅ | Placeholder names and addresses are opt-in |
| Sparse records: a first name and an email or mobile | ✅ | 54.9 to 81.7 clustered F1 on the sparse Australian file |
| Households: couples, families, shared phones and emails | ✅ | 90.9 household F1 on the US synthetic file |
| Twins kept apart | ◐ | `"twin_guard"` |
| Safe contact details: a precision target, and contacts taken only through certain links | ◐ | `"min_precision"`, `"contact_confidence"`, `contacts.csv` |
| One record per person in a duplicate-free source (a voter roll, a loyalty scheme) | ◐ | `"unique_sources"`; +2.4 precision on 200,000 NCVR voters (one draw) |
| Trusted IDs: same loyalty or customer number, same person | ✅ | `"trusted_ids"` |
| Record dates: moves, name changes, reissued mobiles | ◐ | `"record_dates"`; +1.0 F1 on a dated test file |
| Cookie and device-ID stitching, with shared-device and call-centre guards | ✅ | `"identity_events"`; +2.5 F1 on generated events |
| Address verification against official files (G-NAF, USPS) | ❌ | Needs licensed reference data |
| Business (B2B) matching | ❌ | People and households only |

### Golden records

| Feature | Status | Notes |
| --- | --- | --- |
| A golden record per customer, with survivorship rules per field | ✅ | Most recent, most common, preferred sources with a fallback |

### Operating over time

| Feature | Status | Notes |
| --- | --- | --- |
| New, updated and deleted records without a full rerun | ✅ | `custmatch add`, `--delete` |
| Stable customer IDs with a history of merges and splits | ✅ | Records stop swapping between people as data arrives |
| Review queue for uncertain pairs | ✅ | `review.csv` |
| Steward overrides and unmerge, kept across runs | ✅ | `"overrides"` |
| Monitoring: match rates and drift across runs | ✅ | `custmatch monitor` |
| Real-time matching and lookup | ✅ | custmatch-server: `POST /match`, `GET /records/...` |
| Steward dashboard, scheduled runs, health checks and alerts | ✅ | custmatch-server; see [server/README.md](https://github.com/andrewgoodchild/custmatch/blob/main/server/README.md) |

### Trust and privacy

| Feature | Status | Notes |
| --- | --- | --- |
| Why two records were, or were not, matched | ✅ | `links.csv`, `custmatch explain` |
| Matching on hashed emails, phones and IDs | ✅ | `"hash_fields"` |
| Personal data kept out of outputs | ✅ | `"minimal_outputs"` |
| Erasure requests | ✅ | `custmatch forget` |

## Documentation

| | |
| --- | --- |
| [docs/concepts.md](https://github.com/andrewgoodchild/custmatch/blob/main/docs/concepts.md) | The ideas behind each step, for newcomers: blocking, Soundex, features, labels and active learning, the random forest, thresholds and chaining, households, survivorship, and a glossary |
| [docs/guide.md](https://github.com/andrewgoodchild/custmatch/blob/main/docs/guide.md) | Using the tool: config, labelling (by hand, active learning or an LLM), outputs, `custmatch add`, every option and what it measured, comparison with Splink, Zingg, dedupe and others |
| [docs/report.md](https://github.com/andrewgoodchild/custmatch/blob/main/docs/report.md) | The research: what works for entity resolution on person and customer records, what reproduced from the literature, then every experiment with method details and caveats |
| [docs/pain-points.md](https://github.com/andrewgoodchild/custmatch/blob/main/docs/pain-points.md) | The usual problems in customer-matching projects, what custmatch does about each, and the evidence |
| [docs/reproducing.md](https://github.com/andrewgoodchild/custmatch/blob/main/docs/reproducing.md) | Rebuilding the datasets, rerunning every experiment, the test suite, and reproduction traps |
| [server/README.md](https://github.com/andrewgoodchild/custmatch/blob/main/server/README.md) | Running custmatch-server: start it, load data, keys, schedules, the dashboard, monitoring, backup, upgrades |
| [docs/design/service.md](https://github.com/andrewgoodchild/custmatch/blob/main/docs/design/service.md) | The service's design: one database, real-time matching, the schema, the steward tools, and what each was measured at |

## Tests

```bash
pip install -e '.[test]' && pytest tests/
pip install -e ./server httpx              # the service's tests too
```

The suite includes a check that every number quoted in the docs still matches `results/*.json`.

## License

[Apache 2.0](https://github.com/andrewgoodchild/custmatch/blob/main/LICENSE).
