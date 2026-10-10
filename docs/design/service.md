# Design: custmatch as a self-hosted service

Status: a first slice is built in `server/` (the `custmatch-server` package): the database with
loads and source records, the batch worker, real-time matching with its lease and a compact index
(hashed blocking keys from the batch blocker's own key definition), and the API, smoke-tested on
SQLite and on Postgres (`server/smoke_test.py`, also run by the test suite) and scale-tested to a
million records (`server/scale_test.py`: matcher start 6 s and +0.46 GB, real-time match 24 ms
median, lookups 7 ms), with the steward dashboard, API keys, a scheduler (inbox loads, timed batch
runs, health checks and webhook alerts) and an operator guide (`server/README.md`). Stewards'
decisions also train the next run's model (`server/learning_test.py`: 80.0 -> 88.1 clustered F1 over
three review rounds, against 84.6 when they only override their own pairs). Not built: warehouse
sync and sign-in through an identity provider. The matching engine is
unchanged and stays a pip-installable library.

Revised 2026-10-05 after a critique: one database instead of DuckDB plus Postgres plus an S3
manifest; separate processes for the batch run and the API; a lease and a compact index for the
real-time matcher. "Why not DuckDB" below says what changed and why.

## Goal

One image a team runs in its own cloud account, next to its data:

- it runs custmatch's batch matching on a schedule, and answers "who is this?" in real time;
- stewards label pairs, review uncertain links and override decisions in a dashboard;
- a sync job pulls source records from the warehouse and makes results available to it.

Non-goals for a first version: multi-tenant hosting, distributed (Spark) matching, event collection
and marketing activation (a CDP's other jobs).

## Architecture: one image, one database

```
                    ┌──────────────────────── custmatch image ────────────────────────┐
 warehouse ──pull──►│ sync                                                           │
                    │   │                                                            │
                    │   ▼                                                            │
                    │ batch worker (the library) ──publish, one transaction──┐       │
                    │                                                        ▼       │
                    │                         ┌──────── the database ────────────┐   │
                    │ matcher (one writer,    │ runs catalog (which run is       │   │
                    │  lease, compact index) ◄┤   current), records, customers,  │   │
                    │   │ appends new records │   record → customer, links,      │   │
                    │   ▼                     │   golden records, history,       │   │
                    │ API ───── reads ───────►│   labels, overrides, review      │   │
                    │ dashboard ── reads/writes►  decisions, audit log           │   │
                    │                         └──────────────────────────────────┘   │
                    │ export (optional) ──► S3: Parquet / Iceberg ──► warehouse reads│
                    └────────────────────────────────────────────────────────────────┘
```

| Part | Choice | Why |
| --- | --- | --- |
| State | **One database: Postgres in production, SQLite for a trial** | The source records and their loads, the catalog, the current results, stewards' decisions and the matcher's lock all need shared, transactional, indexed state. One database does all of it |
| Bulk history and warehouse copy | **Optional export** to Parquet or Iceberg on S3 | For teams that want results in their lake, or history beyond the current run. Not needed to run the service |
| Engine | The `custmatch` library, unchanged | The batch run stays the source of truth |
| Processes | **Batch worker, matcher + API, dashboard**: separate processes (or containers) from one image | The batch run needs tens of GB at millions of records and would starve the API |

**Postgres or SQLite.** Postgres for production: many concurrent readers and writers, row-level
locking, advisory locks for the matcher's lease, managed everywhere (RDS, Cloud SQL, Azure). SQLite
on a persistent disk for a trial or one small team: no extra service, readers do not block in WAL
mode, writes take turns; it cannot serve several containers or heavy write traffic. The code targets
both through one database layer, so moving from trial to production is configuration.

**Size.** Ten million records with their customers, links and golden records is tens of GB - within
what a managed Postgres holds comfortably, with indexes on record key and customer.

### Why not DuckDB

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

## The schema

`server/custmatch_server/schema.py` describes it; versioned migrations (Alembic,
`custmatch_server/migrations`) create it.

| Table | Holds |
| --- | --- |
| `loads` | Every load of source records: source, origin (a file, a sync, `api:<day>`), full or incremental, when, and what it inserted, updated, deleted and left unchanged |
| `source_records` | The current version of every source record: its mapped fields only (a file's other columns are never stored), a content hash, the first and last load that touched it, and `deleted_at` - a full load marks missing records deleted, it does not remove them |
| `source_record_versions` | Every version, one row per load that changed the record: the history behind "what did this record look like at load N" |
| `runs` | The catalog: status, the newest load the run saw (`input_load_id`), where its files are (`artifact_uri`) |
| `current_run` | Exactly one row (a check constraint): the run readers see |
| `customers` | Per run: each customer's golden record (typed columns), household, size, and the run that first created it |
| `record_customer` | Per run: which customer each record is in, with confidence |
| `links` | Per run: the accepted links, with score, bridge flag and evidence |
| `customer_events` | Merges, splits and new customers, run by run |
| `realtime_records` | The API's matching decisions, in arrival order (`seq`); the record itself is a source record of that day's API load |
| `leases` | The real-time matcher's write lease |

On Postgres, `customers`, `record_customer` and `links` are partitioned by run: a publish fills the
run's partitions with `COPY`, and retiring a run detaches and drops them (a foreign key between
partitioned tables depends on every partition, so a referenced partition cannot be dropped in
place). A batch run reads its input from `source_records`, drops labels on records a later full load
deleted (and says how many), and keeps the current run and one before it. `server/sql/roles.sql`
sketches least-privilege roles for the API and the worker.

## The batch run

`custmatch run` over every live source record in the database (loaded from files, synced, or arrived
through the API), with labels and overrides read from the database. Customer IDs carry over from
the current run (`--previous`), with hysteresis.

**Publishing** is one transaction: load the run's results into new tables (or rows tagged with the
run), then point the catalog's "current run" at them and append its merges and splits to the history.
A database lock lets only one run publish at a time. Readers see the old run or the new one, never a
mix. Keep the previous run for rollback; drop older ones (see erasure).

**Memory:** on one machine with 128 GiB, ten million records ran in 37 to 57 minutes at about
34 GB; a real file whose blocks grow (the full NCVR benchmark: 5 million records, 69 million
candidate pairs) needed about 19 GB after the memory redesign - see the report, "Larger files". Size
the batch worker for the batch run; the API and dashboard need little.

## Real-time matching

`POST /match` with one record returns its customer, the score and the evidence; with `write=true`
the record is added. The matcher holds, in memory, the blocking index (key → records), the trained
forest and threshold from the current run, and file-wide name counts. For a new record it looks up
its keys, scores the candidates, and joins the customer it links to most strongly, or starts a new
one; a second customer it also links to is merged in only when that link scores 0.9 or more (item 7). It writes the record and its customer to the database, and the next
batch run includes it.

**Measured** (`poc/realtime.py`, the sparse Australian demo, 176 records arriving one at a time on
1,590): 21 ms median, 34 ms at the 95th percentile, 55 ms worst, on a laptop. `custmatch add` for one
record took 0.18 s and grows with the file - fine for batches, not for real time.

### What the design has to handle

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

## Erasure

`forget` removes a person everywhere in one audited operation: their records and derived rows in the
database (current and the retained previous run), the matcher's index, and any exports. Keep few
runs - each retained run is another copy to erase.

For Iceberg exports, a delete is not enough: after deleting a person's rows, time travel to the
earlier snapshot still returned them, and after expiring snapshots the original data file - still
holding the rows - stayed on disk (`poc/storage_concurrency.py`). Erasing from an export means
deleting the rows, expiring the snapshots **and removing data files no longer referenced**; pyiceberg
0.12 does the first two, the service the third. Plain Parquet exports are simpler: rewrite them, or
keep only the latest.

## Steward dashboard

Pages: label pairs (random and active batches, side by side), the review queue (`review.csv` as a
work list), a customer's records as a graph of scored links, overrides (`same` / `different`, kept
across runs), run history and drift (`custmatch monitor`). Streamlit is the quickest to build and can
also be hosted inside Snowflake or Databricks; a small web app served by the API is more polished.
Every decision goes to the database with who made it and when.

Built (a first version): `/dashboard`, one page served by the API process, calling the API with
the steward's key (kept in the browser tab only). **Review** walks the run's review band - pairs
near the threshold, most uncertain first, less those already decided - side by side with matching
fields highlighted; same / different / skip (keys S, D, K) post overrides. **Find a customer**
searches by record key, email, phone or name and shows the golden record, every record's fields
and the customer's history; ticking two records marks them different people. **Overview** shows
the run, the loads and recent decisions. Not yet: labels for retraining (decisions are overrides
only), bulk review, and sign-in through the customer's identity provider.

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

## Sync

**Pull:** source tables from Snowflake, Databricks SQL, BigQuery or Postgres, incrementally by an
updated-at column or change data capture, as the batch run's input. **Push:** copy the current run's
results from the database into warehouse tables, or write the optional Parquet/Iceberg export that
the warehouse reads in place.

## Memory and the Arrow-strings question

pandas 3 already stores text as Arrow strings: the loaded table is about 200 MB per million records,
and converting it explicitly saved nothing (`poc/arrow_strings.py`). `pyproject.toml` does not pin
pandas, so a user on pandas 2 gets Python-object strings and more memory; the service image should
pin pandas 3. The batch run's memory is in its working tables (blocking, features, model scores,
outputs) - see the report, "Larger files".

## Security

Built: API keys with roles (`read` lookups, `match` real-time matching, `steward` overrides,
`admin`), created and revoked from the command line (`custmatch-server key`), stored as SHA-256
hashes; every route but `/health` needs one, and an override records the key's name as its author.
`CUSTMATCH_AUTH=off` is for a local trial only. Still to build: OIDC from the customer's identity
provider for the dashboard and for people (keys suit services); encryption at
rest (the database's and, for exports, S3 with KMS) and in transit; least-privilege credentials for
the database, bucket and warehouse; an audit log of steward decisions and every `forget`;
`"hash_fields"` and `"minimal_outputs"` available to the service as to the CLI.

## Build order

1. **The image, the database and the batch worker:** scheduled runs, published to the database in one
   transaction, with lookups through a small API. Useful alone.
2. **The steward dashboard**, with labels and overrides in the database.
3. **Sync:** warehouse pull, and push or the optional S3 export.
4. **Real-time API:** read-only lookups first; writes after the lease, the compact index, the shared
   key definition and a replay test in CI (one-at-a-time against batch, agreement threshold).

Rough effort for one experienced engineer, an estimate rather than a measurement: 9 to 13 weeks for
all four at a first-production standard.

## Open questions

- **The compact index at ten million records:** its memory and rebuild time, and lookup time with
  blocks near `max_block`, need measuring before committing to a latency target.
- **Export format:** plain Parquet (simple, easy to erase) or Iceberg (warehouses read it in place,
  but needs a catalog and the three-step erasure above).
- **How far the online path should go:** scoring and joining only, with guards and re-cuts left to
  batch, is simplest.
- **Run retention:** how many previous runs to keep for rollback, against the copies erasure must
  reach.

## The proofs of concept

| Script | Shows |
| --- | --- |
| `poc/storage_concurrency.py` | DuckDB file locking; partial reads by glob against a manifest; concurrent Iceberg appends; Iceberg erasure leaving data files |
| `poc/realtime.py` | Online matching latency; candidate and feature equivalence with batch; consistency after arrivals; the duplicate-customer race and the one-writer fix |
| `poc/arrow_strings.py` | Table memory with object and Arrow strings; behaviour of string operations |
