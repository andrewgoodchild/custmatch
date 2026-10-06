# Security and privacy

## Customer data

custmatch runs locally and sends no customer data anywhere, with one exception: **`custmatch label`
sends customer records to OpenRouter and TypeSafe's Jev model** to label pairs. It sends names,
dates of birth, emails, phones and addresses - never SSNs unless your config's `"llm_fields"`
lists them - and refuses to run without `--send-to-openrouter`. Only use it with data you are
allowed to share with a third party.

The first run makes one network request that carries no customer data: it downloads the US
nickname list (carltonnorthern/nicknames, pinned to a commit and checked against its SHA-256)
into `~/.cache/custmatch`. To avoid it, put the file there yourself (`docs/guide.md`, Install).

The outputs (`clusters.csv`, `golden_records.csv`, `links.csv`, `contacts.csv`, `review.csv`,
`state/`) contain your records. Treat an output folder with the same care as the input files.
`"hash_fields"` and `"minimal_outputs"` reduce what they hold (docs/guide.md, Privacy).

## Loading saved state

Three commands load the model saved in an output's `state/` folder with Python's pickle, which
can run arbitrary code: `custmatch add --state`, `custmatch run --model` and `custmatch explain
--state`. **Only point them at folders you created**, never at one you received from someone else.

## custmatch-server

The service stores your source records, their history and the matching results in its
database, and its data directory holds each run's files (including the pickled model - the
warning above applies to it). Protect both as you would the source systems.

- **Every API route but `/health` needs an API key** (`custmatch-server key create NAME --role
  ROLE`); keys are stored as SHA-256 hashes and shown once. A `read` key sees personal data:
  give out the least role that does the job.
- **`CUSTMATCH_AUTH=off` turns authentication off** - for a local trial only. The server logs a
  warning when it is off.
- **The server speaks plain HTTP.** Put it behind a TLS-terminating proxy or load balancer.
- `server/sql/roles.sql` sketches least-privilege database roles for Postgres.
- Erasure (`custmatch forget`) works on the library's files; the service does not yet erase a
  person from its database, retained runs and audit log in one operation (on the roadmap).

## Reporting

Please report security problems privately through GitHub's "Report a vulnerability" (Security
tab of the repository) rather than in a public issue.
