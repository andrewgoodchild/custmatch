# Common pain points in customer matching

The problems that customer-matching (entity resolution, master data) projects commonly run
into, what custmatch does about each, and the evidence. **Measured** means an experiment in
this repository shows it; the numbers are in [guide.md](guide.md) and [report.md](report.md),
and the scenario rows are the scorecard in guide.md "Scenarios".

## Data quality

| Pain point | What custmatch does | Evidence |
| --- | --- | --- |
| Inconsistent formats: phones, dates, emails, addresses, case and punctuation | Country profiles normalise phones to one international form, dates by the country's day/month order, Gmail dots and +tags, apartment forms | Measured: phones were the largest single gain on the sparse Australian file; the format scenarios pass |
| Typos, nicknames, swapped names, accents, other scripts | Fuzzy name features, nickname lists (US and Australian/British), transliteration (an optional cross-language name list made no measured difference) | Measured: those scenarios pass; transliteration recovers about 60% of the loss on Chinese and Arabic script names (a small group) |
| Sparse records: first name and an email, no surname | Features that work with what is there; active learning finds the near-threshold pairs a person should label | Measured: 54.9 to 81.7 clustered F1 on the sparse Australian file; the first-name-and-email scenario passes 27 of 30 repeats, with random or active labels, and is the most fragile case |
| Junk and placeholder values (test@test.com, 0400 000 000, "john doe") | Recognised and blanked; values shared by too many records are skipped in blocking | Measured: the junk-contacts scenario passes; placeholder names are opt-in |

## Getting the matches right

| Pain point | What custmatch does | Evidence |
| --- | --- | --- |
| Matches missed because blocking never compared them (typos in both names, oversized postcode blocks) | Blocking keys with transforms (postcode + initial), similarity (LSH) blocking, the ceiling reported per run | Measured on NCVR: 95.4 to 99.2 F1 on 20,000 voters; on 200,000 the pairs found rose from 90.4 to 97.4 (ceiling) |
| Over-merging: one bad link chains many people into one customer | The threshold is chosen on whole customers, not pairs, with a precision check inside customers; `max_cluster`; the weakest links are listed | Measured: the report's central finding; the chaining scenario passes |
| Family members: spouses, father and son, siblings, roommates | Shared household contacts are recognised as shared, not personal; name rarity | Measured: those scenarios pass |
| Twins | `"twin_guard"` | Measured: 0% without it, 100% with it, for about 0.2 F1 |
| Common names (two John Smiths) | Name rarity features: agreeing on a common name is weak evidence | Measured: the scenario passes |
| No labelled data; thresholds set by guesswork | Labelling tools: random and active sampling, an LLM labeller gated on your own labels; the threshold is learned | Measured: active learning 300 + 700 labels reaches what random labels do not |
| People change over time: moves, new surnames, reissued phones | `"record_dates"` lets evidence age | Measured: +1.0 clustered F1 on a dated test file |
| Anonymous web and app activity (cookies, device IDs) | `"identity_events"`: CDP-style stitching | Measured: +2.5 F1 |
| Shared devices and call-centre agents collapsing many people into one profile ("identity graph collapse") | A value limit per identifier, excluded channels and staff cookies, and a first-name check across everything a cookie reaches | Measured: without the guards F1 fell to 7.0, with one customer of 714 records |

## Running it in a business

| Pain point | What custmatch does | Evidence |
| --- | --- | --- |
| "Why were these merged?" from business and regulators | `links.csv` (every link with its evidence), `custmatch explain` (why or why not) | Tested |
| Steward corrections lost on the next run | Overrides file honoured by every run and `add`; a `different` unmerges | Tested |
| Customer IDs churn downstream; records swap between people as data arrives | IDs carried across reruns, a fixed model, hysteresis, `history.csv` | Measured: partner changes from 1,278 to 176 across 20 batches, none flipping back |
| Disputes about which value is right in the golden record | Survivorship rules per field: most recent, most common, preferred sources with a fallback | Tested |
| Feeds change silently and match quality decays | `monitor.json` per run; `custmatch monitor` flags match-rate, fill-rate and score drift | Tested |
| Personal data exposure and erasure requests | Hashed matching, `minimal_outputs`, `custmatch forget` | Tested |
| Exact-identifier (CDP) matching misses people without an account and merges people sharing a placeholder or family email | Fuzzy matching across names, dates and contacts, with shared and junk values recognised | Measured against CDP-style exact matching tuned on the truth, three generated populations: about the same precision and 15 to 26 points more recall; with `min_precision` a tenth of the wrong-person emails but fewer matches; and it needs good labels |
| Scale | Blocking with hub suppression | Measured: a million records in 1.7 minutes on a laptop, on 50 copies of a 20,000-record file (blocks grow more in a real file); one machine only |

## Not addressed

| Pain point | Why not |
| --- | --- |
| Real-time matching of one record as it arrives | Batch and `add` only |
| Address verification against official files (G-NAF, USPS) | Needs licensed reference data |
| Business (B2B) matching: companies, ABNs, parent companies | People and households only |
| Data warehouse scale (Spark, Snowflake) | One machine |
| Agreeing what "a customer" means: a person, a household, an account | A business decision; custmatch gives both the person and the household |
