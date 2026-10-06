"""Training labels for the forest: drawn for hand-labelling, or made by Jev behind a gate.

docs/report.md section 7: a forest trained on Jev's labels lost half a point on customer-style
records, where Jev labelled 98.9% of pairs correctly, and eleven points on messy records,
where it managed 91%. So `label` first has Jev label pairs YOU labelled, and refuses to label
the rest when its accuracy on them is under `min_accuracy` (default 98%).

Jev is TypeSafe's decision model, called through OpenRouter's Decisions API with the setup
measured in `scripts/jev_variants.py` (written criteria + structured fields). Needs
OPENROUTER_API_KEY in the environment or in a .env file in the working directory.
"""
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import io, schema
from .core import profile_contacts

URL = "https://openrouter.ai/api/alpha/decisions"
MODEL = "typesafe/jev-1.13"
COST_PER_PAIR = 0.000027  # measured on customer-style pairs; the run tracks the real cost
# identical to scripts/jev_variants.py, where these were measured (a test checks it)
QUESTION = "Do the two person records refer to the same real-world person?"
PLACEHOLDERS = ("Placeholder contact values such as test@test.com, none@none.com, xxx@xxx.com, "
                "0000000000 or 1111111111 are not evidence either way.")
CRITERIA = {
    "true": "Both records describe the same individual. Records of one person often differ "
            "through clerical error: nicknames, initials or misspellings in names, a missing or "
            "abbreviated field, a date of birth with a digit or year wrong, or an address, email "
            "or phone that changed or was entered differently.",
    "false": "The records describe different individuals, such as relatives or household "
             "members who share a surname, address or contact details, or people whose first "
             "names or dates of birth clearly conflict.",
}
SHOWN = ["first_name", "middle_initial", "last_name", "date_of_birth", "ssn", "email", "phone"]
# what leaves the machine when an LLM labels: never an SSN unless the config's "llm_fields" says so
LLM_FIELDS = ["first_name", "middle_initial", "last_name", "date_of_birth", "email", "phone", "address"]


class GateFailed(RuntimeError):
    pass


def candidates(df, cfg=None):
    """Candidate pairs before any labels exist: learned blocking falls back to fixed rules."""
    from .blocking import candidates_for
    profiles = {f: profile_contacts(df, f) for f in ("email", "phone")}
    return candidates_for(df, profiles, cfg or {})[0]


def record(r, fields=None):
    """What a human labeller (fields=None: every field) or the LLM (`llm_record`) sees: the
    non-empty fields, address joined."""
    out = {k: r[k] for k in SHOWN if r[k]}
    addr = " ".join(x for x in (r["addr_number"], r["addr_street"], r["addr_unit"]) if x)
    if addr:
        out["address"] = addr
    return out if fields is None else {k: v for k, v in out.items() if k in fields}


def llm_record(r, cfg):
    """The record as sent to OpenRouter: LLM_FIELDS, or the config's "llm_fields"."""
    return record(r, cfg.get("llm_fields", LLM_FIELDS))


def sample(config_path, n, out_path, seed=0):
    """Random candidate pairs, both records side by side, `label` left blank to fill 1/0."""
    df, cfg = io.load(config_path)
    pairs = candidates(df, cfg)
    pick = np.random.default_rng(seed).choice(len(pairs), min(n, len(pairs)), replace=False)
    out = _pairs_for_labelling(df, [(pairs[np.sort(pick)], "random")])
    out.to_csv(out_path, index=False)
    return len(out)


def _pairs_for_labelling(df, groups):
    """Rows to label - both records side by side - for [(pairs array, by), ...]. Only the records
    shown are turned into dicts (the whole table as dicts cost gigabytes at 5 million records)."""
    keys = io.key(df)
    need = np.unique(np.concatenate([np.asarray(p, dtype=np.int64).ravel() for p, _ in groups] + [np.zeros(0, np.int64)]))
    rows = dict(zip(need.tolist(), df.iloc[need].to_dict("records")))
    return pd.DataFrame([{"a": keys[i], "b": keys[j], "label": "", "by": by,
                          "record_a": json.dumps(record(rows[i])), "record_b": json.dumps(record(rows[j]))}
                         for p, by in groups for i, j in np.asarray(p, dtype=np.int64).reshape(-1, 2).tolist()],
                        columns=["a", "b", "label", "by", "record_a", "record_b"])


LOOSE_RULES = [("last_name:soundex",), ("first_name:soundex", "date_of_birth:year"),
               ("last_name:first3", "date_of_birth:year"), ("first_name:first3", "last_name:first3")]


def _off_block_pairs(df, profiles, candidates, limit=50000, seed=0):
    """Plausible pairs that blocking did NOT propose, from a few loose rules (dedupe's
    DisagreementLearner looks exactly here: pairs the model calls matches but blocking missed)."""
    from .blocking import Keys, generate
    loose, _ = generate(df, Keys(df, profiles), LOOSE_RULES, max_block=60)
    if not len(loose):
        return loose
    have = pd.MultiIndex.from_arrays([candidates[:, 0], candidates[:, 1]])
    off = loose[~pd.MultiIndex.from_arrays([loose[:, 0], loose[:, 1]]).isin(have)]
    if len(off) > limit:
        off = off[np.sort(np.random.default_rng(seed).choice(len(off), limit, replace=False))]
    return off


def sample_active(config_path, labels_path, n, out_path, seed=0, mix=0.0, strategy="uncertainty"):
    """The n candidate pairs the current forest is least sure about, for hand-labelling.

    Trains on the labels so far and picks unlabelled candidate pairs with P(match) nearest 0.5.
    They are marked `by` = "active": `run` trains on them but chooses its threshold only on
    randomly drawn pairs, since hard pairs alone misjudge how the clusters come out.
    mix: the share of each batch drawn at random instead (marked "random") - on dense files
    pure uncertainty sampling starved the threshold of representative pairs.
    strategy="disagreement" (dedupe): half the active pairs are the ones the forest most
    confidently calls matches among plausible pairs blocking did NOT propose; with learned
    blocking, those labels teach the blocker what it is missing."""
    from sklearn.ensemble import RandomForestClassifier
    from .core import features
    from .models import p_match
    from .pipeline import read_labels
    df, cfg = io.load(config_path)
    profiles = {f: profile_contacts(df, f) for f in ("email", "phone")}
    from .blocking import candidates_for
    pairs = candidates_for(df, profiles, cfg)[0]
    fopts = schema.feature_options_for(df, cfg)
    li, lj, ly = read_labels(labels_path, df)
    lab = np.c_[np.minimum(li, lj), np.maximum(li, lj)].astype(np.int32)
    # pairs as int64 codes, so "already labelled" is one vectorised lookup, not a tuple per pair
    n_rec = np.int64(len(df))
    codes = pairs[:, 0].astype(np.int64) * n_rec + pairs[:, 1]
    done = np.unique(lab[:, 0].astype(np.int64) * n_rec + lab[:, 1])
    fresh = ~np.isin(codes, done)
    if ly.all() or not ly.any():
        # nothing to be uncertain between yet: another random batch, marked as such
        pool = np.flatnonzero(fresh)
        pick = np.sort(np.random.default_rng(seed + len(done)).choice(pool, min(n, len(pool)), replace=False))
        _pairs_for_labelling(df, [(pairs[pick], "random")]).to_csv(out_path, index=False)
        return len(pick)
    rf = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1,
                                class_weight="balanced_subsample").fit(features(df, lab, profiles, **fopts), ly)
    # scored a chunk at a time: the full feature matrix of every candidate pair is never held
    from .core import FEATURE_CHUNK
    p = np.concatenate([p_match(rf, features(df, pairs[s:s + FEATURE_CHUNK], profiles, **fopts))
                        for s in range(0, len(pairs), FEATURE_CHUNK)]) if len(pairs) else np.zeros(0)
    n_random = int(round(n * mix))
    off_rows = np.zeros((0, 2), np.int64)
    if strategy == "disagreement":
        off = _off_block_pairs(df, profiles, pairs, seed=seed)
        if len(off):
            po = p_match(rf, features(df, off, profiles, **fopts))
            want = (n - n_random) // 2
            off_done = np.isin(off[:, 0].astype(np.int64) * n_rec + off[:, 1], done)
            cand = [k for k in np.argsort(-po) if po[k] > 0.5 and not off_done[k]][:want]
            off_rows = off[cand]
    by_uncertainty = np.argsort(np.abs(p - 0.5))
    order = by_uncertainty[fresh[by_uncertainty]][:n - n_random - len(off_rows)]
    taken = fresh.copy()
    taken[order] = False
    if len(off_rows):
        taken &= ~np.isin(codes, off_rows[:, 0].astype(np.int64) * n_rec + off_rows[:, 1])
    pool = np.flatnonzero(taken)
    rand = np.random.default_rng(seed + len(done)).choice(pool, min(n_random, len(pool)), replace=False) \
        if n_random and len(pool) else np.zeros(0, np.int64)
    _pairs_for_labelling(df, [(pairs[order], "active"), (pairs[rand], "random"), (off_rows, "active")]
                         ).to_csv(out_path, index=False)
    return len(order) + len(rand) + len(off_rows)


def _api_key():
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    env = Path(".env")
    for line in env.read_text().splitlines() if env.exists() else []:
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise RuntimeError("OPENROUTER_API_KEY is not set (environment or ./.env)")


def jev(record_pairs, max_cost, workers=16):
    """P(match) per (record_a, record_b) dict pair; None where a pair was not labelled. Stops
    starting new requests once max_cost is spent (in-flight ones may add a few cents). A pair
    whose request fails stays None instead of aborting the batch and losing what was paid for."""
    import httpx
    client = httpx.Client(timeout=60, headers={"Authorization": f"Bearer {_api_key()}"})
    p = [None] * len(record_pairs)
    spent = {"usd": 0.0, "failed": 0}
    lock = threading.Lock()

    def one(k):
        try:
            _one(k)
        except Exception:
            with lock:
                spent["failed"] += 1

    def _one(k):
        with lock:
            if spent["usd"] >= max_cost:
                return
        a, b = record_pairs[k]
        body = {"model": MODEL, "state": {"record_1": a, "record_2": b},
                "questions": {"match": {"type": "noul", "instructions": f"{QUESTION} {PLACEHOLDERS}",
                                        "criteria": CRITERIA}}}
        for attempt in range(6):
            r = client.post(URL, json=body)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
            d = r.json()
            with lock:
                p[k] = float(d["answers"]["match"]["noul"])
                spent["usd"] += float((d.get("usage") or {}).get("cost", 0.0))
            return
        r.raise_for_status()

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, range(len(record_pairs))))
    if spent["failed"]:
        print(f"custmatch: {spent['failed']} request(s) failed; those pairs are left unlabelled", file=sys.stderr)
    return p, spent["usd"]


def label(config_path, n, check_path, out_path, min_accuracy=98.0, max_cost=1.0, seed=0,
          judge=jev):
    """Gate Jev on your hand-labelled pairs, then label n more candidate pairs.

    Writes a labels file for `run`: your hand labels plus Jev's, with a `by` column.
    `judge` is injectable for tests; it takes record pairs and max_cost, returns (p, cost)."""
    from .pipeline import read_labels
    df, cfg = io.load(config_path)
    rows, keys = df.to_dict("records"), io.key(df)
    hi, hj, hy = read_labels(check_path, df)
    if len(hy) < 100:
        raise GateFailed(f"the check needs at least 100 hand-labelled pairs (got {len(hy)})")
    pairs = candidates(df, cfg)
    todo = min(n, len(pairs))
    estimate = (len(hy) + todo) * COST_PER_PAIR
    if estimate > max_cost:
        raise GateFailed(f"estimated ${estimate:.2f} exceeds max_cost ${max_cost:.2f}")

    p_check, cost = judge([(llm_record(rows[i], cfg), llm_record(rows[j], cfg)) for i, j in zip(hi, hj)], max_cost)
    pc = np.array([x if x is not None else np.nan for x in p_check])
    if np.isnan(pc).any():
        raise GateFailed("the check pairs were not all labelled (cost limit?)")
    pred = pc > 0.5
    tp, fp, fn = int((pred & hy).sum()), int((pred & ~hy).sum()), int((~pred & hy).sum())
    gate = {"check_pairs": int(len(hy)), "accuracy": round(100 * float((pred == hy).mean()), 2),
            "precision": round(100 * tp / (tp + fp), 2) if tp + fp else 0.0,
            "recall": round(100 * tp / (tp + fn), 2) if tp + fn else 0.0,
            "min_accuracy": min_accuracy, "cost_usd": round(cost, 4)}
    if gate["accuracy"] < min_accuracy:
        raise GateFailed(
            f"Jev labelled {gate['accuracy']}% of your {len(hy)} check pairs correctly "
            f"(precision {gate['precision']}, recall {gate['recall']}); below {min_accuracy}% a "
            "forest trained on its labels degrades badly (docs/report.md section 7: 91% cost 10.6 "
            f"clustered F1). Hand-label instead: custmatch sample. Gate: {json.dumps(gate)}")

    gate["warnings"] = []
    if gate["precision"] < 95:
        # false match labels teach the forest to merge people; in validation a gate that passed
        # at 98.0% accuracy but 91.8% precision cost 1.4 clustered F1 against 1,000 hand labels
        gate["warnings"].append(f"Jev's precision on your check pairs is {gate['precision']}%; "
                                "expect the forest to merge more people than with hand labels")
    checked = {(min(i, j), max(i, j)) for i, j in zip(hi, hj)}
    pool = np.array([k for k, (i, j) in enumerate(pairs) if (i, j) not in checked], dtype=int)
    pick = np.sort(np.random.default_rng(seed).choice(pool, min(todo, len(pool)), replace=False)) \
        if len(pool) else np.zeros(0, dtype=int)  # every candidate already hand-labelled
    p_new, cost2 = judge([(llm_record(rows[i], cfg), llm_record(rows[j], cfg)) for i, j in pairs[pick]],
                         max_cost - cost)
    out = [{"a": keys[i], "b": keys[j], "label": int(y), "p_match": "", "by": "hand"}
           for i, j, y in zip(hi, hj, hy)]
    out += [{"a": keys[i], "b": keys[j], "label": int(p > 0.5), "p_match": round(p, 4), "by": "jev"}
            for (i, j), p in zip(pairs[pick], p_new) if p is not None]
    pd.DataFrame(out).to_csv(out_path, index=False)
    gate.update(labelled_by_jev=sum(r["by"] == "jev" for r in out),
                total_cost_usd=round(cost + cost2, 4))
    return gate
