"""Golden-record survivorship, as measured in docs/report.md section 11.

For each cluster and field, pick the surviving value. On a two-source file the modal rules
(`most_common`, `most_complete`) win on names; `first_seen` / `source_priority` depend on source
order. Section 11 also shows the ceiling: a value no record in the cluster holds cannot be
recovered by any rule.
"""
from collections import Counter

import numpy as np

STRATEGIES = ["first_seen", "most_common", "longest", "source_priority", "most_complete", "most_recent"]
# fields that survive together, from one record: a golden address never mixes records
GROUPS = {"address": ["addr_number", "addr_street", "addr_unit"]}


def check(rules, fields=()):
    """A config "survivorship" value -> a list of problems (empty when valid)."""
    def bad(rule, where):
        if isinstance(rule, dict):
            if not isinstance(rule.get("prefer"), list) or not rule["prefer"]:
                return [f"{where}: {{\"prefer\": [...]}} needs a list of sources"]
            if set(rule) - {"prefer", "then"}:
                return [f"{where}: unknown keys {sorted(set(rule) - {'prefer', 'then'})}"]
            return bad(rule.get("then", "most_complete"), where + " then")
        return [] if rule in STRATEGIES else [f"{where}: unknown rule {rule!r}; use one of {STRATEGIES} "
                                              "or {\"prefer\": [sources], \"then\": rule}"]
    if not isinstance(rules, dict):
        return bad(rules, "survivorship")
    known = set(fields) | set(GROUPS) | {"default"}
    problems = [f"survivorship: {f!r} is not a golden field ({sorted(known)})" for f in rules if fields and f not in known]
    return problems + [p for f, r in rules.items() for p in bad(r, f"survivorship.{f}")]


def survive(values, sources, strategy, source_rank=None, dates=None):
    """Pick the surviving value for one field from one cluster's records. strategy may also be
    {"prefer": [source, ...], "then": rule}: the first listed source that has a value, else the
    `then` rule (default most_complete)."""
    source_rank = source_rank or {}
    if isinstance(strategy, dict):
        order = {s: k for k, s in enumerate(strategy.get("prefer", []))}
        if any(str(v).strip() and s in order for v, s in zip(values, sources)):
            return survive(values, sources, "source_priority", order)
        return survive(values, sources, strategy.get("then", "most_complete"), source_rank, dates)
    if strategy == "most_recent":
        dated = [(d, v) for v, d in zip(values, dates if dates is not None else [""] * len(values))
                 if str(v).strip() and str(d).strip()]
        if dated:
            return max(dated, key=lambda t: t[0])[1]
        strategy = "most_complete"                 # no dates: fall back
    pairs = [(v, s) for v, s in zip(values, sources) if str(v).strip()]
    if not pairs:
        return ""
    vals = [v for v, _ in pairs]
    if strategy == "first_seen":
        return vals[0]
    if strategy == "most_common":
        return Counter(vals).most_common(1)[0][0]
    if strategy == "longest":
        return max(vals, key=len)
    if strategy == "source_priority":
        return min(pairs, key=lambda p: source_rank.get(p[1], 9))[0]
    if strategy == "most_complete":
        # modal value, tie-broken by the most trusted source then by length
        counts = Counter(vals)
        top = max(counts.values())
        cands = [(v, s) for v, s in pairs if counts[v] == top]
        return min(cands, key=lambda p: (source_rank.get(p[1], 9), -len(p[0])))[0]
    raise ValueError(strategy)


def build_golden(df, labels, strategy, fields, source_rank=None):
    """{cluster label: {field: surviving value}}. strategy: one strategy for every field, or a
    config "survivorship" dict - {"default": "most_complete", "email": "most_recent",
    "address": "most_recent", "phone": {"prefer": ["app", "store"]}} - where "address" covers
    the address parts, chosen together from one record. most_recent reads `updated_at`."""
    if not isinstance(strategy, dict):
        # one rule for every field: as {"default": rule, "address": rule}, so most_recent sees the
        # dates and an address is never assembled from parts of different records
        strategy = {"default": strategy, "address": strategy}
    if isinstance(strategy, dict):
        return _build_by_field(df, labels, strategy, fields, source_rank)
    out = {}
    src = df.source.to_numpy()
    arrays = {f: df[f].to_numpy() for f in fields}
    order = np.argsort(labels, kind="stable")
    lab_sorted = labels[order]
    bounds = np.flatnonzero(np.diff(lab_sorted)) + 1
    for idx in np.split(order, bounds):
        if len(idx) == 1:       # one record: every strategy keeps its own values
            k = idx[0]
            out[labels[k]] = {f: (arrays[f][k] if str(arrays[f][k]).strip() else "") for f in fields}
            continue
        out[labels[idx[0]]] = {f: survive(arrays[f][idx], src[idx], strategy, source_rank)
                               for f in fields}
    return out


def _build_by_field(df, labels, rules, fields, source_rank):
    default = rules.get("default", "most_complete")
    src = df.source.to_numpy()
    dates = df["updated_at"].to_numpy() if "updated_at" in df.columns else np.full(len(df), "", dtype=object)
    arrays = {f: df[f].to_numpy() for f in fields}
    grouped = {f: g for g, members in GROUPS.items() if g in rules for f in members if f in fields}
    out = {}
    order = np.argsort(labels, kind="stable")
    bounds = np.flatnonzero(np.diff(labels[order])) + 1
    for idx in np.split(order, bounds):
        rec = {}
        for g, members in GROUPS.items():
            members = [m for m in members if m in fields]
            if g not in rules or not members:
                continue
            # the whole group from one record: the record the rule picks on its joined value
            joined = np.array([" ".join(str(arrays[m][k]) for m in members).strip() for k in idx], dtype=object)
            pick = survive(joined, src[idx], rules[g], source_rank, dates[idx])
            k = next((k for k, v in zip(idx, joined) if v == pick), None)
            for m in members:
                rec[m] = arrays[m][k] if k is not None else ""
        for f in fields:
            if f in grouped:
                continue
            rec[f] = survive(arrays[f][idx], src[idx], rules.get(f, default), source_rank, dates[idx])
        out[labels[idx[0]]] = rec
    return out


# ------------------------------------------------------------------ contact safety
CONTACT_FIELDS = ("email", "phone")


def safe_contacts(df, customers, strong_pairs, rules, source_rank=None, classes=None):
    """Contact details that are safe to use: chosen only among records joined by links at or
    above the contact confidence ("contact_confidence") - a record's own, and those certainly the
    same person. A weaker link may join records into one customer for analysis, but never decides
    whose email or phone is used to reach them (docs/guide.md "Contact safety").

    classes: {field: {value: class}} (custmatch's contact profiles). A value a household shares -
    a family email, a home phone - is used only when the group has no personal one: after a
    separation the family email reaches the ex. `{field}_shared` says when it was the only one.

    Returns ({customer label: {field: value}} from the customer's largest certain group, and
    {field: per-record value array} - the contact to use when acting on that record)."""
    from .core import components
    fields = [f for f in CONTACT_FIELDS if f in df.columns]
    customers = np.asarray(customers)
    n = len(df)
    pairs = np.asarray(strong_pairs, dtype=np.int64).reshape(-1, 2)
    core = components(n, pairs, np.ones(len(pairs), dtype=bool))
    classes = classes or {}
    personal_df, usable_df = df.copy(), df.copy()
    for f in fields:                               # personal values first: shared ones blanked
        cls = classes.get(f, {})
        personal_df[f] = [v if cls.get(v, ("personal",))[0] == "personal" else "" for v in df[f]]
        usable_df[f] = [v if cls.get(v, ("personal",))[0] != "junk" else "" for v in df[f]]   # never junk
    by_core = build_golden(personal_df, core, rules, fields, source_rank)
    any_core = build_golden(usable_df, core, rules, fields, source_rank)
    per_record = {}
    for f in fields:
        chosen = [by_core[c][f] or any_core[c][f] for c in core]
        per_record[f] = np.array(chosen, dtype=object)
        per_record[f + "_shared"] = np.array([bool(v) and not by_core[c][f] for v, c in zip(chosen, core)])
    by_core = {c: {f: by_core[c][f] or any_core[c][f] for f in fields} for c in any_core}
    biggest = {}
    for cust, c in zip(customers, core):
        biggest.setdefault(cust, {}).setdefault(c, 0)
        biggest[cust][c] += 1
    per_customer = {cust: by_core[min(cs, key=lambda c: (-cs[c], c))] for cust, cs in biggest.items()}
    return per_customer, per_record
