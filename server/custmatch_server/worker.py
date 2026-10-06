"""A batch run over the source records in the database - every live record of every configured
source, including those that arrived through the API - with customer IDs carried over from the
current run, published in one transaction. The batch run is the source of truth: it confirms or moves
every real-time decision, and records the newest load it saw (runs.input_load_id)."""
import json
from pathlib import Path

import pandas as pd
from sqlalchemy import select, update

from custmatch import pipeline

from . import db
from .schema import overrides, realtime_merges, realtime_moves, realtime_records, source_records


def _inputs(conn, cfg, work):
    """Each configured source's live records, from the database, as a Parquet file in work."""
    cfg = json.loads(json.dumps(cfg))
    counts = {}
    for src in cfg["sources"]:
        rows = conn.execute(select(source_records.c.fields).where(source_records.c.source == src["name"])
                            .where(source_records.c.deleted_at.is_(None))).scalars().all()
        rows = [json.loads(r) if isinstance(r, str) else r for r in rows]
        cols = list(dict.fromkeys(list(src["columns"].values()) + [k for r in rows[:1] for k in r]))
        frame = pd.DataFrame(rows, columns=cols).fillna("").astype(str)
        path = work / f"{src['name']}.parquet"
        frame.to_parquet(path, index=False)
        src["path"] = str(path)
        src.pop("encoding", None)
        counts[src["name"]] = len(frame)
    return cfg, counts


def _importance(state):
    """The model's feature importances, named: to compare one run's model with another's."""
    import pyarrow.parquet as pq

    from custmatch.core import feature_names
    from custmatch import schema
    model = pd.read_pickle(state / "model.pkl")["forest"]
    if not hasattr(model, "feature_importances_"):
        return {}
    cfg = json.loads((state / "config.json").read_text())
    opts = schema.feature_options(cfg)
    names = feature_names(pq.read_schema(state / "records.parquet").names, opts["extra_fields"], opts["rich"])
    names += [f"feature {k}" for k in range(len(names), len(model.feature_importances_))]
    return {n: round(float(v), 4) for n, v in zip(names, model.feature_importances_)}


def _with_decisions(lab, decisions):
    """The labels plus stewards' decisions as labels: same -> 1, different -> 0, marked
    by = "active" (chosen by a person, not drawn at random: they train the model but stay out
    of the threshold's precision and recall estimate, as active-learning labels do). A decision
    replaces an existing label on the same pair."""
    if not len(decisions):
        return lab, 0
    if "by" not in lab.columns:
        lab = lab.assign(by="random")
    pair = lambda a, b: [tuple(sorted(x)) for x in zip(a, b)]  # noqa: E731
    taken = set(pair(decisions.a, decisions.b))
    lab = lab[[x not in taken for x in pair(lab.a, lab.b)]]
    extra = pd.DataFrame({"a": decisions.a, "b": decisions.b,
                          "label": (decisions.decision == "same").astype(int).astype(str), "by": "active"})
    return pd.concat([lab, extra[[c for c in lab.columns if c in extra.columns]]], ignore_index=True), len(extra)


def run_batch(eng, config_path, labels_path, data_dir, log=print, decisions_as_labels=True):
    """decisions_as_labels: stewards' decisions also train the model (as well as overriding their
    own pairs) - server/learning_test.py measures what that gives."""
    config_path, data_dir = Path(config_path).resolve(), Path(data_dir)
    cfg = json.loads(config_path.read_text())
    if cfg.get("overrides"):                                # paths in the config stay relative to it
        ov = cfg["overrides"]
        cfg["overrides"] = [str((config_path.parent / x).resolve()) for x in ([ov] if isinstance(ov, str) else ov)]
    with eng.connect() as c:
        prev = db.current(c)
        input_load = db.latest_load_id(c)
    run_id = db.new_run(eng)
    out = data_dir / "runs" / f"run-{run_id:05d}"
    work = out / "inputs"
    work.mkdir(parents=True, exist_ok=True)
    try:
        with eng.connect() as c:
            run_cfg, counts = _inputs(c, cfg, work)
        if not sum(counts.values()):
            raise ValueError("no source records in the database: load some first (custmatch-server load)")
        # stewards' decisions in the database join any overrides file the config names
        with eng.connect() as c:
            ov = pd.read_sql(select(overrides.c.a, overrides.c.b, overrides.c.decision)
                             .where(overrides.c.status == "applied"), c)          # not proposals awaiting approval
        if len(ov):
            ov.to_csv(work / "overrides.csv", index=False)
            have = run_cfg.get("overrides") or []
            run_cfg["overrides"] = ([have] if isinstance(have, str) else have) + [str(work / "overrides.csv")]
        (work / "config.json").write_text(json.dumps(run_cfg))
        # labels on records a later full load deleted cannot train the run: dropped, and reported
        lab = pd.read_csv(labels_path, dtype=str, keep_default_na=False)
        learned = 0
        if decisions_as_labels and len(ov):
            lab, learned = _with_decisions(lab, ov)
        with eng.connect() as c:
            live = {f"{s}:{r}" for s, r in c.execute(select(source_records.c.source, source_records.c.record_id)
                                                     .where(source_records.c.deleted_at.is_(None)))}
        keep = lab.a.isin(live) & lab.b.isin(live)
        lab[keep].to_csv(work / "labels.csv", index=False)
        dropped_labels = int((~keep).sum())
        s = pipeline.run(work / "config.json", work / "labels.csv", out / "result", log=log,
                         previous_dir=Path(prev["artifact_uri"]) if prev else None)
        summary = {"records": s["records"], "customers": s["customers"], "threshold": s["threshold"],
                   "records_by_source": counts, "labels_dropped_for_deleted_records": dropped_labels,
                   "labels_from_decisions": learned,
                   "estimated": {k: v for k, v in (s.get("cross_fitted_closure_aware") or {}).items()
                                 if k in ("precision", "recall", "f1")},
                   "labelled_pairs": s.get("labelled_pairs"), "candidate_pairs": s.get("candidate_pairs"),
                   "feature_importance": _importance(out / "result" / "state"),
                   "warnings": s["warnings"]}
        n, retired = db.publish(eng, run_id, out / "result", summary, input_load)
        with eng.begin() as c:                              # every API record so far is now confirmed or moved
            c.execute(update(realtime_records).where(realtime_records.c.reconciled_run.is_(None))
                      .values(reconciled_run=run_id))
            c.execute(update(realtime_merges).where(realtime_merges.c.reconciled_run.is_(None))
                      .values(reconciled_run=run_id))
            c.execute(update(realtime_moves).where(realtime_moves.c.reconciled_run.is_(None))
                      .values(reconciled_run=run_id))
        log(f"run {run_id} published: {n:,} records, {summary['customers']:,} customers, "
            f"input up to load {input_load}; retired runs {retired}")
        return run_id, summary
    except Exception as e:
        db.fail_run(eng, run_id, f"{type(e).__name__}: {e}")
        raise

