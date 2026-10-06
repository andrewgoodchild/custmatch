"""The steward's tools (docs/design/service.md, "Steward dashboard"): previews, splitting a record
out, merging customers, revoking decisions, four-eyes approval, pinned golden values with
lineage, review claims and filters, comparing any two records, activity and audit. Each is
checked now and, where it matters, after the next batch run. SQLite by default;
CUSTMATCH_STEWARD_DB_URL=postgresql+psycopg://... runs them on a scratch Postgres database (its
schema is dropped). Skipped where the server's dependencies are absent."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples/demo"
pytestmark = pytest.mark.skipif(not all(importlib.util.find_spec(m) for m in ("fastapi", "sqlalchemy", "httpx")),
                                reason="pip install ./server (fastapi, sqlalchemy) to run the service tests")


@pytest.fixture()
def svc(tmp_path, monkeypatch, request):
    sys.path.insert(0, str(ROOT / "server"))
    from fastapi.testclient import TestClient

    from custmatch_server import auth, db
    from custmatch_server.api import create_app
    from custmatch_server.loader import load_file
    from custmatch_server.worker import run_batch
    if getattr(request, "param", None) == "four_eyes":
        monkeypatch.setenv("CUSTMATCH_FOUR_EYES", "on")
    cfg = json.loads((DEMO / "config.json").read_text())
    url = os.environ.get("CUSTMATCH_STEWARD_DB_URL") or f"sqlite:///{tmp_path / 's.db'}"   # Postgres: a scratch database
    if url.startswith("postgresql"):
        from sqlalchemy import text
        e0 = db.engine_from_env(url, migrate=False)
        with e0.begin() as c:
            c.execute(text("DROP SCHEMA public CASCADE"))
            c.execute(text("CREATE SCHEMA public"))
        e0.dispose()
    eng = db.engine_from_env(url)
    for s in cfg["sources"]:
        load_file(eng, cfg, s["name"], DEMO / s["path"], mode="full")

    def batch():
        run_batch(eng, DEMO / "config.json", DEMO / "labels.csv", tmp_path / "data", log=lambda *_: None)
        with eng.connect() as c:
            cl = pd.read_csv(Path(db.current(c)["artifact_uri"]) / "clusters.csv", dtype=str)
        return dict(zip(cl.source + ":" + cl.record_id, cl.customer_id))
    first = batch()
    app = create_app(eng, require_keys=True)
    ann = TestClient(app, headers={"Authorization": f"Bearer {auth.create_key(eng, 'ann', 'steward')}"})
    bob = TestClient(app, headers={"Authorization": f"Bearer {auth.create_key(eng, 'bob', 'steward')}"})
    return {"ann": ann, "bob": bob, "batch": batch, "first": first}


def _customer_of(client, key):
    s, _, r = key.partition(":")
    return client.get(f"/records/{s}/{r}").json()["customer_id"]


def _big(first, n=3):
    """A customer of at least n records, none from the duplicate-free sources."""
    groups = pd.Series(list(first)).groupby(pd.Series(list(first.values())))
    return next(list(g) for _, g in groups if len(g) >= n)


def test_preview_changes_nothing_then_split_out_now_and_kept_apart_later(svc):
    ann, first = svc["ann"], svc["first"]
    recs = _big(first)
    cid = _customer_of(ann, recs[0])
    s, _, r = recs[0].partition(":")
    pv = ann.post(f"/records/{s}/{r}/split", json={"dry_run": True}).json()
    assert pv["preview"] and _customer_of(ann, recs[0]) == cid
    done = ann.post(f"/records/{s}/{r}/split", json={"note": "different person"}).json()
    new = done["to_customer"]
    assert _customer_of(ann, recs[0]) == new != cid
    cust = ann.get(f"/customers/{cid}").json()
    assert recs[0] not in cust["records"] + cust["provisional_records"] and recs[0] in cust["moved_out"]
    assert ann.get(f"/customers/{new}").json()["provisional_records"] == [recs[0]]
    audit = ann.get(f"/customers/{cid}/audit").json()
    assert any(a["action"] == "split" and a["actor"] == "ann" for a in audit)
    again = svc["batch"]()
    assert all(again[recs[0]] != again[o] for o in recs[1:]), "the next run merged the split record back"


def test_merge_two_customers_now_and_kept_together_later(svc):
    ann, first = svc["ann"], svc["first"]
    a = next(k for k in first if k.startswith("app:"))
    b = next(k for k in first if k.startswith("store:") and first[k] != first[a])
    ca, cb = _customer_of(ann, a), _customer_of(ann, b)
    pv = ann.post(f"/customers/{ca}/merge", json={"other": int(cb), "dry_run": True}).json()
    assert pv["preview"] and "merged customer" in pv["applied"] and _customer_of(ann, b) == cb
    ann.post(f"/customers/{ca}/merge", json={"other": int(cb)})
    assert _customer_of(ann, a) == _customer_of(ann, b)
    again = svc["batch"]()
    assert again[a] == again[b]


def test_revoking_a_decision_lets_the_model_decide_again(svc):
    ann, first = svc["ann"], svc["first"]
    recs = _big(first, 2)
    r = ann.post("/overrides", json={"a": recs[0], "b": recs[1], "decision": "different"}).json()
    assert "split at the next batch run" in r["applied"]
    oid = next(o["id"] for o in ann.get("/overrides").json() if {o["a"], o["b"]} == set(recs[:2]))
    assert "revoked" in ann.delete(f"/overrides/{oid}").json()["applied"]
    assert not ann.get("/overrides").json()
    again = svc["batch"]()
    assert again[recs[0]] == again[recs[1]], "a revoked 'different' still split them"
    csv = ann.get("/overrides?format=csv")
    assert csv.headers["content-type"].startswith("text/csv")


@pytest.mark.parametrize("svc", ["four_eyes"], indirect=True)
def test_four_eyes_a_decision_waits_for_a_second_steward(svc):
    ann, bob, first = svc["ann"], svc["bob"], svc["first"]
    a = next(k for k in first if k.startswith("app:"))
    b = next(k for k in first if k.startswith("store:") and first[k] != first[a])
    r = ann.post("/overrides", json={"a": a, "b": b, "decision": "same"}).json()
    assert r["applied"].startswith("proposed") and _customer_of(ann, a) != _customer_of(ann, b)
    oid = ann.get("/overrides?status=proposed").json()[0]["id"]
    assert ann.post(f"/overrides/{oid}/approve", json={}).status_code == 409        # not your own
    assert bob.post(f"/overrides/{oid}/approve", json={}).json()["applied"].startswith("merged")
    assert _customer_of(ann, a) == _customer_of(ann, b)
    st = bob.get("/stewards").json()
    assert st["four_eyes"] and {s["steward"] for s in st["stewards"]} == {"ann", "bob"}


def test_pinned_value_beats_survivorship_now_and_after_the_batch_run(svc):
    ann, first = svc["ann"], svc["first"]
    recs = _big(first, 2)
    cid = _customer_of(ann, recs[0])
    lin = ann.get(f"/customers/{cid}/lineage").json()
    fn = next(f for f in lin["fields"] if f["field"] == "first_name")
    assert sum(v["won"] for v in fn["values"]) == 1 and all(v["records"] for v in fn["values"])
    ann.post("/pins", json={"record_key": recs[0], "field": "first_name", "value": "Pinnedname"})
    c = ann.get(f"/customers/{cid}").json()
    assert c["golden_record"]["first_name"] == "Pinnedname" and c["pinned"]["first_name"]["by"] == "ann"
    svc["batch"]()
    cid2 = _customer_of(ann, recs[0])
    assert ann.get(f"/customers/{cid2}").json()["golden_record"]["first_name"] == "Pinnedname"
    pid = c["pinned"]["first_name"]["id"]
    assert ann.delete(f"/pins/{pid}").json()["unpinned"] == "first_name"


def test_review_claims_and_filters(svc):
    ann, bob = svc["ann"], svc["bob"]
    a_page = ann.get("/review?limit=5").json()
    assert a_page["pairs"]
    b_page = bob.get("/review?limit=50").json()
    seen_by_ann = {(p["a"], p["b"]) for p in a_page["pairs"]}
    assert not seen_by_ann & {(p["a"], p["b"]) for p in b_page["pairs"]}, "two stewards were shown the same pair"
    assert b_page["held_by_others"] == len(seen_by_ann)
    web = ann.get("/review?limit=50&source=web").json()
    assert all(p["a"].startswith("web:") or p["b"].startswith("web:") for p in web["pairs"])
    linked = ann.get("/review?limit=50&call=linked").json()
    assert all(p["linked"] for p in linked["pairs"])


def test_compare_says_why_two_records_were_never_compared(svc):
    ann, first = svc["ann"], svc["first"]
    recs = _big(first, 2)
    same = ann.get("/compare", params={"a": recs[0], "b": recs[1]}).json()
    stranger = next(k for k in first if first[k] != first[recs[0]])
    far = ann.get("/compare", params={"a": recs[0], "b": stranger}).json()
    assert "contributions" in same and far["blocking"]["compared"] is False
