"""The pairwise classifier. "matcher_model" in the config picks it; the random forest is the
default and the one every result in the docs used unless it says otherwise.

  forest     scikit-learn random forest, 300 trees, balanced class weights

hgb (histogram gradient boosting), CatBoost, TabPFN and "auto" (pick the best cross-fitted
model) were removed in 0.1.0: on six datasets, three label draws, none beat the forest by enough
to justify keeping it - hgb -2.34 on average, CatBoost -0.09, TabPFN +0.52 but a GPU, torch and
7 to 12 times the run time (scripts/modal_models.py, results/model_review.json; docs/guide.md
"Which classifier").
"""
MODELS = ("forest",)
REMOVED = ("hgb", "catboost", "tabpfn", "auto")


def factory(cfg, seed=0):
    """A zero-argument function returning a fresh, unfitted classifier."""
    name = cfg.get("matcher_model", "forest")
    if name == "forest":
        from sklearn.ensemble import RandomForestClassifier
        return lambda: RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1,
                                              class_weight="balanced_subsample")
    if name in REMOVED:
        raise ValueError(f'matcher_model "{name}" was removed in 0.1.0 (see CHANGELOG.md); use one of {MODELS}')
    raise ValueError(f"matcher_model must be one of {MODELS}, not {name!r}")


PREDICT_CHUNK = 500_000


SMALL_BATCH = 20_000


def _forest_proba(model, X):
    """A random forest's P(match) for a small batch, tree by tree: predict_proba's thread pool
    costs more than the work below about 20,000 rows - it was 11.5 s of sleeping in a
    million-record run, from hundreds of small calls in cross-fitting and the threshold search.
    The same per-tree class fractions, averaged (the service's real-time matcher does the same)."""
    import numpy as np
    X = np.ascontiguousarray(X, dtype=np.float32)
    total = np.zeros(len(X))
    for tree in model.estimators_:
        v = tree.tree_.predict(X)
        v = v[:, 0, :] if v.ndim == 3 else v
        total += v[:, 1] / v.sum(axis=1)
    return total / len(model.estimators_)


def p_match(model, X):
    """P(class 1). A model whose training fold held one class has a single probability column.

    Predicted PREDICT_CHUNK rows at a time: a random forest's predict_proba has every worker
    thread build a rows x 2 float64 array per tree, which at 69 million candidate pairs and 16
    threads was gigabytes per thread. Chunking bounds it; the probabilities are the same."""
    import numpy as np
    if not len(X):
        return np.zeros(0)
    if list(model.classes_) != [0, 1] and len(model.classes_) == 1:
        return np.full(len(X), float(list(model.classes_)[0] == 1))
    if len(X) <= SMALL_BATCH and hasattr(model, "estimators_") and list(model.classes_) == [0, 1]:
        return _forest_proba(model, X)
    out = np.empty(len(X))
    for s in range(0, len(X), PREDICT_CHUNK):
        proba = model.predict_proba(X[s:s + PREDICT_CHUNK])
        out[s:s + len(proba)] = proba[:, 1] if proba.shape[1] == 2 else float(list(model.classes_)[0] == 1)
    return out
