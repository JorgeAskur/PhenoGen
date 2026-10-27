"""G39: train on generated plants, test on real ones (the classification accuracy score), made sturdier
than G35's single k-NN on five new plants per genotype.

- several classifiers on the same plant-day features (G27): k-nearest neighbours (as G27/G35),
  logistic regression and a random forest, all on standardized features;
- accuracy per real plant-day and per real plant (majority of its days);
- the spread over resamples of ``n`` generated plants per genotype, so a method with many new
  plants and one with few are compared at the same training size.

New plants should cover the same days as the real plants they are tested against (grown over a
training plant's own scan days, not a fixed span), because the day is one of the features.
"""
from __future__ import annotations

import numpy as np

from . import g27_evaluate as g27

KINDS = ("knn", "logistic", "forest")


def features(folders: list[tuple[float, object]]) -> np.ndarray:
    return g27.features(g27.sequence(folders))


def model(kind: str, seed: int = 0):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    est = {"knn": lambda: KNeighborsClassifier(5), "logistic": lambda: LogisticRegression(max_iter=2000, C=1.),
           "forest": lambda: RandomForestClassifier(300, min_samples_leaf=3, random_state=seed)}[kind]()
    return make_pipeline(StandardScaler(), est)


def score(train: dict[str, list[np.ndarray]], test: dict[str, list[np.ndarray]], kind: str, seed: int = 0) -> dict:
    """``train``/``test``: genotype -> feature arrays (one per plant, a row per plant-day)."""
    X = np.vstack([x for v in train.values() for x in v])
    y = np.concatenate([[g] * len(x) for g, v in train.items() for x in v])
    m = model(kind, seed).fit(X, y)
    days, plants = [], []
    for g, v in test.items():
        for x in v:
            pred = m.predict(x)
            days += list(pred == g)
            labels, counts = np.unique(pred, return_counts=True)
            plants.append(labels[np.argmax(counts)] == g)
    return {"plant_day": float(np.mean(days)), "plant": float(np.mean(plants)), "days": len(days), "plants": len(plants)}


def resampled(train: dict[str, list[np.ndarray]], test: dict[str, list[np.ndarray]], kind: str, n: int, reps: int = 30,
              seed: int = 0) -> dict:
    """Plant-day accuracy over ``reps`` random subsets of ``n`` generated plants per genotype."""
    rng = np.random.default_rng(seed)
    acc = []
    for r in range(reps):
        sub = {g: [v[i] for i in rng.choice(len(v), size=min(n, len(v)), replace=False)] for g, v in train.items()}
        acc.append(score(sub, test, kind, seed + r)["plant_day"])
    return {"mean": float(np.mean(acc)), "sd": float(np.std(acc)), "n": n, "reps": reps}
