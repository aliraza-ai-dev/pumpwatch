import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, fbeta_score

FEATURES = ["flow", "flow_sd", "pressure", "pressure_sd", "power",
            "power_sd", "vibration", "vibration_sd", "temperature", "temperature_sd"]


def prepare(raw):
    if not raw.cycle.is_unique or raw.isna().any().any():
        raise ValueError("Check duplicate cycle keys and missing values")
    if not raw.grade.isin([0, 1, 2]).all() or not raw.cooler.isin([3, 20, 100]).all():
        raise ValueError("Unknown condition code")
    if not np.isfinite(raw[FEATURES]).all().all():
        raise ValueError("Invalid sensor reading")
    return raw.assign(leak=(raw.grade > 0).astype(int))


def split(df):
    return tuple(df[df.cooler == level].copy() for level in (3, 20, 100))


def candidates():
    return {
        "Logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=5, random_state=42)
    }


def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0),
                F2=fbeta_score(y, pred, beta=2, zero_division=0))


def select(train, valid):
    models = candidates()
    trials = []
    for name, model in models.items():
        model.fit(train[FEATURES], train.leak)
        scores = model.predict_proba(valid[FEATURES])[:, 1]
        for threshold in [0.2, 0.35, 0.5, 0.65, 0.8]:
            stats = metrics(valid.leak, scores >= threshold)
            trials.append(dict(model=name, threshold=threshold, **stats))
    ranking = pd.DataFrame(trials).sort_values(
        ["F2", "FP", "threshold"], ascending=[False, True, False], kind="stable")
    best = ranking.iloc[0]
    return models[best.model], ranking
