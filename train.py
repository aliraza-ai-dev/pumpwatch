import json
import joblib
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from collect import ROOT
from pipeline import FEATURES, prepare, split, metrics, select


def run():
    df = prepare(pd.read_csv(ROOT / "data/cycles.csv"))
    train, valid, test = split(df)
    model, ranking = select(train, valid)
    top = ranking.iloc[0]
    scores = model.predict_proba(test[FEATURES])[:, 1]
    pred = scores >= top.threshold
    report = dict(model=top.model, threshold=float(top.threshold),
                  average_precision=average_precision_score(test.leak, scores),
                  roc_auc=roc_auc_score(test.leak, scores), **metrics(test.leak, pred))
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    ranking.to_csv(folder / "validation.csv", index=False)
    (folder / "metrics.json").write_text(json.dumps(report, indent=2))
    test.assign(score=scores, flag=pred.astype(int)).to_csv(folder / "holdout.csv", index=False)
    joblib.dump((model, report["threshold"]), folder / "model.joblib")
    rows = test.assign(score=scores)[["cycle", "grade", "score", "flow", "pressure"]]
    template = (ROOT / "template.html").read_text()
    html = template.replace("__RUNS__", json.dumps(rows.values.tolist()))
    html = html.replace("__THRESHOLD__", str(report["threshold"])).replace("__MODEL__", top.model)
    (ROOT / "web").mkdir(exist_ok=True)
    (ROOT / "web/index.html").write_text(html, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    run()
