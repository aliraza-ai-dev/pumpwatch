"""Rebuild the derived table from the UCI archive without extracting files."""
import sys
from pathlib import Path
from zipfile import ZipFile
import pandas as pd

ROOT = Path(__file__).resolve().parent
SENSORS = {"FS1": "flow", "PS1": "pressure", "EPS1": "power", "VS1": "vibration", "TS1": "temperature"}


def summarize(path):
    with ZipFile(path) as archive:
        labels = pd.read_csv(archive.open("profile.txt"), sep="\t", header=None)
        df = labels[[0, 2]].copy()
        df.columns = ["cooler", "grade"]
        df.insert(0, "cycle", df.index + 1)
        for sensor, name in SENSORS.items():
            samples = pd.read_csv(archive.open(sensor + ".txt"), sep="\t", header=None)
            if len(samples) != len(df) or samples.isna().any().any():
                raise ValueError(f"Invalid or incomplete sensor matrix: {sensor}")
            df[name] = samples.mean(axis=1)
            df[name + "_sd"] = samples.std(axis=1, ddof=0)
            del samples
    return df.round(6)


if __name__ == "__main__":
    summarize(sys.argv[1]).to_csv(ROOT / "data/cycles.csv", index=False)
