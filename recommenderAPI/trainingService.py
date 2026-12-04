# Sources
# [FAST]      Howard, J. (2022). Practical Deep Learning for Coders [Online course], fast.ai. https://course.fast.ai/
#             Lesson 7: training DotProductBias. Lesson 2: saving a trained model with learn.export().
# [HE]        He, X. et al. (2017). Neural Collaborative Filtering. WWW '17.
#             ItemPop baseline: games ranked by number of owners (non-personalised)

from pathlib import Path
import sys
import json
import pandas as pd
from datetime import datetime

# find and import attributes from collab.py
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "ml"))
from rec.collab import USER, GAME, makeDLs, trainDotProductBias, rmse

DATA_DIR = ROOT / "data" / "prepared" # folder with prepared .csv files
MODEL_DIR = ROOT / "models" # trained models to be saved here
VERSIONS_FILE = MODEL_DIR / "versions.json" # list of every ModelVersion

ids = {USER: str, GAME: str} # ids read as strings to match collab.py

class ModelVersion:
    def __init__(self, version, path, timestamp, rmse):    
        self.version = version
        self.path = path
        self.timestamp = timestamp
        self.rmse = rmse

class TrainingService:
    def history(self):
        if not VERSIONS_FILE.exists():
            return []
        return json.loads(VERSIONS_FILE.read_text())

    # returns the best model version based on the lowest RMSE
    def best(self):
        history = self.history()
        if not history:
            return None
        best = history[0]
        for version in history:
            if version["rmse"] < best["rmse"]:
                best = version
        return ModelVersion(best["version"], best["path"], best["timestamp"], best["rmse"])

    def train(self):

        # train DotProductBias on the engagement ratings [FAST]
        ratings = pd.read_csv(DATA_DIR / "engagement.csv", dtype=ids)
        learn = trainDotProductBias(makeDLs(ratings))

        # save trained model [FAST]
        history = self.history()
        number = len(history) + 1
        version = ModelVersion(number, f"model_v{number}.pkl", datetime.now().isoformat(timespec="seconds"), round(rmse(learn), 3))
        MODEL_DIR.mkdir(exist_ok=True)
        learn.export(MODEL_DIR / version.path)
        VERSIONS_FILE.write_text(json.dumps(history + [vars(version)], indent=2)) # vars() turns model obj into dictionary for json

        # popularity baseline: games ranked by number of owners [HE]
        owned = pd.read_csv(DATA_DIR / "owned.csv", dtype=ids)
        owned[GAME].value_counts().to_csv(MODEL_DIR / "popularity.csv")

        return version

if __name__ == "__main__":
    version = TrainingService().train()
    print(f"Trained model v{version.version}, saved as {MODEL_DIR / version.path}, RMSE={version.rmse}")
