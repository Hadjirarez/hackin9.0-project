
from typing import List
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
 
clf = joblib.load("fire_classifier.joblib")
reg = joblib.load("fire_days_regressor.joblib")
 
FEATURES = ["code", "month", "population", "temp_max_c", "humidity_pct", "wind_max_ms", "rain_mm"]
SHARE_AFFECTED = 0.05
KG_PER_DAY = {"wheat": 0.5, "potatoes": 0.2, "pulses": 0.08}
 
class WilayaInput(BaseModel):
    wilaya: str
    code: int
    month: int
    population: int
    temp_max_c: float
    humidity_pct: float
    wind_max_ms: float
    rain_mm: float
 
app = FastAPI()
 
@app.post("/predict")
def predict(items: List[WilayaInput]):
    df = pd.DataFrame([i.model_dump() for i in items])
    prob = clf.predict_proba(df[FEATURES])[:, 1]
    days = reg.predict(df[FEATURES])
    out = []
    for i, row in df.iterrows():
        r = {"wilaya": row["wilaya"],
             "fire_probability": round(float(prob[i]), 3),
             "days_if_fire": round(float(days[i]), 1)}
        for food, kg in KG_PER_DAY.items():
            r[food + "_tonnes"] = round(row["population"] * SHARE_AFFECTED * kg * days[i] * prob[i] / 1000, 1)
        out.append(r)
    return out
