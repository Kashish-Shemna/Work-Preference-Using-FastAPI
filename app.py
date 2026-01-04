from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import pickle

app = FastAPI(title="Hybrid Work Preference Predictor")

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Input schema
class EmployeeInput(BaseModel):
    AgeGroup: str
    Department: str
    JobLevel: str
    CommuteTime: str
    TeamSize: str
    PersonalityCluster: str
    MeetingsPerWeek: str
    ManagerSupport: str
    TaskIndependence: str

@app.get("/")
def home():
    return {"message": "FastAPI is running"}

@app.post("/predict")
def predict(data: EmployeeInput):
    df = pd.DataFrame([data.dict()])
    prediction = model.predict(df)[0]
    return {"WorkModePreference": prediction}

#to run the model, type 'uvicorn app:app --reload' on terminal
#the link will open, just add '/docs' at the end of the link