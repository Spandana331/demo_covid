import joblib
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np

# ✅ Load the trained model safely
try:
    data = joblib.load("C:\\Users\\Bayyapu spandana\\OneDrive\\문서\\DEMO-COVID\\source\\ml_source\\covid_diag.pkl")
except Exception as e:
    print("❌ Error loading model:", e)
    data = None

# ✅ Define input schema with correct type hints
class inp_data(BaseModel):
    Age: int
    Gender: int
    Fever: int
    Cough: int
    Fatigue: int
    Breathlessness: int
    Comorbidity: int
    Stage: int
    Type: int
    Tumor_Size: float

# ✅ Initialize FastAPI app
app = FastAPI()

@app.get("/")
def root_msg():
    return {"Message": "Welcome to Karikalan Magic Show 🎩✨"}

@app.post("/predict")
def prediction(Data: inp_data):
    if data is None:
        return {"Error": "Model not loaded properly."}
    
    # ✅ Convert input to NumPy array
    inp = np.array([[Data.Age, Data.Gender, Data.Fever, Data.Cough,
                     Data.Fatigue, Data.Breathlessness, Data.Comorbidity,
                     Data.Stage, Data.Type, Data.Tumor_Size]])
    
    try:
        prdd = data.predict(inp)[0]
        return {"Prediction": prdd}
    except Exception as e:
        return {"Error": str(e)}