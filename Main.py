import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from pymongo import MongoClient
from passlib.context import CryptContext

# 0. SETUP
warnings.filterwarnings("ignore")
app = FastAPI(title="VetAI Clinical System v4.0 - 91% Precision")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. DATABASE CONNECTION
client = MongoClient("mongodb://localhost:27017/")
db = client["VetAI_System"]
users_col = db["users"]
tokens_col = db["tokens"]

# 2. SECURITY
pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")

# 3. LOAD AI BRAIN ARTIFACTS
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BRAIN_DIR = os.path.join(BASE_DIR, "Brain_Files")

try:
    model = joblib.load(os.path.join(BRAIN_DIR, 'vet_ai_model.pkl'))
    scaler = joblib.load(os.path.join(BRAIN_DIR, 'vitals_scaler.pkl'))
    le_animal = joblib.load(os.path.join(BRAIN_DIR, 'animal_encoder.pkl'))
    le_breed = joblib.load(os.path.join(BRAIN_DIR, 'breed_encoder.pkl'))
    le_target = joblib.load(os.path.join(BRAIN_DIR, 'disease_encoder.pkl'))
    tfidf = joblib.load(os.path.join(BRAIN_DIR, 'symptom_binarizer.pkl')) 
    
    with open(os.path.join(BRAIN_DIR, 'veterinary_knowledge.json'), 'r') as f:
        vet_kb = json.load(f)
    print("✅ AI Brain Integrated: High-Precision Refinement Logic Active.")
except Exception as e:
    print(f"❌ CRITICAL ERROR LOADING BRAIN: {e}")

# 4. DATA SCHEMAS
class UserAuth(BaseModel):
    fullName: str; vetId: str; password: str; role: str; email: str

class UserLogin(BaseModel):
    vetId: str; password: str

class TokenCreate(BaseModel):
    petName: str; ownerName: str; species: str; breed: str
    age: int; gender: str; weight: float; temp: float; 
    duration: int; heartRate: int; consultDate: str 

class DiagnosisRequest(BaseModel):
    tokenId: str
    symptomsText: str
    answeredSymptoms: List[str] = Field(default_factory=list)

# --- 5. AUTHENTICATION (UNTOUCHED) ---

@app.post("/register")
async def register(user: UserAuth):
    if users_col.find_one({"vetId": user.vetId}):
        raise HTTPException(status_code=400, detail="ID already registered")
    hashed_pwd = pwd_context.hash(user.password)
    users_col.insert_one({**user.dict(), "password": hashed_pwd})
    return {"message": "Success"}

@app.post("/login")
async def login(user: UserLogin):
    db_user = users_col.find_one({"vetId": user.vetId})
    if not db_user or not pwd_context.verify(user.password, db_user["password"]):
        raise HTTPException(status_code=401, detail="Invalid Credentials")
    return {"name": db_user["fullName"], "role": db_user["role"]}

# --- 6. STAFF MODULE (Updated for Daily Stats) ---

@app.post("/issue-token")
async def issue_token(data: TokenCreate):
    count_today = tokens_col.count_documents({"consultDate": data.consultDate})
    new_token_id = str(1001 + count_today)
    token_doc = {**data.dict(), "tokenId": new_token_id, "status": "Waiting", "registeredAt": datetime.now()}
    tokens_col.insert_one(token_doc)
    return {"tokenId": new_token_id}

@app.get("/get-queue")
async def get_queue():
    # Filter by TODAY's date string
    today = datetime.now().strftime("%Y-%m-%d")
    
    waiting = list(tokens_col.find(
        {"status": "Waiting", "consultDate": today}, 
        {"_id": 0}
    ).sort("tokenId", 1))
    
    completed = list(tokens_col.find(
        {"status": "Completed", "consultDate": today}, 
        {"_id": 0}
    ).sort("finishedAt", -1))
    
    return {"waiting": waiting, "completed": completed}

# --- 7. DOCTOR MODULE (Updated for 91% Logic) ---

def engineer_clinical_signals(pet, combined_symptoms):
    """ Corrected: Matches the 6-feature Scaler and log-duration training logic """
    SPECIES_BASES = {
        'dog': {'temp': 39.2, 'hr': 100}, 'cat': {'temp': 39.2, 'hr': 140},
        'cow': {'temp': 39.3, 'hr': 60}, 'horse': {'temp': 38.5, 'hr': 40},
        'sheep': {'temp': 39.9, 'hr': 75}, 'goat': {'temp': 39.9, 'hr': 80},
        'pig': {'temp': 39.5, 'hr': 75}, 'rabbit': {'temp': 39.5, 'hr': 140}
    }
    
    spec = pet['species'].lower().strip()
    breed = pet['breed'].lower().strip()
    base = SPECIES_BASES.get(spec, {'temp': 39.0, 'hr': 80})
    
    # 1. FOCUS SIGNALS
    fever_signal = pet['temp'] - base['temp']
    hr_signal = pet['heartRate'] - base['hr']
    # SEVERITY INDEX: Match Training (fever * log of duration)
    severity_idx = fever_signal * np.log1p(pet['duration'])
    
    # 2. CATEGORICAL ENCODING
    try:
        animal_id = le_animal.transform([spec])[0]
        breed_id = le_breed.transform([breed])[0]
    except:
        animal_id = 0; breed_id = 0 # Fallback
    
    gender_id = 1 if pet['gender'].lower() == 'female' else 0

    # 3. SCALE NUMERIC FEATURES (Exactly 6 columns in this order)
    vitals_raw = np.array([[
        fever_signal, 
        hr_signal, 
        severity_idx, 
        pet['duration'], 
        pet['weight'], 
        pet['age']
    ]])
    vitals_scaled = scaler.transform(vitals_raw)

    # 4. TF-IDF SYMPTOMS (Phrase Protected)
    # Join with underscores: ["loss of appetite"] -> "loss_of_appetite"
    symptom_string = " ".join([s.replace(" ", "_").lower() for s in combined_symptoms])
    symptom_vector = tfidf.transform([symptom_string]).toarray()

    # 5. MERGE ALL
    final_features = np.hstack(([animal_id, breed_id, gender_id], vitals_scaled[0], symptom_vector[0]))
    return final_features.reshape(1, -1)

@app.post("/diagnose")
async def diagnose(req: DiagnosisRequest):
    try:
        pet = tokens_col.find_one({"tokenId": req.tokenId})
        if not pet: raise HTTPException(status_code=404, detail="Session Expired")

        # 1. NLP: Extract phrases from text (look for "loss of appetite" matches)
        all_vocab = tfidf.get_feature_names_out()
        found_in_text = []
        for s in all_vocab:
            clean_phrase = s.replace("_", " ")
            if clean_phrase.lower() in req.symptomsText.lower():
                found_in_text.append(clean_phrase)
        
        # 2. COMBINE typed and answered symptoms
        combined_symptoms = list(set(found_in_text + req.answeredSymptoms))
        
        # 3. AI PREDICTION (Top 3)
        X_input = engineer_clinical_signals(pet, combined_symptoms)
        probs = model.predict_proba(X_input)[0]
        top3_idx = np.argsort(probs)[-3:][::-1]
        
        predictions = []
        for idx in top3_idx:
            predictions.append({
                "disease": str(le_target.classes_[idx]),
                "confidence": float(round(probs[idx] * 100, 2))
            })

        # 4. REFINEMENT LOGIC (Question Loop)
        top_disease = predictions[0]['disease']
        follow_up_question = None; suggested_symptom = None
        
        kb_entry = next((item for item in vet_kb if item["disease"] == top_disease), None)
        
        if kb_entry and len(req.answeredSymptoms) < 4:
            typical = kb_entry['typical_symptoms']
            # Find symptoms not confirmed yet
            remaining = [s for s in typical if s.lower() not in [cs.lower() for cs in combined_symptoms]]
            
            if remaining:
                suggested_symptom = remaining[0]
                follow_up_question = f"Based on {top_disease} markers, does the animal show '{suggested_symptom}'?"

        return {
            "predictions": predictions,
            "refinement": {
                "question": follow_up_question,
                "symptom": suggested_symptom,
                "step": len(req.answeredSymptoms) + 1,
                "isComplete": len(req.answeredSymptoms) >= 4 or follow_up_question is None
            }
        }

    except Exception as e:
        print(f"❌ DIAGNOSIS ERROR: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/finalize/{token_id}")
async def finalize(token_id: str):
    tokens_col.update_one(
        {"tokenId": token_id}, 
        {"$set": {"status": "Completed", "finishedAt": datetime.now()}}
    )
    return {"message": "Success"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
