from fastapi import FastAPI , Path
import json

app = FastAPI()

def load_data() : 
    with open('patients.json','r') as f :
        data = json.load(f)

    return data

@app.get("/")
def h():
    return {"DO YOUR WORK"}

@app.get('/view')
def view():
    data = load_data()

    return data

@app.get('/patient/{patient_id}')
def view_patient(patient_id:str):
    
    data = load_data()
    if patient_id in data :
        return data[patient_id]
    
    return {'error':"you got error mate"}
