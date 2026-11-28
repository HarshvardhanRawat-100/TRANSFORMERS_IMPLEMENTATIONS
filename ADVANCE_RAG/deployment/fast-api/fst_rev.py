from fastapi import FastAPI , Path , HTTPException , Query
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
def view_patient(patient_id:str = Path(...,description='ID of patient',example='P001 or P002')):
    
    data = load_data()
    if patient_id in data :
        return data[patient_id]
    
    raise HTTPException(status_code=404,detail='Patient not here man , wrong address')

@app.get('/sort')
def sort_patients(sort_by:str = Query(...,description="Sort on the basis of H , W , BMI") , order:str=Query(description='sort in asc or desc')):
    valid_fields = ['height','weight','bmi','asc','desc']
    
    data = load_data()
    if sort_by not in valid_fields :
        raise HTTPException(status_code=400,detail='select from valid_fields')
    
    if order not in valid_fields :
        raise HTTPException(status_code=400,detail='select asc or desc')
    
    sort_order = True if order=='desc' else False
    sorted_data = sorted(data.values(),key=lambda x: x.get(sort_by,0),reverse=sort_order)

    return sorted_data

