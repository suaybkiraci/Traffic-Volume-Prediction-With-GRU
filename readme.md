to use this projet compile in this order ->
Plan:
    -Data analysis  (load_data.py)
    -Data preprocessing  (preprocessing.py)
    -model training (train.py)
    -test and evaluation (test.py)
    -fastAPI deployment (api.py)
    -fastAPI testing (test_api.py)
    -streamlit app (app.py)

and run commands below

create a virtual environment

python -m venv venv  

pip install -r requirements.txt 

uvicorn api:app --reload

streamlit run app.py