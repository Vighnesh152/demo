# FetalAI

A machine learning project to predict and monitor fetal health using CTG data.

## Setup

1. Download the dataset from Kaggle: Search for "Fetal Health Classification" and download fetal_health.csv to the `dataset/` folder.

2. Install dependencies: `pip install pandas scikit-learn matplotlib seaborn joblib flask`

3. Train the model: Run `python backend/train_model.py`

4. Start the backend: Run `python backend/app.py`

5. Open `frontend/index.html` in a browser to use the predictor.

## Project Structure

- `dataset/`: Contains the fetal_health.csv dataset
- `backend/`: Contains train_model.py, app.py, and the trained model fetal_model.pkl
- `frontend/`: Contains index.html for the web interface