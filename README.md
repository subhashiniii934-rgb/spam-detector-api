# Real-Time ML Inference REST API - Spam Detector

## Architecture
SMS -> Clean Text -> TF-IDF (5000 features) -> Deep Neural Network (128-64-32) -> Spam/Ham

## Run Locally
pip install -r requirements.txt
uvicorn app:app --reload

## Docker
docker build -t spam-api .
docker run -p 8000:8000 spam-api

## API
POST /predict
Body: {"message": "You won FREE prize"}
Response: {"prediction": "spam", "spam_probability": 0.99}

## Results
Model: Deep Neural Network
Dataset: SMS Spam Collection (5572 messages)
Test Accuracy: 98.65%
