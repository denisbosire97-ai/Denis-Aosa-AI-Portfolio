# Production Deployment Guide — NewsBot 2.0

## Option 1: Streamlit Community Cloud
1. Connect `denisbosire97-ai/Denis-Aosa-AI-Portfolio` in Streamlit Cloud.
2. Set Main file path to `ITAI2373-NewsBot-Final/streamlit_app.py`.

## Option 2: Dockerized Flask Microservice
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && python -m spacy download en_core_web_sm
COPY . .
EXPOSE 5000
CMD ["python", "app.py"]
```
