FROM python:3.13-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SECAL_ROOT=/app

COPY requirements.txt pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .

COPY app ./app
COPY params.yaml ./
# Artefacts produits par `dvc repro` (ou récupérés par `dvc pull`) avant la construction de l'image
COPY models ./models
COPY reports ./reports
COPY data/processed ./data/processed

EXPOSE 8000 8501
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
