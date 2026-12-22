FROM python:3.12-slim
WORKDIR /app
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/app ./app
COPY backend/data/arxiv_papers.json ./data/arxiv_papers.json
COPY dataset/arxiv_metadata_subset.csv ./data/arxiv_metadata_subset.csv
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
