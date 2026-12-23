FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY app ./app
# Put the unzipped model in models/safespace_distilbert before building, or mount it at run time.
COPY models ./models
ENV SAFESPACE_MODEL_DIR=/app/models/safespace_distilbert SAFESPACE_DB_PATH=/app/data/safespace.db
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
