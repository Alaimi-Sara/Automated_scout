FROM python:3.10-slim
WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc g++ build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV GIT_PYTHON_REFRESH=quiet
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]