FROM python:3.10-slim
WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    unixodbc-dev \
    gcc g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
ENV GIT_PYTHON_REFRESH=quiet

# ✅ Lance uniquement le chatbot API — pas main.py
CMD ["uvicorn", "chatbot_api:app", "--host", "0.0.0.0", "--port", "8000"]