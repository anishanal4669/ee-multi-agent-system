FROM python:3.12-slim

LABEL maintainer="ee-multi-agent-system"
LABEL description="Enterprise AI Governance Multi-Agent System"

WORKDIR /app

# System deps (needed for some NLP / Presidio packages)
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc libpq-dev && \
    rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Application code
COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
