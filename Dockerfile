FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

RUN useradd --create-home app
USER app

EXPOSE 8000
CMD ["uvicorn", "fraudshield.api:api", "--host", "0.0.0.0", "--port", "8000"]
