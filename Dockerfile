FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GOOGLE_GENAI_USE_VERTEXAI=FALSE

WORKDIR /app
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY docs/index.html docs/styles.css docs/app.js ./docs/
ENV PYTHONPATH=/app/src

# GEMINI_API_KEY is injected at runtime (Secret Manager); it is never baked into the image.
ENTRYPOINT ["python", "-m", "latam_podcast.runner"]
