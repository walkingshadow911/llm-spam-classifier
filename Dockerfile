# SpamGPT in a container: Streamlit UI + GPT-style classifier, CPU only.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf-cache

WORKDIR /app

# 1. Dependencies first, so code changes don't reinstall them (layer caching).
#    CPU-only torch keeps the image ~1 GB smaller than the default CUDA build.
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt

# 2. Bake the model weights into the image, so the container starts fast and works offline.
RUN python -c "from huggingface_hub import hf_hub_download; \
hf_hub_download(repo_id='sakshi-911/spam-classifier', filename='spam_classifier.pth', repo_type='model')"

# 3. App code last: it changes most often.
COPY app.py upload.py ./
COPY functions ./functions
COPY model ./model
COPY model_config ./model_config

# Run as a normal user, not root.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
