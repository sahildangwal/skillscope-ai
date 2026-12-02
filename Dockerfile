# syntax=docker/dockerfile:1.7
# One image for the API and the dashboard (same code, different command); see docker-compose.yml.
#
#   docker compose build
#
# Behind a TLS-intercepting proxy, pass the proxy as a build argument and its CA certificate as a build
# secret (used only during the build, never stored in the image):
#   docker build --secret id=extra_ca,src=/path/to/ca.crt --build-arg HTTPS_PROXY=http://proxy:3128 \
#                -t skillscope-ai:latest .

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/opt/models/huggingface \
    HF_HUB_DISABLE_XET=1 \
    NLTK_DATA=/opt/models/nltk_data

# No system packages are needed: the PyTorch and FAISS wheels bundle their OpenMP runtime, and the
# health checks use Python (docker/healthcheck.py).
WORKDIR /app

# CPU-only PyTorch first: the default wheel pulls ~4 GB of CUDA libraries this app never uses.
COPY requirements.txt .
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -f /run/secrets/extra_ca ]; then export PIP_CERT=/run/secrets/extra_ca; fi; \
    pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

# Language data and models, baked in so the containers start without downloads.
# Set --build-arg BAKE_MODELS=0 to skip the two transformer models (~170 MB); they then download on first use.
ARG BAKE_MODELS=1
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -f /run/secrets/extra_ca ]; then \
      export PIP_CERT=/run/secrets/extra_ca SSL_CERT_FILE=/run/secrets/extra_ca REQUESTS_CA_BUNDLE=/run/secrets/extra_ca; \
    fi; \
    if [ -n "$HTTPS_PROXY" ]; then export NLTK_ALLOW_PROXIED_URLOPEN=1; fi; \
    python -m spacy download en_core_web_sm \
 && python -m nltk.downloader -d "$NLTK_DATA" stopwords \
 && if [ "$BAKE_MODELS" = "1" ]; then python -c "\
from sentence_transformers import CrossEncoder, SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2', device='cpu')"; fi \
 && chmod -R a+rX /opt/models
# With the models baked in, never contact the Hugging Face Hub at run time (without this, every model load
# first tries the network and, where there is none, retries for about 30 s).
ENV HF_HUB_OFFLINE=${BAKE_MODELS}

COPY alembic.ini pyproject.toml ./
COPY .streamlit ./.streamlit
COPY backend ./backend
COPY frontend ./frontend
COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
COPY docker/healthcheck.py /usr/local/bin/healthcheck.py

# Run as an unprivileged user. /app/data is a volume (datasets, embeddings, indexes).
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /app/data \
 && chown -R app:app /app/data \
 && chmod +x /usr/local/bin/entrypoint.sh
USER app

EXPOSE 8000 8501
ENTRYPOINT ["entrypoint.sh"]
CMD ["api"]
