FROM nvcr.io/nvidia/pytorch:26.01-py3

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_ID=datalab-to/chandra-ocr-2 \
    MAX_JOBS=4

# Install system dependencies
RUN sed -i 's/archive.ubuntu.com/mirrors.edge.kernel.org/g' /etc/apt/sources.list && \
    apt-get clean && \
    apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    cmake \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip
RUN pip install huggingface-hub

# Pre-download model weights and tokenizer (Protect Cache)
ARG HF_TOKEN
RUN python3 -c "import os; from huggingface_hub import snapshot_download; \
    token = os.environ.get('HF_TOKEN'); \
    token = token if token and not token.startswith('$') else None; \
    snapshot_download('datalab-to/chandra-ocr-2', token=token)"

RUN pip install ninja packaging wheel
RUN pip install --no-build-isolation flash-attn causal-conv1d
# Install Flash Linear Attention from source to ensure all ops are built
RUN git clone https://github.com/fla-org/flash-linear-attention.git /tmp/fla && \
    cd /tmp/fla && \
    pip install . && \
    rm -rf /tmp/fla
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install git+https://github.com/huggingface/transformers.git git+https://github.com/huggingface/accelerate.git
RUN pip install --no-deps chandra-ocr[hf]==0.2.0

# Patch chandra-ocr library to trust remote code
RUN sed -i 's/from_pretrained(settings.MODEL_CHECKPOINT,/from_pretrained(settings.MODEL_CHECKPOINT, trust_remote_code=True, /g' /usr/local/lib/python3.12/dist-packages/chandra/model/hf.py && \
    sed -i 's/AutoProcessor.from_pretrained(settings.MODEL_CHECKPOINT)/AutoProcessor.from_pretrained(settings.MODEL_CHECKPOINT, trust_remote_code=True)/g' /usr/local/lib/python3.12/dist-packages/chandra/model/hf.py

# Copy application code
COPY main.py .

# Expose FastAPI port
EXPOSE 8004

# Start the application
CMD ["python", "main.py"]
