# Chandra-2 OCR Service

This project wraps [Chandra-ocr-2](https://huggingface.co/datalab-to/chandra-ocr-2) from Hugging Face and makes it available as a general-purpose local service via Docker. It is designed to convert PDF files into high-quality Markdown, preserving layout and extracting images/tables automatically.

## Features
- **PDF to Markdown**: Full page processing using the `ocr_layout` model.
- **Image Extraction**: Figures, charts, and tables are extracted into a separate directory and referenced in the markdown.
- **Local Service**: Runs as a FastAPI service inside a Docker container with GPU acceleration.

## Getting Started

### Prerequisites
- Docker and Docker Compose
- NVIDIA Container Toolkit (for GPU support)
- Hugging Face Token (with access to `datalab-to/chandra-ocr-2`)

### 1. Configuration
The service uses environment variables defined in `docker-compose.yml`:
- `HF_TOKEN`: Your Hugging Face API token.
- `MODEL_ID`: The Hugging Face model ID (default: `datalab-to/chandra-ocr-2`).

Ensure your local paths are correctly mapped in the `volumes` section of `docker-compose.yml` so the container can access your PDF files and write the output.

### 2. Run the Service
```bash
docker compose up -d --build
```

The service will be available at `http://localhost:8004`. Note that the initial startup may take a few minutes as it downloads and loads the model weights (approx. 10GB).

## API Usage

### OCR Endpoint
Convert a PDF to markdown by sending a POST request to `/ocr`.

**Payload Schema:**
- `pdf_path` (string, optional): Absolute path to the PDF file (must be accessible within the container volumes).
- `pdf_b64` (string, optional): Base64 encoded string of the PDF content (alternative to `pdf_path`).
- `pdf_name` (string, required if using `pdf_b64`): The name of the PDF file (used for naming output files).
- `target_dir` (string, optional): Directory where the output will be saved.
- `show_progress` (boolean, optional): Set to `true` to enable a progress bar in the service logs. Defaults to `false`.

**Example (Local Path):**
```bash
curl -X POST http://localhost:8004/ocr \
  -H "Content-Type: application/json" \
  -d '{"pdf_path": "/home/grisctan/crux/workspace/ocr/test/pdf/Diversifying-Alternatives.pdf", "show_progress": true}'
```

**Example (Base64 Upload):**
```bash
# Example with a base64 string
curl -X POST http://localhost:8004/ocr \
  -H "Content-Type: application/json" \
  -d '{"pdf_b64": "JVBER...", "pdf_name": "MyDocument", "show_progress": true}'
```

## Progress Monitoring

When processing larger documents, you can monitor the real-time progress of the OCR engine:
1. Include `"show_progress": true` in your API request payload.
2. Follow the container logs in a separate terminal:
   ```bash
   docker logs -f chandra-ocr-service
   ```
The progress bar will show the current page being processed out of the total page count.

### Health Check
Monitor the service status and verify GPU engagement:
```bash
curl http://localhost:8004/health
```

## Output Structure
Upon successful processing, the service creates:
1. `{filename}.md`: The converted markdown content.
2. `{filename}_images/`: A directory containing all extracted images (figures, tables, etc.) referenced in the markdown.

## Implementation Notes
- **Hardware Acceleration**: The service is configured for **RTX 4090** deployment using CUDA 13.1.
- **Inference Mode**: Uses the `eager` attention path for maximum stability across different GPU drivers.
- **OOM Protection**: The model requires ~13GB of VRAM. Shared memory (`shm_size`) is set to 16GB in `docker-compose.yml` to prevent kernel overflows during complex layout processing.
