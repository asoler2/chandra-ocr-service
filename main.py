import os
import re
import sys
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from tqdm import tqdm
from chandra.model import InferenceManager
from chandra.input import load_file
from chandra.model.schema import BatchInputItem

from transformers.models.auto import modeling_auto as ma
from transformers.models.auto import configuration_auto as ca

# Ensure qwen3_5 is in the registry for everything else
if "qwen3_5" not in ma.MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES:
    ma.MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES["qwen3_5"] = "Qwen3_5ForConditionalGeneration"
if "qwen3_5" not in ca.CONFIG_MAPPING_NAMES:
    ca.CONFIG_MAPPING_NAMES["qwen3_5"] = "Qwen3_5Config"

from chandra.model import hf as chandra_hf

def patched_load_model():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, Qwen3_5ForConditionalGeneration
    from chandra.settings import settings
    
    kwargs = {
        "dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": True
    }
    if settings.TORCH_ATTN:
        kwargs["attn_implementation"] = "eager" # Force eager for diagnosis

    print(f"Patched loading {settings.MODEL_CHECKPOINT}...")
    try:
        # Try explicit load first since we KNOW it's Qwen 3.5
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            settings.MODEL_CHECKPOINT, **kwargs
        )
        print("Explicit Qwen 3.5 load successful.")
    except Exception as e:
        print(f"Explicit load failed: {e}. Falling back to AutoModel...")
        model = AutoModelForImageTextToText.from_pretrained(
            settings.MODEL_CHECKPOINT, **kwargs
        )
        
    model = model.eval()
    processor = AutoProcessor.from_pretrained(settings.MODEL_CHECKPOINT, trust_remote_code=True)
    processor.tokenizer.padding_side = "left"
    model.processor = processor
    return model

chandra_hf.load_model = patched_load_model

app = FastAPI(title="Chandra-2 OCR Service")

class OCRRequest(BaseModel):
    pdf_b64: str = None
    pdf_path: str = None
    pdf_name: str = None # Required if using pdf_b64
    target_dir: str = None
    show_progress: bool = False

class OCRService:
    def __init__(self, model_id="datalab-to/chandra-ocr-2"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading model {model_id} on {self.device}...")
        try:
            self.manager = InferenceManager(method='hf')
            print("Model manager initialized successfully.")
        except Exception as e:
            print(f"Error initializing model: {e}")
            raise e

    def process_pdf(self, pdf_path: str, target_dir: str, show_progress: bool = False):
        try:
            print(f"Processing pdf {pdf_path}")
            if not os.path.exists(pdf_path):
                raise Exception(f"File {pdf_path} not found")
            
            base_name = os.path.splitext(os.path.basename(pdf_path))[0]
            orig_dir = os.path.dirname(os.path.abspath(pdf_path))
                
            # If target_dir is absent, default to a dedicated folder next to the PDF
            if not target_dir:
                target_dir = os.path.join(orig_dir, base_name)
            
            os.makedirs(target_dir, exist_ok=True)
            img_dir = os.path.join(target_dir, f"{base_name}_images")
            os.makedirs(img_dir, exist_ok=True)
            
            md_path = os.path.join(target_dir, f"{base_name}.md")
                
            # Load images from PDF using chandra
            images = load_file(pdf_path, {})
            print(f"Loaded {len(images)} pages from PDF")
            
            if not images:
                return {"status": "error", "message": "No pages extracted from PDF"}
                
            # Truncate/initialize the markdown file
            with open(md_path, 'w', encoding='utf-8') as f:
                f.write("")

            # Process pages in chunks to avoid OOM for large PDFs
            chunk_size = 10
            pages_processed = 0
            
            pbar = tqdm(range(0, len(images), chunk_size), desc="OCR Progress", file=sys.stderr, disable=not show_progress)
            
            for i in pbar:
                chunk = images[i : i + chunk_size]
                if not show_progress:
                    print(f"Processing pages {i+1} to {min(i + chunk_size, len(images))}...")
                
                batch = [BatchInputItem(image=img, prompt_type="ocr_layout") for img in chunk]
                chunk_results = self.manager.generate(batch)
                
                if not chunk_results:
                    print(f"Warning: No results for chunk {i//chunk_size + 1}")
                    continue

                # Process and append results incrementally
                with open(md_path, 'a', encoding='utf-8') as f:
                    for idx_in_chunk, res in enumerate(chunk_results):
                        global_idx = i + idx_in_chunk
                        content = res.markdown
                        
                        # Fix image links to point to the images subdirectory
                        # Chandra often outputs ![img](img_name.png)
                        content = re.sub(r'!\[(.*?)\]\((.*?)\)', fr'![\1]({base_name}_images/\2)', content)
                        
                        f.write(content + "\n\n")
                        
                        # Save extracted images
                        if hasattr(res, 'images') and res.images:
                            for img_name, img_data in res.images.items():
                                try:
                                    img_path = os.path.join(img_dir, img_name)
                                    if not os.path.splitext(img_path)[1]:
                                        img_path += ".png"
                                    img_data.save(img_path)
                                except Exception as e:
                                    print(f"Failed to save image {img_name}: {e}")
                    f.flush()
                pages_processed += len(chunk_results)
                
            return {"status": "success", "markdown_path": md_path, "pages_processed": pages_processed}
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"OCR processing failed: {str(e)}")

# Initialize the OCR service globally
ocr_service = None

@app.on_event("startup")
async def startup_event():
    global ocr_service
    ocr_service = OCRService()

@app.post("/ocr")
async def ocr_endpoint(req: OCRRequest):
    import base64
    if not ocr_service:
        raise HTTPException(status_code=503, detail="OCR service not initialized")

    # Handle base64
    if req.pdf_b64:
        if not req.pdf_name:
            raise HTTPException(status_code=400, detail="pdf_name is required when using pdf_b64")
        try:
            pdf_data = base64.b64decode(req.pdf_b64)
            temp_pdf = f"/tmp/{req.pdf_name}.pdf"
            with open(temp_pdf, "wb") as f:
                f.write(pdf_data)
            pdf_path = temp_pdf
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 data: {e}")
    else:
        if not req.pdf_path:
            raise HTTPException(status_code=400, detail="Either pdf_b64 or pdf_path must be provided")
        pdf_path = req.pdf_path

    try:
        output_md = ocr_service.process_pdf(pdf_path, req.target_dir, req.show_progress)
        return {"status": "success", "output_path": output_md}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    return {"status": "healthy", "device": ocr_service.device if ocr_service else "unknown"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8004)
