import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "postgresql://kmc:kmc@localhost:5433/kmc_rag")
    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    request_delay: float = float(os.getenv("REQUEST_DELAY", "2.0"))
    tesseract_cmd: str = os.getenv("TESSERACT_CMD", "")
    # Nepali only by default: adding eng makes Tesseract read Devanagari digits
    # as Latin letters (२०८३ -> "RORR").
    ocr_langs: str = os.getenv("OCR_LANGS", "nep")
    # Folder with tessdata_best models (scripts/install_tessdata_best.sh); empty = system default
    tessdata_dir: str = os.getenv("TESSDATA_DIR", "")
    # OCR engine: tesseract (CPU) or surya (GPU, optional extra)
    ocr_engine: str = os.getenv("OCR_ENGINE", "tesseract")
    # Cap OCR'd pages per PDF so a 200-page budget book doesn't stall a small server
    ocr_max_pages: int = int(os.getenv("OCR_MAX_PAGES", "20"))
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
    embed_dim: int = int(os.getenv("EMBED_DIM", "1024"))
    # "" = auto (CUDA if available). Use "cpu" on the worker if Surya's vLLM holds the GPU.
    embed_device: str = os.getenv("EMBED_DEVICE", "")
    base_url: str = "https://kathmandu.gov.np"
    user_agent: str = "kmc-rag/0.1 (personal research project; polite crawler)"


settings = Settings()
