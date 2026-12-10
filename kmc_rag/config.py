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
    ocr_langs: str = os.getenv("OCR_LANGS", "nep+eng")
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
    embed_dim: int = int(os.getenv("EMBED_DIM", "1024"))
    base_url: str = "https://kathmandu.gov.np"
    user_agent: str = "kmc-rag/0.1 (personal research project; polite crawler)"


settings = Settings()
