from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Paths for Phase 2
DB_PATH: Path = Path("data/db/legal_assistant.db")
VECTOR_DIR: Path = Path("data/vector")

# Chroma collection
VECTOR_COLLECTION: str = "legal_chunks"

# Embedding defaults
EMBED_DEFAULT_MODE: str = "local"  # or "openai"
EMBED_LOCAL_MODEL: str = "intfloat/multilingual-e5-base"
EMBED_BATCH_SIZE: int = 64
EMBED_NORMALIZE: bool = True

DOCX_INPUT = RAW_DIR / "Part2_Legals.docx"
OUT_INDIVIDUAL = PROCESSED_DIR / "individual_laws.json"
OUT_DOCUMENTS = PROCESSED_DIR / "documents.json"
OUT_METADATA = PROCESSED_DIR / "metadata.json"
OUT_CHUNKS = PROCESSED_DIR / "chunks.json"
OUT_REPORT = PROCESSED_DIR / "processing_report.json"

# chunking params
CHUNK_MAX = 1000
CHUNK_MIN = 200
CHUNK_OVERLAP = 100
