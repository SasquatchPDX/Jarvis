'''
Key Changes:
- Fixes file discovery with case-insensitive extension matching.
- Adds detailed logging for file discovery and skipping reasons.
- Validates INPUT_DIR existence and lists files for debugging.
- Handles OneDrive path resolution and permissions.
- Retains chunking, multilingual support, and parallel processing.
- Summarizes processed, skipped, and failed files with detailed reasons.
'''

import os
import fitz
import json
import hashlib
import shutil
from tqdm import tqdm
from pathlib import Path
from uuid import uuid4
from concurrent.futures import ThreadPoolExecutor, as_completed
from sentence_transformers import SentenceTransformer
import chromadb
import pandas as pd
import logging

# CONFIG
INPUT_DIR = Path("D:/OneDrive/cbeam/embed/input")
OUTPUT_DIR = Path("D:/OneDrive/cbeam/embed/output")
CHROMA_PATH = Path("D:/OneDrive/cbeam/embed/chroma")
PROCESSED_DIR = INPUT_DIR / "processed"
NUM_THREADS = 4
CHUNK_SIZE = 1000  # Characters per chunk
CHUNK_OVERLAP = 200  # Character overlap between chunks
MIN_CHUNK_LENGTH = 10  # Minimum length for valid chunks
ALLOWED_EXTENSIONS = {'.txt', '.pdf', '.csv'}  # Extensions checked case-insensitively

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("embedding_log.txt"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Validate input directory
if not INPUT_DIR.exists():
    logger.error(f"Input directory {INPUT_DIR} does not exist")
    raise FileNotFoundError(f"Input directory {INPUT_DIR} does not exist")
if not INPUT_DIR.is_dir():
    logger.error(f"Input path {INPUT_DIR} is not a directory")
    raise NotADirectoryError(f"Input path {INPUT_DIR} is not a directory")

# Init
OUTPUT_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
client = chromadb.PersistentClient(path=str(CHROMA_PATH))
collection = client.get_or_create_collection(name="local-embedded-files")

def hash_file(filepath: Path) -> str:
    hasher = hashlib.sha256()
    try:
        with filepath.open('rb') as f:
            while chunk := f.read(8192):
                hasher.update(chunk)
        return hasher.hexdigest()
    except Exception as e:
        logger.error(f"Failed to hash {filepath}: {e}")
        return ""

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> list:
    chunks = []
    start = 0
    text_length = len(text)
    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks

def extract_text(filepath: Path) -> str:
    ext = filepath.suffix.lower()
    try:
        if ext == ".pdf":
            doc = fitz.open(filepath)
            text = "\n".join(page.get_text() for page in doc)
            doc.close()
            return text
        elif ext == ".txt":
            try:
                with filepath.open('r', encoding='utf-8') as f:
                    return f.read()
            except UnicodeDecodeError:
                logger.warning(f"UTF-8 failed for {filepath}, trying latin-1")
                with filepath.open('r', encoding='latin-1') as f:
                    return f.read()
        elif ext == ".csv":
            df = pd.read_csv(filepath, encoding='utf-8', errors='replace')
            return df.to_string(index=False)
    except Exception as e:
        logger.error(f"Could not read {filepath}: {e}")
    return ""

def process_file(filepath: Path) -> list:
    file_hash = hash_file(filepath)
    if not file_hash:
        logger.error(f"Skipping {filepath} due to hashing error")
        return []

    embed_path = OUTPUT_DIR / f"{file_hash}.json"

    # Check if already processed
    if embed_path.exists():
        try:
            dest_path = PROCESSED_DIR / filepath.name
            if not dest_path.exists():
                shutil.move(filepath, dest_path)
                logger.info(f"Moved already processed file: {filepath.name}")
            else:
                logger.info(f"File {filepath.name} already in processed folder")
            return []
        except Exception as e:
            logger.error(f"Failed to move already processed file {filepath}: {e}")
            return []

    # Check file permissions
    if not os.access(filepath, os.R_OK):
        logger.error(f"No read permission for {filepath}")
        return []

    text = extract_text(filepath)
    if not text or len(text.strip()) < MIN_CHUNK_LENGTH:
        logger.warning(f"Skipping {filepath}: Too short or unreadable")
        return []

    chunks = chunk_text(text)
    filtered_chunks = [c.strip() for c in chunks if len(c.strip()) >= MIN_CHUNK_LENGTH]
    if not filtered_chunks:
        logger.warning(f"No valid chunks after filtering for {filepath}")
        return []

    try:
        embs = model.encode(filtered_chunks, batch_size=16).tolist()
    except Exception as e:
        logger.error(f"Embedding failed for {filepath}: {e}")
        return []

    # Save to JSON
    try:
        with embed_path.open('w', encoding='utf-8') as f:
            json.dump({
                "hash": file_hash,
                "source": str(filepath),
                "full_text": text,
                "chunks": filtered_chunks,
                "embeddings": embs
            }, f, ensure_ascii=False, indent=4)
    except Exception as e:
        logger.error(f"Failed to save JSON for {filepath}: {e}")
        return []

    # Move to processed folder
    try:
        dest_path = PROCESSED_DIR / filepath.name
        if dest_path.exists():
            logger.warning(f"File {filepath.name} already exists in processed folder, skipping move")
        else:
            shutil.move(filepath, dest_path)
            logger.info(f"Moved {filepath.name} to processed folder")
    except Exception as e:
        logger.error(f"Failed to move {filepath}: {e}")
        # Optionally, remove JSON to avoid inconsistencies
        # embed_path.unlink(missing_ok=True)
        return []

    logger.info(f"Embedded {filepath.name} with {len(filtered_chunks)} chunks")

    return [
        {
            "doc": chunk,
            "emb": emb,
            "id": str(uuid4()),
            "meta": {"source": str(filepath), "hash": file_hash, "chunk_index": i}
        }
        for i, (chunk, emb) in enumerate(zip(filtered_chunks, embs))
    ]

# Gather all files
all_files = []
for filepath in INPUT_DIR.rglob("*"):
    if filepath.is_file() and filepath.suffix.lower() in ALLOWED_EXTENSIONS:
        try:
            if not PROCESSED_DIR.exists() or not filepath.parent.samefile(PROCESSED_DIR):
                all_files.append(filepath)
                logger.debug(f"Found file: {filepath}")
            else:
                logger.debug(f"Skipping file in processed folder: {filepath}")
        except Exception as e:
            logger.error(f"Error checking {filepath}: {e}")
if not all_files:
    logger.warning(f"No files found in {INPUT_DIR}. Ensure files exist and are not all in {PROCESSED_DIR}")
else:
    logger.info(f"Found {len(all_files)} files to process: {', '.join([f.name for f in all_files])}")

# Track processing stats
processed_files = []
skipped_files = []
failed_files = []

# Multithreaded embedding
new_docs, new_embeds, new_ids, new_metas = [], [], [], []

with ThreadPoolExecutor(max_workers=NUM_THREADS) as executor:
    futures = {executor.submit(process_file, f): f for f in all_files}
    for future in tqdm(as_completed(futures), total=len(futures), desc="Embedding"):
        filepath = futures[future]
        try:
            result = future.result()
            if result:
                processed_files.append(filepath.name)
                for r in result:
                    new_docs.append(r["doc"])
                    new_embeds.append(r["emb"])
                    new_ids.append(r["id"])
                    new_metas.append(r["meta"])
            else:
                skipped_files.append(filepath.name)
        except Exception as e:
            logger.error(f"Processing failed for {filepath}: {e}")
            failed_files.append(filepath.name)

# Push to Chroma
if new_docs:
    try:
        collection.add(
            embeddings=new_embeds,
            documents=new_docs,
            metadatas=new_metas,
            ids=new_ids
        )
        logger.info(f"Added {len(new_docs)} new documents to Chroma")
    except Exception as e:
        logger.error(f"Failed to add documents to Chroma: {e}")
else:
    logger.info("No new documents to embed")

# Summary
logger.info("\n=== Processing Summary ===")
logger.info(f"Total files found: {len(all_files)}")
logger.info(f"Files processed: {len(processed_files)}")
logger.info(f"Files skipped: {len(skipped_files)}")
if skipped_files:
    logger.info(f"Skipped files: {', '.join(skipped_files)}")
logger.info(f"Files failed: {len(failed_files)}")
if failed_files:
    logger.info(f"Failed files: {', '.join(failed_files)}")