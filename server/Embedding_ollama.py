import os
import chromadb
import logging
from chromadb.utils import embedding_functions
from pathlib import Path
from shutil import move

# Define directories and paths
CHROMA_DB_PATH = "./cbeam_vector"
EMBED_DIR = "/Volumes/1TB_SSD_APFS/cbeam/embed"
PROCESSED_DIR = "/Volumes/1TB_SSD_APFS/cbeam/processed"
BATCH_SIZE = 32  # Adjust based on memory availability

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def setup_directories():
    """Create input and output directories if they don't exist."""
    os.makedirs(EMBED_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)


def get_chroma_collection():
    """Initialize or connect to the Chroma database with Ollama embeddings."""
    try:
        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        # Use Ollama embedding function
        embedding_function = embedding_functions.OllamaEmbeddingFunction(
            url="http://192.168.178.121:8000",
            model_name="nomic-embed-text"
        )
        collection = client.get_or_create_collection(
            name="cbeam_vector",
            embedding_function=embedding_function
        )
        return collection
    except Exception as e:
        logger.error(f"Error setting up Chroma collection: {str(e)}")
        raise


def read_text_file(file_path: str) -> str:
    """Read content from a text or PDF file. Returns None if not supported or error."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == '.pdf':
        try:
            from PyPDF2 import PdfReader
            reader = PdfReader(file_path)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
            if not text.strip():
                logger.warning(f"No extractable text in PDF: {file_path}")
                return None
            return text
        except ImportError:
            logger.error("PyPDF2 is required to read PDF files. Please install it with 'pip install PyPDF2'.")
            return None
        except Exception as e:
            logger.error(f"Error extracting text from PDF {file_path}: {str(e)}")
            return None
    else:
        # Try utf-8, fallback to latin-1, then binary skip
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return file.read()
        except UnicodeDecodeError:
            try:
                with open(file_path, 'r', encoding='latin-1') as file:
                    return file.read()
            except Exception as e:
                logger.error(f"Error reading file {file_path} as latin-1: {str(e)}")
                return None
        except Exception as e:
            logger.error(f"Error reading file {file_path}: {str(e)}")
            return None


def process_files_batch(file_paths: list, collection):
    """Process a batch of files and add to Chroma database."""
    try:
        contents = []
        file_names = []
        doc_ids = []

        # Read all files in batch
        for file_path in file_paths:
            content = read_text_file(file_path)
            if content:
                file_name = os.path.basename(file_path)
                doc_id = f"{file_name}_{os.path.getmtime(file_path)}"
                contents.append(content)
                file_names.append(file_name)
                doc_ids.append(doc_id)

        if contents:
            # Add batch to Chroma database
            collection.add(
                documents=contents,
                metadatas=[{"filename": name} for name in file_names],
                ids=doc_ids
            )
            logger.info(f"Processed and embedded {len(contents)} files")

            # Move processed files
            for file_path, file_name in zip(file_paths, file_names):
                destination = os.path.join(PROCESSED_DIR, file_name)
                move(file_path, destination)
                logger.info(f"Moved {file_name} to {PROCESSED_DIR}")
    except Exception as e:
        logger.error(f"Error processing batch: {str(e)}")


def main():
    """Main function to process files in the embed folder."""
    setup_directories()
    collection = get_chroma_collection()

    while True:
        files = [f for f in os.listdir(EMBED_DIR) if os.path.isfile(os.path.join(EMBED_DIR, f))]
        if not files:
            logger.info(f"No more files to process in {EMBED_DIR}")
            break

        # Process files in batches
        for i in range(0, len(files), BATCH_SIZE):
            batch_files = files[i:i + BATCH_SIZE]
            batch_paths = [os.path.join(EMBED_DIR, f) for f in batch_files]
            process_files_batch(batch_paths, collection)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Script execution failed: {str(e)}")
