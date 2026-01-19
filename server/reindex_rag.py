#!/usr/bin/env python3
"""
Re-index the RAG knowledge base.

Run this after adding new documents to knowledge_base/ to update the vector embeddings.

Usage:
    # From host (if container is running):
    docker exec -it cbeam-cassandra python reindex_rag.py

    # Or directly:
    python reindex_rag.py
"""

import sys
from pathlib import Path
from loguru import logger

def main():
    logger.info("🔄 Re-indexing RAG knowledge base...")

    try:
        from simple_rag_system import get_simple_rag, SimpleSpaceStationRAG

        # Get the RAG instance
        rag = get_simple_rag()

        # Check knowledge base directories
        kb_dirs = ["./knowledge_base", "./knowledge_base_translated"]

        total_indexed = 0
        for kb_dir in kb_dirs:
            kb_path = Path(kb_dir)
            if kb_path.exists():
                # Count files to process
                files = list(kb_path.glob("*.txt")) + list(kb_path.glob("*.md")) + list(kb_path.glob("*.pdf"))
                if files:
                    logger.info(f"📂 Found {len(files)} files in {kb_dir}")

                    for file_path in files:
                        try:
                            logger.info(f"📄 Processing: {file_path.name}")
                            content = rag.load_document_content(str(file_path))

                            if content.strip():
                                if rag.index_document(content, file_path.name):
                                    total_indexed += 1
                                    logger.info(f"✅ Indexed: {file_path.name}")
                                else:
                                    logger.warning(f"⚠️ Failed to index: {file_path.name}")
                            else:
                                logger.warning(f"⚠️ No content extracted from: {file_path.name}")

                        except Exception as e:
                            logger.error(f"❌ Error processing {file_path.name}: {e}")
                else:
                    logger.info(f"📂 No files to process in {kb_dir}")
            else:
                logger.debug(f"📂 Directory not found: {kb_dir}")

        if total_indexed > 0:
            logger.info(f"✅ Successfully indexed {total_indexed} documents")

            # Show stats
            stats = rag.get_stats()
            logger.info(f"📊 RAG Stats: {stats.get('documents_indexed', 0)} documents, {stats.get('embedding_cache_size', 0)} cached embeddings")
        else:
            logger.warning("⚠️ No new documents were indexed")
            logger.info("💡 Make sure you have .txt, .md, or .pdf files in ./knowledge_base/")

        return 0

    except Exception as e:
        logger.error(f"❌ Re-indexing failed: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return 1

if __name__ == "__main__":
    sys.exit(main())
