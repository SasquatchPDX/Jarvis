#!/usr/bin/env python3
"""
Update the RAG knowledge base to use pre-translated English files for better performance.
"""

import shutil
from pathlib import Path
from loguru import logger

def update_knowledge_base():
    """Replace original knowledge base files with English translations."""
    
    original_kb = Path("./knowledge_base")
    translated_kb = Path("./knowledge_base_translated")
    backup_kb = Path("./knowledge_base_backup")
    
    if not translated_kb.exists():
        logger.error("No translated knowledge base found!")
        return False
    
    # Create backup of original knowledge base
    if original_kb.exists() and not backup_kb.exists():
        logger.info("Creating backup of original knowledge base...")
        shutil.copytree(original_kb, backup_kb)
        logger.info(f"Backup created at: {backup_kb}")
    
    # List all translated files
    translated_files = list(translated_kb.glob("*"))
    logger.info(f"Found {len(translated_files)} translated files:")
    
    for file in translated_files:
        logger.info(f"  - {file.name}")
    
    if not translated_files:
        logger.warning("No translated files to update!")
        return False
    
    # Copy translated files to replace originals
    logger.info("Updating knowledge base with translated content...")
    
    for translated_file in translated_files:
        # Determine target filename (remove _en suffix for direct replacement)
        if "_en." in translated_file.name:
            target_name = translated_file.name.replace("_en.", ".")
        elif "_summary_en." in translated_file.name:
            # For summary files, create new names
            target_name = translated_file.name.replace("_summary_en.", "_english.")
        else:
            target_name = translated_file.name
        
        target_path = original_kb / target_name
        
        try:
            shutil.copy2(translated_file, target_path)
            logger.info(f"Updated: {target_name}")
        except Exception as e:
            logger.error(f"Failed to copy {translated_file.name}: {e}")
    
    logger.info("Knowledge base update completed!")
    
    # Show final file listing
    final_files = list(original_kb.glob("*"))
    logger.info(f"\nUpdated knowledge base now contains {len(final_files)} files:")
    for file in final_files:
        logger.info(f"  - {file.name}")
    
    return True

def test_updated_knowledge_base():
    """Test the updated knowledge base performance."""
    from simple_rag_system import get_simple_rag
    
    logger.info("\nTesting updated knowledge base...")
    
    rag = get_simple_rag()
    
    # Clear any existing cache/index
    rag.clear_cache()
    
    # Reinitialize with translated content
    logger.info("Reinitializing RAG system with pre-translated content...")
    success = rag.initialize_knowledge_base()
    
    if success:
        stats = rag.get_stats()
        logger.info("Knowledge base reinitialized successfully!")
        logger.info(f"Documents indexed: {stats['documents_indexed']}")
        logger.info(f"Vector DB size: {stats['vector_db_size']}")
        
        # Test query performance
        test_queries = [
            "What is the c-base space station?",
            "Tell me about the seven rings",
            "What are the emergency procedures?",
            "Describe the station history"
        ]
        
        logger.info("\nTesting query performance with pre-translated content:")
        
        import time
        total_time = 0
        
        for query in test_queries:
            start_time = time.time()
            response = rag.query_with_context(query, translate_response=False)  # No translation needed
            query_time = time.time() - start_time
            total_time += query_time
            
            logger.info(f"Query: '{query[:50]}...'")
            logger.info(f"Time: {query_time:.2f}s")
            logger.info(f"Response: {response[:100]}...")
            logger.info("")
        
        avg_time = total_time / len(test_queries)
        logger.info(f"Average query time: {avg_time:.2f}s")
        logger.info(f"Total time: {total_time:.2f}s")
        
        return True
    else:
        logger.error("Failed to reinitialize knowledge base!")
        return False

if __name__ == "__main__":
    print("Knowledge Base Update Tool")
    print("=" * 50)
    
    # Update knowledge base with translations
    success = update_knowledge_base()
    
    if success:
        # Test the updated system
        test_updated_knowledge_base()
        
        print("\nPre-translation complete! Benefits:")
        print("✓ No real-time translation overhead")
        print("✓ Better embedding quality from consistent English")
        print("✓ Faster query responses")
        print("✓ More accurate semantic search")
    else:
        print("Knowledge base update failed!")