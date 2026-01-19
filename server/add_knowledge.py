#!/usr/bin/env python3
"""
Utility script to add new documents to the RAG knowledge system.
"""

import sys
import os
from simple_rag_system import get_simple_rag

def add_document_from_file(file_path: str, translate_to_english: bool = True):
    """Add a document from a file path (supports txt, pdf, md) with optional translation."""
    try:
        from pathlib import Path
        
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return
        
        # Get file extension
        extension = Path(file_path).suffix.lower()
        supported_types = ['.txt', '.pdf', '.md', '.markdown']
        
        if extension not in supported_types:
            print(f"❌ Unsupported file type: {extension}")
            print(f"Supported types: {', '.join(supported_types)}")
            return
        
        rag = get_simple_rag()
        
        # Use the new multi-format loader with translation
        print(f"📄 Processing {Path(file_path).name}...")
        if translate_to_english:
            print("🔄 Auto-translating to English if needed...")
        
        content = rag.load_document_content(file_path, translate_to_english=translate_to_english)
        
        if not content.strip():
            print(f"❌ No content extracted from {file_path}")
            return
        
        success = rag.index_document(content, Path(file_path).name)
        
        if success:
            print(f"✅ Successfully added {Path(file_path).name} ({extension}) to knowledge base")
            print(f"📊 Content length: {len(content)} characters")
            print(f"📊 Stats: {rag.get_stats()}")
        else:
            print(f"❌ Failed to add {file_path}")
            
    except Exception as e:
        print(f"❌ Error adding {file_path}: {e}")
        import traceback
        traceback.print_exc()

def add_document_from_text(content: str, source_name: str):
    """Add a document from text content."""
    try:
        rag = get_simple_rag()
        success = rag.index_document(content, source_name)
        
        if success:
            print(f"✅ Successfully added {source_name} to knowledge base")
            print(f"📊 Stats: {rag.get_stats()}")
        else:
            print(f"❌ Failed to add {source_name}")
            
    except Exception as e:
        print(f"❌ Error adding {source_name}: {e}")

def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python add_knowledge.py <file_path> [--no-translate]")
        print("  python add_knowledge.py --text <source_name> '<content>'")
        print("  --no-translate: Skip auto-translation to English")
        sys.exit(1)
    
    if sys.argv[1] == "--text":
        if len(sys.argv) < 4:
            print("Usage: python add_knowledge.py --text <source_name> '<content>'")
            sys.exit(1)
        source_name = sys.argv[2]
        content = sys.argv[3]
        add_document_from_text(content, source_name)
    else:
        file_path = sys.argv[1]
        
        # Check for translation flag
        translate_to_english = True
        if len(sys.argv) > 2 and sys.argv[2] == "--no-translate":
            translate_to_english = False
            print("🚫 Translation disabled - processing in original language")
        
        add_document_from_file(file_path, translate_to_english)

if __name__ == "__main__":
    main()