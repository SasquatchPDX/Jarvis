#!/usr/bin/env python3
"""
Interactive knowledge management for the RAG system.
"""

import os
from pathlib import Path
from simple_rag_system import get_simple_rag

def list_knowledge():
    """List all indexed knowledge documents."""
    rag = get_simple_rag()
    stats = rag.get_stats()
    
    print("📚 Knowledge Base Status")
    print("=" * 50)
    print(f"Documents indexed: {stats['documents_indexed']}")
    print(f"Vector database size: {stats['vector_db_size']}")
    print(f"Storage location: {stats['storage_dir']}")
    print()
    
    if rag.metadata["documents"]:
        print("Indexed Documents:")
        for doc in rag.metadata["documents"]:
            print(f"  📄 {doc['source']} ({doc['chunks']} chunks)")
    else:
        print("No documents indexed yet.")

def add_new_document():
    """Interactive document addition."""
    print("📝 Add New Document")
    print("=" * 30)
    
    choice = input("Add from (f)ile or (t)ext input? ").lower().strip()
    
    if choice == 'f':
        print("Supported file types: .txt, .pdf, .md, .markdown")
        file_path = input("Enter file path: ").strip()
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return
        
        # Ask about translation
        translate_choice = input("Auto-translate to English if needed? (Y/n): ").lower().strip()
        translate_to_english = translate_choice != 'n'
        
        try:
            rag = get_simple_rag()
            source_name = Path(file_path).name
            
            # Use the new multi-format loader with translation
            print(f"📄 Processing {source_name}...")
            if translate_to_english:
                print("🔄 Will auto-translate to English if needed...")
            
            content = rag.load_document_content(file_path, translate_to_english=translate_to_english)
            
            if not content.strip():
                print(f"❌ No content extracted from {file_path}")
                return
            
            if rag.index_document(content, source_name):
                print(f"✅ Successfully added {source_name}")
                print(f"📊 Content length: {len(content)} characters")
            else:
                print(f"❌ Failed to add {source_name}")
                
        except Exception as e:
            print(f"❌ Error: {e}")
    
    elif choice == 't':
        source_name = input("Enter source name (e.g., 'crew_manual.txt'): ").strip()
        print("Enter content (press Ctrl+D when done):")
        
        try:
            content_lines = []
            while True:
                try:
                    line = input()
                    content_lines.append(line)
                except EOFError:
                    break
            
            content = "\n".join(content_lines)
            
            if content.strip():
                rag = get_simple_rag()
                if rag.index_document(content, source_name):
                    print(f"✅ Successfully added {source_name}")
                else:
                    print(f"❌ Failed to add {source_name}")
            else:
                print("❌ No content provided")
                
        except Exception as e:
            print(f"❌ Error: {e}")
    
    else:
        print("❌ Invalid choice. Use 'f' for file or 't' for text.")

def test_query():
    """Test a query against the knowledge base."""
    print("🔍 Test Knowledge Query")
    print("=" * 30)
    
    query = input("Enter your question (any language): ").strip()
    if not query:
        print("❌ No query provided")
        return
    
    # Ask about translation
    translate_choice = input("Enable multilingual support? (Y/n): ").lower().strip()
    enable_translation = translate_choice != 'n'
    
    try:
        rag = get_simple_rag()
        
        # Show search results
        print("\n📊 Vector Search Results:")
        results = rag.search_similar(query, top_k=3)
        for i, result in enumerate(results, 1):
            print(f"  {i}. {result['source']} (score: {result['score']:.3f})")
            print(f"     {result['content'][:100]}...")
        
        print("\n🤖 RAG Response:")
        if enable_translation:
            print("🌍 Using multilingual mode...")
        
        response = rag.query_with_context(query, translate_response=enable_translation)
        print(response)
        
    except Exception as e:
        print(f"❌ Query failed: {e}")

def reindex_knowledge_base():
    """Re-index the entire knowledge base."""
    print("🔄 Re-indexing Knowledge Base")
    print("=" * 40)
    
    rag = get_simple_rag()
    success = rag.initialize_knowledge_base()
    
    if success:
        print("✅ Knowledge base re-indexed successfully")
        print(f"📊 Stats: {rag.get_stats()}")
    else:
        print("❌ Re-indexing failed")

def main_menu():
    """Main interactive menu."""
    while True:
        print("\n🤖 c-base Knowledge Management")
        print("=" * 40)
        print("1. List current knowledge")
        print("2. Add new document")
        print("3. Test query")
        print("4. Re-index knowledge base")
        print("5. Quit")
        print()
        
        choice = input("Choose an option (1-5): ").strip()
        
        if choice == '1':
            list_knowledge()
        elif choice == '2':
            add_new_document()
        elif choice == '3':
            test_query()
        elif choice == '4':
            reindex_knowledge_base()
        elif choice == '5':
            print("👋 Goodbye!")
            break
        else:
            print("❌ Invalid choice. Please enter 1-5.")

if __name__ == "__main__":
    main_menu()