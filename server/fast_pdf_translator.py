#!/usr/bin/env python3
"""
Fast PDF translator that processes key sections of German PDFs only.
Extracts and translates the most important content for RAG performance.
"""

import asyncio
import re
from pathlib import Path
from simple_rag_system import SimpleSpaceStationRAG
from translation_service import get_translation_service
from loguru import logger

async def extract_key_pdf_sections(pdf_path: str, max_pages: int = 10) -> str:
    """Extract key sections from PDF for translation."""
    rag = SimpleSpaceStationRAG()
    
    try:
        logger.info(f"Extracting key sections from {pdf_path}")
        full_text = rag.extract_text_from_pdf(pdf_path)
        
        if not full_text.strip():
            return ""
        
        # Split by pages and take first N pages (usually contain most important info)
        pages = full_text.split("--- Page")
        key_pages = pages[:max_pages+1]  # +1 because first split might be empty
        
        key_content = "\n".join(key_pages)
        
        # Extract important sections based on common German document structure
        important_patterns = [
            r'(?i)(einleitung|introduction|übersicht|overview).*?(?=\n\n|\n.*?:)',
            r'(?i)(zusammenfassung|summary|abstract).*?(?=\n\n|\n.*?:)',
            r'(?i)(beschreibung|description|konzept|concept).*?(?=\n\n|\n.*?:)',
            r'(?i)(technische.*?spezifikation|technical.*?specification).*?(?=\n\n|\n.*?:)',
        ]
        
        extracted_sections = []
        for pattern in important_patterns:
            matches = re.findall(pattern, key_content, re.DOTALL)
            extracted_sections.extend(matches)
        
        # If no structured sections found, take first 2000 characters
        if not extracted_sections:
            extracted_sections = [key_content[:2000]]
        
        result = "\n\n".join(extracted_sections)
        logger.info(f"Extracted {len(result)} characters of key content")
        
        return result
        
    except Exception as e:
        logger.error(f"Failed to extract from {pdf_path}: {e}")
        return ""

async def translate_pdf_summaries():
    """Translate key sections of German PDFs quickly."""
    logger.info("Fast PDF Translation - Key Sections Only")
    logger.info("="*50)
    
    kb_path = Path("./knowledge_base")
    output_path = Path("./knowledge_base_translated")
    output_path.mkdir(exist_ok=True)
    
    translation_service = get_translation_service()
    
    pdf_files = [
        "c_base_cience_ring_urartefact.pdf",
        "c_base_ringe_penta_2024.pdf", 
        "pressemappe.pdf"
    ]
    
    for pdf_file in pdf_files:
        pdf_path = kb_path / pdf_file
        if not pdf_path.exists():
            logger.warning(f"PDF not found: {pdf_path}")
            continue
            
        logger.info(f"\nProcessing {pdf_file}...")
        
        # Extract key sections
        key_content = await extract_key_pdf_sections(str(pdf_path), max_pages=5)
        
        if not key_content.strip():
            logger.warning(f"No content extracted from {pdf_file}")
            continue
        
        # Check if content contains German
        german_indicators = ['der', 'die', 'das', 'und', 'ein', 'eine', 'ist', 'sind', 'haben', 'mit']
        content_lower = key_content.lower()
        german_count = sum(1 for word in german_indicators if f' {word} ' in content_lower)
        
        if german_count < 3:
            logger.info(f"No significant German content detected in {pdf_file}")
            continue
        
        logger.info(f"Translating key sections ({german_count} German indicators found)...")
        
        try:
            # Translate in smaller chunks for better results
            chunks = [key_content[i:i+1000] for i in range(0, len(key_content), 1000)]
            translated_chunks = []
            
            for i, chunk in enumerate(chunks):
                logger.info(f"Translating chunk {i+1}/{len(chunks)}")
                translated_chunk = translation_service.translate_to_english(chunk, 'de')
                translated_chunks.append(translated_chunk)
                await asyncio.sleep(0.5)  # Small delay
            
            translated_content = "\n\n".join(translated_chunks)
            
            # Save the translated summary
            output_file = output_path / f"{Path(pdf_file).stem}_summary_en.txt"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(f"# Key Content from {pdf_file}\n\n")
                f.write("This is a summary of key sections translated from the original German PDF.\n\n")
                f.write(translated_content)
            
            logger.info(f"Saved translated summary: {output_file}")
            
        except Exception as e:
            logger.error(f"Translation failed for {pdf_file}: {e}")
    
    logger.info("\nFast PDF translation completed!")

if __name__ == "__main__":
    asyncio.run(translate_pdf_summaries())