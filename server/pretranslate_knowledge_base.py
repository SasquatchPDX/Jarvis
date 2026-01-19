#!/usr/bin/env python3
"""
Pre-translation script for knowledge base files.
Translates German/foreign language files to English for better RAG performance.
"""

import os
import asyncio
import time
from pathlib import Path
from typing import Dict, List, Tuple
from loguru import logger

from simple_rag_system import SimpleSpaceStationRAG
from translation_service import get_translation_service

class KnowledgeBaseTranslator:
    """Pre-translate knowledge base files to English for better performance."""
    
    def __init__(self, knowledge_base_path: str = "./knowledge_base", output_path: str = "./knowledge_base_translated"):
        self.kb_path = Path(knowledge_base_path)
        self.output_path = Path(output_path)
        self.output_path.mkdir(exist_ok=True)
        
        self.rag = SimpleSpaceStationRAG()
        self.translation_service = get_translation_service()
        
        logger.info(f"Initialized translator: {self.kb_path} -> {self.output_path}")
    
    def detect_file_language(self, file_path: Path) -> Tuple[str, float, str]:
        """Detect language of a file and extract sample content."""
        try:
            logger.info(f"Detecting language for {file_path.name}")
            
            # Extract content based on file type
            if file_path.suffix.lower() == '.pdf':
                content = self.rag.extract_text_from_pdf(str(file_path))
            elif file_path.suffix.lower() in ['.md', '.markdown']:
                content = self.rag.extract_text_from_markdown(str(file_path))
            else:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
            
            if not content.strip():
                return 'unknown', 0.0, ''
            
            # Use first 1000 characters for detection
            sample = content[:1000].strip()
            
            # Detect language
            language, confidence = self.translation_service.detect_language(sample)
            
            logger.info(f"{file_path.name}: {language} (confidence: {confidence:.2f})")
            
            return language, confidence, content
            
        except Exception as e:
            logger.error(f"Failed to detect language for {file_path}: {e}")
            return 'unknown', 0.0, ''
    
    def should_translate(self, language: str, confidence: float, content: str) -> bool:
        """Determine if a file should be translated."""
        # Don't translate if already English
        if language == 'en':
            return False
        
        # Don't translate if confidence is too low
        if confidence < 0.5:
            return False
        
        # Don't translate very short content
        if len(content.strip()) < 100:
            return False
        
        # Check for obvious German words in content
        german_indicators = ['der', 'die', 'das', 'und', 'ein', 'eine', 'ist', 'sind', 'haben', 'mit', 'für', 'von', 'auf', 'zu', 'an']
        content_lower = content.lower()
        german_count = sum(1 for word in german_indicators if f' {word} ' in content_lower)
        
        # If we find German indicators, definitely translate
        if german_count >= 3:
            logger.info(f"German content detected (found {german_count} German indicators)")
            return True
        
        # For other languages with high confidence, translate
        return confidence > 0.6
    
    async def translate_file(self, file_path: Path, content: str, detected_language: str) -> str:
        """Translate file content to English."""
        logger.info(f"Translating {file_path.name} from {detected_language} to English...")
        
        try:
            # For very large content, translate in chunks
            if len(content) > 3000:
                logger.info(f"Large file detected ({len(content)} chars), translating in chunks")
                
                # Split into paragraphs or sentences for better translation
                import re
                chunks = re.split(r'\n\s*\n|\. (?=[A-Z])', content)
                translated_chunks = []
                
                for i, chunk in enumerate(chunks):
                    if chunk.strip():
                        logger.debug(f"Translating chunk {i+1}/{len(chunks)}")
                        try:
                            translated_chunk = self.translation_service.translate_to_english(chunk.strip(), detected_language)
                            translated_chunks.append(translated_chunk)
                            
                            # Small delay to avoid overwhelming the LLM
                            await asyncio.sleep(0.5)
                            
                        except Exception as e:
                            logger.warning(f"Failed to translate chunk {i+1}: {e}")
                            translated_chunks.append(chunk)  # Keep original if translation fails
                
                translated_content = '\n\n'.join(translated_chunks)
                
            else:
                # Translate smaller content directly
                translated_content = self.translation_service.translate_to_english(content, detected_language)
            
            logger.info(f"Successfully translated {file_path.name}")
            return translated_content
            
        except Exception as e:
            logger.error(f"Translation failed for {file_path.name}: {e}")
            return content  # Return original content if translation fails
    
    def save_translated_file(self, original_path: Path, translated_content: str):
        """Save translated content to output directory."""
        # Create output filename with _en suffix
        output_name = f"{original_path.stem}_en{original_path.suffix}"
        output_file = self.output_path / output_name
        
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(translated_content)
            
            logger.info(f"Saved translated file: {output_file}")
            
        except Exception as e:
            logger.error(f"Failed to save translated file {output_file}: {e}")
    
    def copy_english_file(self, file_path: Path):
        """Copy English files to output directory unchanged."""
        import shutil
        
        output_file = self.output_path / file_path.name
        try:
            shutil.copy2(file_path, output_file)
            logger.info(f"Copied English file: {output_file}")
        except Exception as e:
            logger.error(f"Failed to copy {file_path}: {e}")
    
    async def process_knowledge_base(self):
        """Process all files in knowledge base."""
        if not self.kb_path.exists():
            logger.error(f"Knowledge base directory not found: {self.kb_path}")
            return
        
        # Find all supported files
        supported_extensions = ['.txt', '.md', '.markdown', '.pdf']
        files_to_process = []
        
        for ext in supported_extensions:
            files_to_process.extend(self.kb_path.glob(f"*{ext}"))
        
        if not files_to_process:
            logger.warning(f"No supported files found in {self.kb_path}")
            return
        
        logger.info(f"Found {len(files_to_process)} files to process")
        
        translation_stats = {
            'total_files': len(files_to_process),
            'english_files': 0,
            'translated_files': 0,
            'failed_files': 0,
            'skipped_files': 0
        }
        
        for file_path in files_to_process:
            try:
                logger.info(f"\n--- Processing {file_path.name} ---")
                
                # Detect language
                language, confidence, content = self.detect_file_language(file_path)
                
                if language == 'unknown' or not content.strip():
                    logger.warning(f"Skipping {file_path.name} (no content or unknown language)")
                    translation_stats['skipped_files'] += 1
                    continue
                
                if not self.should_translate(language, confidence, content):
                    logger.info(f"File {file_path.name} is English or doesn't need translation")
                    self.copy_english_file(file_path)
                    translation_stats['english_files'] += 1
                    continue
                
                # Translate the file
                translated_content = await self.translate_file(file_path, content, language)
                
                # Save translated content
                self.save_translated_file(file_path, translated_content)
                translation_stats['translated_files'] += 1
                
            except Exception as e:
                logger.error(f"Failed to process {file_path.name}: {e}")
                translation_stats['failed_files'] += 1
        
        # Print summary
        logger.info("\n" + "="*50)
        logger.info("TRANSLATION SUMMARY")
        logger.info("="*50)
        for key, value in translation_stats.items():
            logger.info(f"{key.replace('_', ' ').title()}: {value}")
        
        logger.info(f"Output directory: {self.output_path}")
        logger.info("Translation process completed!")


async def main():
    """Main function to run knowledge base translation."""
    print("Knowledge Base Pre-Translation Tool")
    print("="*50)
    
    translator = KnowledgeBaseTranslator()
    await translator.process_knowledge_base()


if __name__ == "__main__":
    asyncio.run(main())