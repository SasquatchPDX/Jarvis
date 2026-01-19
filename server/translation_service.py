"""
Translation Service for c-base Space Station
Provides language detection and translation capabilities using Ollama.
"""

import requests
import re
from typing import Optional, Dict, Tuple
from loguru import logger


class TranslationService:
    """
    Translation service using Ollama for document ingestion and response translation.
    """
    
    def __init__(
        self,
        translation_model: str = "gpt-oss-20b-mxfp4-GGUF",
        base_url: str = "http://192.168.178.121:8000"
    ):
        self.translation_model = translation_model
        self.base_url = base_url
        
        # Common language codes and names
        self.language_codes = {
            'en': 'English',
            'de': 'German', 
            'fr': 'French',
            'es': 'Spanish',
            'it': 'Italian',
            'pt': 'Portuguese',
            'nl': 'Dutch',
            'ru': 'Russian',
            'zh': 'Chinese',
            'ja': 'Japanese',
            'ko': 'Korean'
        }
        
        logger.info(f"Initialized TranslationService with model: {translation_model}")
    
    def _llm_request(self, prompt: str, system_prompt: str = None, max_tokens: int = 1000) -> str:
        """Make a request to the LLM for translation tasks."""
        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            response = requests.post(
                f"{self.base_url}/api/v1/chat/completions",
                json={
                    "model": self.translation_model,
                    "messages": messages,
                    "temperature": 0.1,
                    "max_tokens": max_tokens
                },
                timeout=60
            )
            response.raise_for_status()
            
            result = response.json()
            return result["choices"][0]["message"]["content"].strip()
            
        except Exception as e:
            logger.error(f"LLM request failed: {e}")
            return ""
    
    def detect_language(self, text: str) -> Tuple[str, float]:
        """
        Detect the language of the given text.
        Returns (language_code, confidence_score)
        """
        try:
            # Use a subset of text for detection (first 200 chars)
            sample_text = text[:200]
            
            system_prompt = """You are a language detection expert. Identify the language of the given text and return ONLY the ISO 639-1 language code (e.g., 'en', 'de', 'fr', 'es'). If uncertain, return 'en'."""
            
            prompt = f"Detect the language of this text: '{sample_text}'"
            
            result = self._llm_request(prompt, system_prompt, max_tokens=10)
            
            # Extract language code from response (handle various formats)
            lang_code = result.lower().strip()
            
            # Try to extract valid language code from response
            for code in self.language_codes.keys():
                if code in lang_code:
                    confidence = 0.8
                    logger.debug(f"Detected language: {code} ({self.language_codes[code]})")
                    return code, confidence
            
            # If no valid code found, try basic pattern matching
            sample_lower = sample_text.lower()
            if any(word in sample_lower for word in ['hola', 'como', 'que', 'esta', 'es', 'la', 'el']):
                return 'es', 0.7
            elif any(word in sample_lower for word in ['bonjour', 'comment', 'je', 'le', 'la', 'vous', 'allez']):
                return 'fr', 0.7  
            elif any(word in sample_lower for word in ['hallo', 'wie', 'geht', 'ist', 'das', 'der', 'die', 'du', 'dir']):
                return 'de', 0.7
            else:
                logger.debug(f"Could not detect language from '{result}', defaulting to English")
                return 'en', 0.5
                
        except Exception as e:
            logger.error(f"Language detection failed: {e}")
            return 'en', 0.0
    
    def translate_to_english(self, text: str, source_language: str = None) -> str:
        """
        Translate text to English for knowledge base ingestion.
        """
        try:
            # Detect language if not provided
            if not source_language:
                detected_lang, confidence = self.detect_language(text)
                if detected_lang == 'en' and confidence > 0.6:
                    logger.debug("Text already in English, no translation needed")
                    return text
                source_language = detected_lang
            
            # If already English, return as-is
            if source_language == 'en':
                return text
            
            language_name = self.language_codes.get(source_language, source_language)
            
            system_prompt = f"""You are a professional translator. Translate the given {language_name} text to English. 
Maintain the original meaning, tone, and technical accuracy. Return ONLY the English translation, no explanations or additional text."""
            
            prompt = f"Translate this {language_name} text to English:\n\n{text}"
            
            translation = self._llm_request(prompt, system_prompt, max_tokens=len(text) + 500)
            
            if translation:
                logger.info(f"Translated {len(text)} chars from {language_name} to English")
                return translation
            else:
                logger.warning(f"Translation failed, returning original text")
                return text
                
        except Exception as e:
            logger.error(f"Translation to English failed: {e}")
            return text
    
    def translate_from_english(self, text: str, target_language: str) -> str:
        """
        Translate English text to target language for user responses.
        """
        try:
            # If target is English, return as-is
            if target_language == 'en':
                return text
            
            target_name = self.language_codes.get(target_language, target_language)
            
            system_prompt = f"""You are a professional translator. Translate the given English text to {target_name}. 
Maintain the original meaning, tone, and personality (especially sarcastic AI personality). Return ONLY the {target_name} translation, no explanations or additional text."""
            
            prompt = f"Translate this English text to {target_name}:\n\n{text}"
            
            translation = self._llm_request(prompt, system_prompt, max_tokens=len(text) + 500)
            
            if translation:
                logger.info(f"Translated response to {target_name}")
                return translation
            else:
                logger.warning(f"Translation to {target_name} failed, returning English")
                return text
                
        except Exception as e:
            logger.error(f"Translation to {target_language} failed: {e}")
            return text
    
    def detect_query_language(self, query: str) -> str:
        """
        Detect the language of a user query for response translation.
        Returns language code.
        """
        try:
            lang_code, confidence = self.detect_language(query)
            if confidence > 0.5:
                return lang_code
            return 'en'  # Default to English
            
        except Exception as e:
            logger.error(f"Query language detection failed: {e}")
            return 'en'
    
    def get_supported_languages(self) -> Dict[str, str]:
        """Get supported language codes and names."""
        return self.language_codes.copy()


# Global instance
_translation_service = None

def get_translation_service() -> TranslationService:
    """Get the global translation service instance."""
    global _translation_service
    if _translation_service is None:
        _translation_service = TranslationService()
    return _translation_service