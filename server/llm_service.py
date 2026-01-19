"""
Configurable LLM service that supports both Ollama and OpenAI providers.
"""

import os
from typing import Optional
from loguru import logger
from dotenv import load_dotenv

from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.base_llm import BaseOpenAILLMService

# Load environment variables
load_dotenv()

class LLMConfiguration:
    """Configuration class for LLM providers."""
    
    def __init__(self):
        self.current_provider = os.getenv("DEFAULT_LLM_PROVIDER", "ollama")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "gpt-oss:20b")
        self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o")
        self.gpt5_model = os.getenv("GPT5_MODEL", "gpt-5")
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        self.openai_api_key = os.getenv("OPENAI_API_KEY")
        
    def set_provider(self, provider: str):
        """Set the current LLM provider."""
        if provider not in ["ollama", "openai", "gpt5"]:
            raise ValueError(f"Invalid provider: {provider}. Must be 'ollama', 'openai', or 'gpt5'")

        if provider in ["openai", "gpt5"] and not self.openai_api_key:
            raise ValueError("OpenAI API key not found in environment variables")

        self.current_provider = provider
        logger.info(f"LLM provider switched to: {provider}")

    def set_ollama_model(self, model: str):
        """Set the Ollama model."""
        self.ollama_model = model
        os.environ['OLLAMA_MODEL'] = model
        logger.info(f"Ollama model set to: {model}")


class ConfigurableLLMService:
    """Configurable LLM service that can switch between providers."""

    def __init__(self):
        self.config = LLMConfiguration()
        self._current_service: Optional[OpenAILLMService] = None
        self._last_provider = None
        self._last_model = None

    def get_current_service(self) -> OpenAILLMService:
        """Get the current LLM service based on configuration."""
        current_model = self.config.ollama_model if self.config.current_provider == "ollama" else None

        # Recreate service if provider OR model changed
        if (self._current_service is None or
            self._last_provider != self.config.current_provider or
            self._last_model != current_model):
            logger.info(f"Creating new LLM service for provider: {self.config.current_provider}, model: {current_model or 'default'}")
            self._current_service = self._create_service()
            self._last_provider = self.config.current_provider
            self._last_model = current_model
        return self._current_service
        
    def _create_service(self) -> OpenAILLMService:
        """Create LLM service based on current provider."""
        if self.config.current_provider == "openai":
            return self._create_openai_service()
        elif self.config.current_provider == "gpt5":
            return self._create_gpt5_service()
        else:
            return self._create_ollama_service()
            
    def _create_ollama_service(self) -> OpenAILLMService:
        """Create Ollama LLM service."""
        logger.info(f"Creating Ollama LLM service with model: {self.config.ollama_model}")
        return OpenAILLMService(
            api_key="ollama",  # Placeholder for Ollama
            base_url=self.config.ollama_base_url,
            model=self.config.ollama_model,
            params=BaseOpenAILLMService.InputParams(
                temperature=0.0,
                top_p=1.0,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                max_completion_tokens=150,
            ),
        )
        
    def _create_openai_service(self) -> OpenAILLMService:
        """Create OpenAI LLM service."""
        logger.info(f"Creating OpenAI LLM service with model: {self.config.openai_model}")
        return OpenAILLMService(
            api_key=self.config.openai_api_key,
            model=self.config.openai_model,
            params=BaseOpenAILLMService.InputParams(
                temperature=0.0,
                top_p=1.0,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                max_completion_tokens=150,
            ),
        )
        
    def _create_gpt5_service(self) -> OpenAILLMService:
        """Create GPT-5 LLM service."""
        logger.info(f"Creating GPT-5 LLM service with model: {self.config.gpt5_model}")
        return OpenAILLMService(
            api_key=self.config.openai_api_key,
            model=self.config.gpt5_model,
            params=BaseOpenAILLMService.InputParams(
                temperature=0.0,
                top_p=1.0,
                frequency_penalty=0.0,
                presence_penalty=0.0,
                max_completion_tokens=150,
            ),
        )
        
    def set_provider(self, provider: str):
        """Switch LLM provider."""
        self.config.set_provider(provider)
        # Service will be recreated on next get_current_service() call

    def set_ollama_model(self, model: str):
        """Set the Ollama model."""
        self.config.set_ollama_model(model)
        # Service will be recreated on next get_current_service() call

    def get_current_provider(self) -> str:
        """Get the current provider name."""
        return self.config.current_provider

    def get_current_model(self) -> str:
        """Get the current model name."""
        if self.config.current_provider == "openai":
            return self.config.openai_model
        elif self.config.current_provider == "gpt5":
            return self.config.gpt5_model
        else:
            return self.config.ollama_model


# Global instance
_llm_service: Optional[ConfigurableLLMService] = None

def get_llm_service() -> ConfigurableLLMService:
    """Get the global LLM service instance."""
    global _llm_service
    if _llm_service is None:
        _llm_service = ConfigurableLLMService()
    return _llm_service

def create_llm_service() -> OpenAILLMService:
    """Create a new LLM service instance based on current configuration."""
    return get_llm_service().get_current_service()

def switch_llm_provider(provider: str):
    """Switch the global LLM provider."""
    get_llm_service().set_provider(provider)

def set_ollama_model(model: str):
    """Set the Ollama model for the global LLM service."""
    get_llm_service().set_ollama_model(model)

def get_current_llm_info() -> dict:
    """Get information about the current LLM configuration."""
    service = get_llm_service()
    return {
        "provider": service.get_current_provider(),
        "model": service.get_current_model(),
    }