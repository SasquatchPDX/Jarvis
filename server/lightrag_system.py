"""
LightRAG Knowledge Graph System for c-base Space Station
Combines vector RAG with knowledge graph reasoning for enhanced AI responses.
"""

import os
import asyncio
from pathlib import Path
from typing import List, Optional
from loguru import logger

from lightrag import LightRAG, QueryParam
from lightrag.utils import EmbeddingFunc
import requests
import json


class SpaceStationRAG:
    """
    LightRAG system specifically designed for the c-base space station knowledge.
    Combines vector similarity search with knowledge graph reasoning.
    """
    
    def __init__(
        self,
        working_dir: str = "./lightrag_storage",
        llm_model: str = "gpt-oss-20b-mxfp4-GGUF",
        embedding_model: str = "nomic-embed-text",
        base_url: str = "http://192.168.178.121:8000"
    ):
        self.working_dir = Path(working_dir)
        self.working_dir.mkdir(exist_ok=True)
        
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.base_url = base_url
        
        # Initialize LightRAG with custom Ollama functions
        self.rag = LightRAG(
            working_dir=str(self.working_dir),
            llm_model_func=self._ollama_complete,
            embedding_func=EmbeddingFunc(
                embedding_dim=768,  # nomic-embed-text dimension
                max_token_size=8192,
                func=self._ollama_embedding
            )
        )
        
        logger.info(f"Initialized SpaceStationRAG with working dir: {self.working_dir}")
    
    def _ollama_complete(self, prompt, system_prompt=None, **kwargs):
        """Custom Ollama completion function."""
        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            response = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json={
                    "model": self.llm_model,
                    "messages": messages,
                    "temperature": 0.1,
                    "max_tokens": 2000
                },
                timeout=30
            )
            response.raise_for_status()
            
            result = response.json()
            return result["choices"][0]["message"]["content"]
            
        except Exception as e:
            logger.error(f"Ollama completion failed: {e}")
            return "Error: Unable to process request"
    
    def _ollama_embedding(self, texts):
        """Custom Ollama embedding function."""
        try:
            if isinstance(texts, str):
                texts = [texts]
            
            embeddings = []
            for text in texts:
                response = requests.post(
                    f"{self.base_url}/v1/embeddings",
                    json={
                        "model": self.embedding_model,
                        "input": text
                    },
                    timeout=30
                )
                response.raise_for_status()
                
                result = response.json()
                embeddings.append(result["data"][0]["embedding"])
            
            return embeddings[0] if len(embeddings) == 1 else embeddings
            
        except Exception as e:
            logger.error(f"Ollama embedding failed: {e}")
            # Return a dummy embedding as fallback
            return [0.0] * 768
    
    async def initialize_knowledge_base(self, knowledge_base_path: str = "./knowledge_base"):
        """
        Load and index all knowledge base files into LightRAG.
        Creates both vector embeddings and knowledge graph.
        """
        kb_path = Path(knowledge_base_path)
        
        if not kb_path.exists():
            logger.warning(f"Knowledge base path {kb_path} does not exist")
            return
        
        logger.info("Initializing knowledge base into LightRAG...")
        
        # Load all text files from knowledge base
        knowledge_texts = []
        for file_path in kb_path.glob("*.txt"):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    knowledge_texts.append({
                        'source': file_path.name,
                        'content': content
                    })
                logger.info(f"Loaded knowledge from {file_path.name}")
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")
        
        # Insert knowledge into LightRAG (builds both vector index and knowledge graph)
        for knowledge in knowledge_texts:
            try:
                # Use async insert method
                await self.rag.ainsert(knowledge['content'])
                logger.debug(f"Indexed {knowledge['source']} into LightRAG")
            except Exception as e:
                logger.error(f"Failed to index {knowledge['source']}: {e}")
        
        logger.info(f"Successfully initialized {len(knowledge_texts)} knowledge documents")
    
    async def query_naive(self, question: str) -> str:
        """
        Basic vector similarity search.
        Good for simple factual questions.
        """
        try:
            result = await self.rag.aquery(question, param=QueryParam(mode="naive"))
            return result
        except Exception as e:
            logger.error(f"Naive query failed: {e}")
            return "I'm having trouble accessing that information right now."
    
    async def query_local(self, question: str) -> str:
        """
        Local knowledge graph search.
        Good for questions about specific entities and their relationships.
        """
        try:
            result = await self.rag.aquery(question, param=QueryParam(mode="local"))
            return result
        except Exception as e:
            logger.error(f"Local query failed: {e}")
            return "I'm having trouble processing that query with local knowledge."
    
    async def query_global(self, question: str) -> str:
        """
        Global knowledge graph search.
        Good for complex questions requiring understanding of broader relationships.
        """
        try:
            result = await self.rag.aquery(question, param=QueryParam(mode="global"))
            return result
        except Exception as e:
            logger.error(f"Global query failed: {e}")
            return "I'm having trouble processing that complex query."
    
    async def query_hybrid(self, question: str) -> str:
        """
        Hybrid search combining vector and graph methods.
        Best for most questions - balances accuracy and comprehensiveness.
        """
        try:
            result = await self.rag.aquery(question, param=QueryParam(mode="hybrid"))
            return result
        except Exception as e:
            logger.error(f"Hybrid query failed: {e}")
            return "I'm having trouble accessing that information."
    
    async def smart_query(self, question: str, context: str = "") -> str:
        """
        Intelligent query routing based on question type.
        Chooses the best search method based on question characteristics.
        """
        question_lower = question.lower()
        
        # Determine best query method based on question type
        if any(word in question_lower for word in ['what is', 'define', 'explain']):
            # Factual questions - use hybrid for comprehensive answers
            method = "hybrid"
        elif any(word in question_lower for word in ['how to', 'procedure', 'steps', 'fix', 'repair']):
            # Procedural questions - use global for comprehensive workflows
            method = "global"
        elif any(word in question_lower for word in ['where', 'location', 'find']):
            # Location/navigation questions - use local for specific details
            method = "local"
        elif any(word in question_lower for word in ['emergency', 'critical', 'failure', 'problem']):
            # Emergency questions - use hybrid for fast, comprehensive answers
            method = "hybrid"
        else:
            # Default to hybrid for balanced results
            method = "hybrid"
        
        logger.debug(f"Using {method} query method for: {question}")
        
        # Add space station context to improve relevance
        if context:
            enhanced_question = f"Context: {context}\n\nQuestion: {question}"
        else:
            enhanced_question = f"In the context of the c-base space station: {question}"
        
        # Execute the chosen query method
        if method == "naive":
            return await self.query_naive(enhanced_question)
        elif method == "local":
            return await self.query_local(enhanced_question)
        elif method == "global":
            return await self.query_global(enhanced_question)
        else:  # hybrid
            return await self.query_hybrid(enhanced_question)
    
    async def get_relevant_context(self, query: str, max_length: int = 500) -> str:
        """
        Get relevant context for a query without generating a full response.
        Useful for augmenting other LLM responses.
        """
        try:
            # Use naive search for quick context retrieval
            context = await self.query_naive(query)
            
            # Truncate if too long
            if len(context) > max_length:
                context = context[:max_length] + "..."
            
            return context
        except Exception as e:
            logger.error(f"Context retrieval failed: {e}")
            return ""
    
    def get_stats(self) -> dict:
        """Get statistics about the knowledge graph."""
        try:
            # This would require accessing LightRAG internals
            # For now, return basic info
            return {
                "working_dir": str(self.working_dir),
                "llm_model": self.llm_model,
                "embedding_model": self.embedding_model,
                "status": "active"
            }
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {"status": "error", "error": str(e)}


# Global instance for use across the application
_space_station_rag = None

def get_rag_system() -> SpaceStationRAG:
    """Get the global RAG system instance."""
    global _space_station_rag
    if _space_station_rag is None:
        _space_station_rag = SpaceStationRAG()
    return _space_station_rag

async def initialize_rag_system():
    """Initialize the global RAG system with knowledge base."""
    rag = get_rag_system()
    await rag.initialize_knowledge_base()
    return rag