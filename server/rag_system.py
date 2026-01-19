"""
RAG (Retrieval-Augmented Generation) system for c-base space station AI.
Provides contextual knowledge retrieval to enhance AI responses.
"""

import os
import glob
from typing import List, Optional
import chromadb
from sentence_transformers import SentenceTransformer
from pipecat.frames.frames import LLMTextFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameProcessor


class RAGKnowledgeBase:
    """Manages vector database and knowledge retrieval"""
    
    def __init__(self, knowledge_dir: str = "./knowledge_base"):
        self.knowledge_dir = knowledge_dir
        self.collection_name = "c_base_knowledge"
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.PersistentClient(path="./rag_db")
        
        # Initialize sentence transformer for embeddings
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Get or create collection
        try:
            self.collection = self.chroma_client.get_collection(name=self.collection_name)
        except:
            self.collection = self.chroma_client.create_collection(name=self.collection_name)
            self._populate_knowledge_base()
    
    def _populate_knowledge_base(self):
        """Load knowledge documents into vector database"""
        if not os.path.exists(self.knowledge_dir):
            os.makedirs(self.knowledge_dir)
            return
            
        documents = []
        metadatas = []
        ids = []
        
        # Load all text files from knowledge directory
        for file_path in glob.glob(os.path.join(self.knowledge_dir, "*.txt")):
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
                
                # Split content into chunks for better retrieval
                chunks = self._chunk_text(content, chunk_size=500, overlap=50)
                
                for i, chunk in enumerate(chunks):
                    documents.append(chunk)
                    metadatas.append({
                        "source": os.path.basename(file_path),
                        "chunk_id": i
                    })
                    ids.append(f"{os.path.basename(file_path)}_{i}")
        
        if documents:
            # Add documents to collection
            self.collection.add(
                documents=documents,
                metadatas=metadatas,
                ids=ids
            )
    
    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append(chunk.strip())
                
        return chunks
    
    def retrieve_context(self, query: str, max_results: int = 3) -> List[str]:
        """Retrieve relevant context for a query"""
        try:
            # Query the vector database
            results = self.collection.query(
                query_texts=[query],
                n_results=max_results
            )
            
            if results['documents'] and results['documents'][0]:
                return results['documents'][0]
            else:
                return []
        except Exception as e:
            print(f"Error retrieving context: {e}")
            return []


class RAGProcessor(FrameProcessor):
    """Pipecat processor that adds RAG context to LLM inputs"""
    
    def __init__(self, knowledge_base: RAGKnowledgeBase):
        super().__init__()
        self.knowledge_base = knowledge_base
        self._context_cache = {}
    
    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        
        # Process transcription frames to add context
        if isinstance(frame, TranscriptionFrame):
            # Get relevant context for the user's input
            user_text = frame.text
            context = self.knowledge_base.retrieve_context(user_text)
            
            if context:
                # Cache context for potential use in LLM response
                self._context_cache[user_text] = context
                
                # Create enhanced transcription with context
                enhanced_frame = TranscriptionFrame(
                    text=user_text,
                    user_id=frame.user_id,
                    timestamp=frame.timestamp
                )
                
                # Add context as a separate information frame
                if context:
                    context_text = f"[RELEVANT CONTEXT: {' | '.join(context[:2])}]"
                    context_frame = TranscriptionFrame(
                        text=context_text,
                        user_id="system_context",
                        timestamp=frame.timestamp
                    )
                    await self.push_frame(context_frame, direction)
        
        await self.push_frame(frame, direction)


class RAGEnhancedLLMContext:
    """Enhanced LLM context that includes RAG-retrieved information"""
    
    def __init__(self, knowledge_base: RAGKnowledgeBase):
        self.knowledge_base = knowledge_base
    
    def enhance_system_prompt(self, original_prompt: str, user_query: Optional[str] = None) -> str:
        """Enhance system prompt with relevant context"""
        enhanced_prompt = original_prompt
        
        if user_query:
            # Retrieve relevant context
            context = self.knowledge_base.retrieve_context(user_query, max_results=2)
            
            if context:
                context_section = "\n\n# RELEVANT STATION KNOWLEDGE\n"
                for i, ctx in enumerate(context, 1):
                    context_section += f"Context {i}: {ctx}\n\n"
                
                context_section += "Use this knowledge to inform your responses when relevant, but maintain your personality and the interactive nature of the game.\n"
                
                # Insert context before the START section
                if "# START" in enhanced_prompt:
                    enhanced_prompt = enhanced_prompt.replace("# START", context_section + "# START")
                else:
                    enhanced_prompt += context_section
        
        return enhanced_prompt


def create_rag_system(knowledge_dir: str = "./knowledge_base") -> tuple[RAGKnowledgeBase, RAGProcessor]:
    """Factory function to create RAG system components"""
    knowledge_base = RAGKnowledgeBase(knowledge_dir)
    rag_processor = RAGProcessor(knowledge_base)
    
    return knowledge_base, rag_processor