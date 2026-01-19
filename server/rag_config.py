"""
Configuration settings for optimized RAG system.
"""

# Performance tuning configurations
RAG_PERFORMANCE_CONFIGS = {
    "development": {
        "cache_size": 500,
        "batch_size": 5,
        "chunk_size": 300,
        "chunk_overlap": 30,
        "search_top_k": 3,
        "max_context_length": 800,
        "embedding_timeout": 30,
        "llm_timeout": 60,
        "connection_pool_size": 5,
        "connection_pool_per_host": 3
    },
    
    "production": {
        "cache_size": 2000,
        "batch_size": 20,
        "chunk_size": 400,
        "chunk_overlap": 50,
        "search_top_k": 5,
        "max_context_length": 1200,
        "embedding_timeout": 45,
        "llm_timeout": 90,
        "connection_pool_size": 20,
        "connection_pool_per_host": 10
    },
    
    "high_performance": {
        "cache_size": 5000,
        "batch_size": 30,
        "chunk_size": 500,
        "chunk_overlap": 75,
        "search_top_k": 7,
        "max_context_length": 1500,
        "embedding_timeout": 60,
        "llm_timeout": 120,
        "connection_pool_size": 30,
        "connection_pool_per_host": 15
    },
    
    "low_latency": {
        "cache_size": 1000,
        "batch_size": 5,
        "chunk_size": 200,
        "chunk_overlap": 20,
        "search_top_k": 2,
        "max_context_length": 400,
        "embedding_timeout": 10,
        "llm_timeout": 20,
        "connection_pool_size": 5,
        "connection_pool_per_host": 3
    }
}

def get_rag_config(environment: str = "development") -> dict:
    """Get RAG configuration for specific environment."""
    return RAG_PERFORMANCE_CONFIGS.get(environment, RAG_PERFORMANCE_CONFIGS["development"])

def create_optimized_rag(environment: str = "production", embedding_base_url: str = None):
    """Create an optimized RAG system for the given environment."""
    from simple_rag_system import SimpleSpaceStationRAG

    config = get_rag_config(environment)

    kwargs = {
        "cache_size": config["cache_size"],
        "batch_size": config["batch_size"]
    }

    # Add embedding_base_url if provided
    if embedding_base_url:
        kwargs["embedding_base_url"] = embedding_base_url

    return SimpleSpaceStationRAG(**kwargs)