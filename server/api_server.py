"""
Simple Flask API server for handling LLM provider switching.
This runs alongside the main bot to provide REST API endpoints.
"""

import json
from flask import Flask, request, jsonify
from flask_cors import CORS
from loguru import logger

from llm_service import switch_llm_provider, set_ollama_model, get_current_llm_info

app = Flask(__name__)
CORS(app)  # Enable CORS for client requests

@app.route('/api/llm-provider', methods=['GET'])
def get_llm_provider():
    """Get current LLM provider information."""
    try:
        info = get_current_llm_info()
        return jsonify({
            "success": True,
            "provider": info["provider"],
            "model": info["model"]
        })
    except Exception as e:
        logger.error(f"Error getting LLM provider info: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/llm-provider', methods=['POST'])
def set_llm_provider():
    """Switch LLM provider and optionally model."""
    try:
        data = request.get_json()
        if not data or 'provider' not in data:
            return jsonify({
                "success": False,
                "error": "Provider not specified"
            }), 400

        provider = data['provider']
        model = data.get('model')  # Optional model parameter

        if provider not in ['ollama', 'openai', 'gpt5']:
            return jsonify({
                "success": False,
                "error": "Invalid provider. Must be 'ollama', 'openai', or 'gpt5'"
            }), 400

        # If model is specified for Ollama, set it using the llm_service
        if provider == 'ollama' and model:
            set_ollama_model(model)
            logger.info(f"Set Ollama model to: {model}")

        # Switch provider
        switch_llm_provider(provider)

        # Get updated info
        info = get_current_llm_info()

        logger.info(f"LLM provider switched to: {provider}")

        return jsonify({
            "success": True,
            "provider": info["provider"],
            "model": info["model"],
            "message": f"Successfully switched to {provider}" + (f" with model {model}" if model else "")
        })

    except ValueError as e:
        logger.error(f"Error switching LLM provider: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 400
    except Exception as e:
        logger.error(f"Unexpected error switching LLM provider: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/api/available-models', methods=['GET'])
def get_available_models():
    """Get available models for each provider."""
    try:
        models = {
            "ollama": [
                {"id": "gpt-oss:20b", "name": "GPT-OSS 20B", "default": True},
                {"id": "gpt-oss:120b", "name": "GPT-OSS 120B", "default": False},
                {"id": "nemotron-3-nano:latest", "name": "Nemotron 3 Nano", "default": False}
            ],
            "openai": [
                {"id": "gpt-4o", "name": "GPT-4o", "default": True}
            ],
            "gpt5": [
                {"id": "gpt-5", "name": "GPT-5", "default": True}
            ]
        }
        return jsonify({
            "success": True,
            "models": models
        })
    except Exception as e:
        logger.error(f"Error getting available models: {e}")
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "service": "LLM API Server"
    })

if __name__ == '__main__':
    logger.info("🌐 Starting LLM API server on port 5001...")
    app.run(host='0.0.0.0', port=5001, debug=False)