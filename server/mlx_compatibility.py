"""
Compatibility patches for MLX packages with version mismatches.
This module applies patches automatically when imported.
"""

# Apply patches immediately when this module is imported
try:
    import mlx_lm.utils
    import mlx_lm.convert
    
    # Patch missing save_model function
    if not hasattr(mlx_lm.utils, 'save_model'):
        mlx_lm.utils.save_model = mlx_lm.utils.save_weights
        print("Applied MLX compatibility patch: save_model -> save_weights")
        
    # Patch missing mixed_quant_predicate_builder function
    if not hasattr(mlx_lm.convert, 'mixed_quant_predicate_builder'):
        # Create a dummy function that matches expected signature
        def dummy_mixed_quant_predicate_builder(*args, **kwargs):
            """Dummy function for compatibility - returns None to disable mixed quantization."""
            return None
        mlx_lm.convert.mixed_quant_predicate_builder = dummy_mixed_quant_predicate_builder
        print("Applied MLX compatibility patch: mixed_quant_predicate_builder (dummy)")
        
    PATCHES_APPLIED = True
    
except ImportError:
    # MLX packages not available, patches not needed
    PATCHES_APPLIED = False
except Exception as e:
    print(f"Warning: Could not apply MLX compatibility patches: {e}")
    PATCHES_APPLIED = False

def apply_mlx_compatibility_patches():
    """Apply compatibility patches for MLX package version mismatches."""
    return PATCHES_APPLIED