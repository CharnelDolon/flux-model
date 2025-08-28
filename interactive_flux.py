#!/usr/bin/env python3
"""
Interactive Flux Text-to-Image Generation
A user-friendly interface for generating images with Flux AI model.
"""

from flux_text_to_image import FluxTextToImage
import os

def get_user_input():
    """Get user input for image generation."""
    print("\n" + "="*50)
    print("🎨 Flux AI Text-to-Image Generator 🎨")
    print("="*50)
    
    prompt = input("\n📝 Enter your image description: ").strip()
    if not prompt:
        print("❌ Prompt cannot be empty!")
        return None
    
    negative_prompt = input("🚫 Enter what to avoid (optional): ").strip()

    # Get image dimensions
    try:
        width = int(input("📏 Image width (default 1024): ") or "1024")
        height = int(input("📐 Image height (default 1024): ") or "1024")
    except ValueError:
        print("❌ Invalid dimensions, using defaults (1024x1024)")
        width, height = 1024, 1024
    
    # Get generation parameters
    try:
        steps = int(input("🔄 Number of steps (default 20): ") or "20")
        guidance = float(input("🎯 Guidance scale (default 7.5): ") or "7.5")
    except ValueError:
        print("❌ Invalid parameters, using defaults")
        steps, guidance = 20, 7.5
    
    # Get seed for reproducibility
    seed_input = input("🎲 Random seed (optional, press Enter for random): ").strip()
    seed = int(seed_input) if seed_input else None
    
    # Get output filename
    filename = input("💾 Output filename (default 'flux_generated'): ").strip()
    if not filename:
        filename = "flux_generated"
    
    return {
        'prompt': prompt,
        'negative_prompt': negative_prompt,
        'width': width,
        'height': height,
        'steps': steps,
        'guidance': guidance,
        'seed': seed,
        'filename': filename
    }

def main():
    print("🚀 Initializing Flux AI Text-to-Image Generator...")
    
    # Initialize the generator
    try:
        generator = FluxTextToImage()
        print("✅ Generator initialized successfully!")
    except Exception as e:
        print(f"❌ Failed to initialize generator: {e}")
        return
    
    while True:
        # Get user input
        params = get_user_input()
        if params is None:
            continue
        
        print(f"\n🎯 Generating image with parameters:")
        print(f"   Prompt: {params['prompt']}")
        print(f"   Negative: {params['negative_prompt']}")
        print(f"   Size: {params['width']}x{params['height']}")
        print(f"   Steps: {params['steps']}")
        print(f"   Guidance: {params['guidance']}")
        if params['seed']:
            print(f"   Seed: {params['seed']}")
        
        try:
            # Load model (only once)
            if generator.pipeline is None:
                generator.load_model()
            
            # Generate image
            image = generator.generate_image(
                prompt=params['prompt'],
                negative_prompt=params['negative_prompt'],
                num_inference_steps=params['steps'],
                guidance_scale=params['guidance'],
                width=params['width'],
                height=params['height'],
                seed=params['seed']
            )
            
            # Save image
            filepath = generator.save_image(image, params['filename'])
            print(f"🎉 Image saved successfully to: {filepath}")
            
        except Exception as e:
            print(f"❌ Error generating image: {e}")
        
        # Ask if user wants to generate another image
        another = input("\n🔄 Generate another image? (y/n): ").strip().lower()
        if another not in ['y', 'yes', '']:
            break
    
    print("\n👋 Done.")

if __name__ == "__main__":
    main()
