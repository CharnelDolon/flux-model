#!/usr/bin/env python3
"""
Example usage of Flux Text-to-Image Generator
This script demonstrates how to use the FluxTextToImage class programmatically.
"""

from flux_text_to_image import FluxTextToImage
import time

def main():
    print("🚀 Flux AI Text-to-Image Example")
    print("=" * 40)
    
    # Initialize the generator
    generator = FluxTextToImage()
    
    # Example prompts
    examples = [
        {
            "prompt": "A serene mountain landscape at sunset with golden light, oil painting style",
            "negative_prompt": "blurry, low quality, distorted",
            "filename": "mountain_sunset"
        },
        {
            "prompt": "A cozy coffee shop interior with warm lighting and people reading books, photorealistic",
            "negative_prompt": "dark, gloomy, empty",
            "filename": "cozy_coffee_shop"
        },
        {
            "prompt": "A futuristic cityscape at night with neon lights and flying cars, sci-fi art style",
            "negative_prompt": "old, traditional, daytime",
            "filename": "futuristic_city"
        }
    ]
    
    try:
        # Load the model (this happens only once)
        print("📥 Loading Flux model...")
        generator.load_model()
        print("✅ Model loaded successfully!")
        
        # Generate images for each example
        for i, example in enumerate(examples, 1):
            print(f"\n🎨 Generating image {i}/{len(examples)}")
            print(f"Prompt: {example['prompt']}")
            
            # Generate the image
            image = generator.generate_image(
                prompt=example['prompt'],
                negative_prompt=example['negative_prompt'],
                num_inference_steps=20,
                guidance_scale=7.5,
                width=1024,
                height=1024,
                seed=42  # Fixed seed for reproducible results
            )
            
            # Save the image
            filepath = generator.save_image(image, example['filename'])
            print(f"✅ Image saved: {filepath}")
            
            # Small delay between generations
            if i < len(examples):
                print("⏳ Waiting 2 seconds before next generation...")
                time.sleep(2)
        
        print(f"\n🎉 All {len(examples)} images generated successfully!")
        print("Check the 'generated_images' folder for your images.")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
