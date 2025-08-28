#!/usr/bin/env python3
"""
Flux Text-to-Image Generation
A local text-to-image generation system using the Flux AI model.
"""

import os
import torch
from diffusers import FluxPipeline
from PIL import Image
import argparse
from pathlib import Path
import time

class FluxTextToImage:
    def __init__(self, device="auto"):
        """
        Initialize the Flux text-to-image pipeline.
        
        Args:
            device (str): Device to run the model on ('auto', 'cuda', 'cpu')
        """
        self.device = self._get_device(device)
        self.pipeline = None
        print(f"Using device: {self.device}")
        
    def _get_device(self, device):
        """Determine the best available device."""
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif torch.backends.mps.is_available():
                return "mps"
            else:
                return "cpu"
        return device
    
    def load_model(self, model_id="microsoft/Flux-1.1-Base"):
        """
        Load the Flux model.
        
        Args:
            model_id (str): Hugging Face model ID for Flux
        """
        print(f"Loading Flux model: {model_id}")
        print("This may take a few minutes on first run...")
        
        try:
            self.pipeline = FluxPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                use_safetensors=True
            )
            
            if self.device == "cuda":
                self.pipeline = self.pipeline.to("cuda")
            elif self.device == "mps":
                self.pipeline = self.pipeline.to("mps")
                
            print("Model loaded successfully!")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Trying to load with different settings...")
            
            try:
                self.pipeline = FluxPipeline.from_pretrained(
                    model_id,
                    torch_dtype=torch.float32,
                    use_safetensors=False
                )
                
                if self.device == "cuda":
                    self.pipeline = self.pipeline.to("cuda")
                elif self.device == "mps":
                    self.pipeline = self.pipeline.to("mps")
                    
                print("Model loaded successfully with fallback settings!")
                
            except Exception as e2:
                print(f"Failed to load model: {e2}")
                raise
    
    def generate_image(self, prompt, negative_prompt="", num_inference_steps=20, 
                      guidance_scale=7.5, width=1024, height=1024, seed=None):
        """
        Generate an image from text prompt.
        
        Args:
            prompt (str): Text description of the image to generate
            negative_prompt (str): Text description of what to avoid
            num_inference_steps (int): Number of denoising steps
            guidance_scale (float): How closely to follow the prompt
            width (int): Image width
            height (int): Image height
            seed (int): Random seed for reproducibility
            
        Returns:
            PIL.Image: Generated image
        """
        if self.pipeline is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        
        print(f"Generating image: '{prompt}'")
        print(f"Parameters: {num_inference_steps} steps, guidance={guidance_scale}, size={width}x{height}")
        
        start_time = time.time()
        
        try:
            with torch.no_grad():
                image = self.pipeline(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    width=width,
                    height=height,
                ).images[0]
            
            generation_time = time.time() - start_time
            print(f"Image generated in {generation_time:.2f} seconds")
            
            return image
            
        except Exception as e:
            print(f"Error generating image: {e}")
            raise
    
    def save_image(self, image, filename, output_dir="generated_images"):
        """
        Save the generated image to disk.
        
        Args:
            image (PIL.Image): Image to save
            filename (str): Name of the file
            output_dir (str): Directory to save the image in
        """
        # Create output directory if it doesn't exist
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Ensure filename has .png extension
        if not filename.endswith('.png'):
            filename += '.png'
        
        filepath = os.path.join(output_dir, filename)
        image.save(filepath)
        print(f"Image saved to: {filepath}")
        return filepath

def main():
    parser = argparse.ArgumentParser(description="Generate images using Flux AI model")
    parser.add_argument("--prompt", type=str, required=True, help="Text description of the image")
    parser.add_argument("--negative-prompt", type=str, default="", help="What to avoid in the image")
    parser.add_argument("--steps", type=int, default=20, help="Number of inference steps")
    parser.add_argument("--guidance", type=float, default=7.5, help="Guidance scale")
    parser.add_argument("--width", type=int, default=1024, help="Image width")
    parser.add_argument("--height", type=int, default=1024, help="Image height")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--output", type=str, default="flux_generated", help="Output filename")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto/cuda/cpu)")
    
    args = parser.parse_args()
    
    # Initialize the generator
    generator = FluxTextToImage(device=args.device)
    
    try:
        # Load the model
        generator.load_model()
        
        # Generate the image
        image = generator.generate_image(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            width=args.width,
            height=args.height,
            seed=args.seed
        )
        
        # Save the image
        generator.save_image(image, args.output)
        
        print("Image generation completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
