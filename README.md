# 🎨 Flux AI Text-to-Image Generator

A local text-to-image generation system using Microsoft's Flux AI model. Generate high-quality images from text descriptions without needing an internet connection after the initial model download.

## ✨ Features

- **Local Generation**: Run completely offline after model download
- **High Quality**: Uses Microsoft's Flux 1.1 Base model for excellent results
- **Flexible Parameters**: Customize image size, generation steps, guidance scale, and more
- **Reproducible Results**: Set random seeds for consistent outputs
- **Multiple Interfaces**: Command-line and interactive modes
- **Cross-Platform**: Works on Windows, macOS, and Linux
- **GPU Acceleration**: Automatic CUDA/MPS detection for faster generation

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Interactive Mode (Recommended for beginners)

```bash
python interactive_flux.py
```

### 3. Run Command-Line Mode

```bash
python flux_text_to_image.py --prompt "A beautiful sunset over mountains"
```

## 📋 Requirements

- **Python**: 3.8 or higher
- **RAM**: Minimum 8GB, recommended 16GB+
- **Storage**: ~4GB for the Flux model
- **GPU**: Optional but recommended (CUDA-compatible NVIDIA GPU or Apple Silicon)

## 🔧 Installation

### Step 1: Clone or Download
Download all files to a directory of your choice.

### Step 2: Install Python Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Verify Installation
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
```

## 📖 Usage

### Interactive Mode (Easiest)

Run the interactive script and follow the prompts:

```bash
python interactive_flux.py
```

The script will guide you through:
- Entering image descriptions
- Setting parameters
- Generating and saving images

### Command-Line Mode

Generate images directly from the command line:

```bash
# Basic usage
python flux_text_to_image.py --prompt "A cat sitting on a windowsill"

# Advanced usage
python flux_text_to_image.py \
    --prompt "A futuristic cityscape at night with neon lights" \
    --negative-prompt "blurry, low quality" \
    --steps 30 \
    --guidance 8.5 \
    --width 1024 \
    --height 768 \
    --seed 42 \
    --output "futuristic_city"
```

### Command-Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `--prompt` | Text description of the image | Required |
| `--negative-prompt` | What to avoid in the image | "" |
| `--steps` | Number of denoising steps | 20 |
| `--guidance` | How closely to follow the prompt | 7.5 |
| `--width` | Image width | 1024 |
| `--height` | Image height | 1024 |
| `--seed` | Random seed for reproducibility | Random |
| `--output` | Output filename | "flux_generated" |
| `--device` | Device (auto/cuda/cpu) | "auto" |

## 🎯 Prompt Tips

### Good Prompts
- Be specific and descriptive
- Include style, lighting, and mood
- Use artistic terms (e.g., "oil painting", "photorealistic", "anime style")

**Examples:**
- "A serene lake at sunset with golden reflections, oil painting style"
- "A cozy coffee shop interior with warm lighting, photorealistic"
- "A majestic dragon flying over mountains, fantasy art style"

### Negative Prompts
Use to avoid unwanted elements:
- "blurry, low quality, distorted, watermark"
- "text, writing, signature"
- "extra limbs, deformed anatomy"

## ⚙️ Advanced Configuration

### Model Selection
The default model is `microsoft/Flux-1.1-Base`. You can modify this in the code:

```python
generator.load_model("microsoft/Flux-1.1-Base")
```

### Performance Optimization

#### For GPU Users:
- Ensure CUDA is properly installed
- The script automatically detects and uses CUDA
- Use `--device cuda` to force GPU usage

#### For Apple Silicon Users:
- The script automatically detects and uses MPS
- Use `--device mps` to force MPS usage

#### For CPU Users:
- Use `--device cpu` to force CPU usage
- Generation will be slower but still functional

### Memory Management
- Reduce image dimensions for lower memory usage
- Lower the number of inference steps for faster generation
- Close other applications to free up RAM

## 🐛 Troubleshooting

### Common Issues

#### 1. "CUDA out of memory"
- Reduce image dimensions (e.g., 512x512 instead of 1024x1024)
- Lower the number of inference steps
- Close other GPU-intensive applications

#### 2. "Model loading failed"
- Check internet connection for initial download
- Ensure sufficient disk space (~4GB)
- Try running with `--device cpu` as fallback

#### 3. "Slow generation"
- Use GPU if available
- Reduce image dimensions
- Lower inference steps (trade quality for speed)

#### 4. "Import errors"
- Ensure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version (3.8+ required)

### Performance Tips

- **First run**: Model download takes 5-10 minutes
- **Subsequent runs**: Model loads in ~30 seconds
- **Generation time**: 10-60 seconds depending on hardware and parameters
- **Image quality**: Higher steps = better quality but slower generation

## 📁 File Structure

```
gen-ai/
├── flux_text_to_image.py      # Main generation class
├── interactive_flux.py        # Interactive interface
├── requirements.txt           # Python dependencies
├── README.md                 # This file
└── generated_images/         # Output directory (created automatically)
```

## 🔄 Updates and Maintenance

### Updating Dependencies
```bash
pip install --upgrade -r requirements.txt
```

### Model Updates
The script automatically downloads the latest Flux model version. To force re-download, delete the cached model files in your Hugging Face cache directory.

## 📚 Additional Resources

- [Flux Model Documentation](https://huggingface.co/microsoft/Flux-1.1-Base)
- [Diffusers Library](https://github.com/huggingface/diffusers)
- [PyTorch Documentation](https://pytorch.org/docs/)

## 🤝 Contributing

Feel free to:
- Report bugs and issues
- Suggest improvements
- Share generated images and prompts
- Contribute code enhancements

## 📄 License

This project is open source. The Flux model is subject to Microsoft's license terms.

## 🙏 Acknowledgments

- Microsoft for the Flux AI model
- Hugging Face for the Diffusers library
- The open-source AI community

---

**Happy Image Generation! 🎨✨**
