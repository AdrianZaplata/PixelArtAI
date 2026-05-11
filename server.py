"""
Flask server for Stable Diffusion image generation.
Provides REST API for the Unity Editor plugin.
"""

import torch
import base64
import io
import time
import random
from flask import Flask, request, jsonify
from flask_cors import CORS
from diffusers import StableDiffusionPipeline
from pathlib import Path

app = Flask(__name__)
CORS(app)

MODEL_DIR = "sd15_diffusers_local"
HERE = Path(__file__).resolve().parent

# Global pipeline instance (loaded once at startup)
pipe = None
device = None


def load_model():
    """Load the Stable Diffusion model into memory."""
    global pipe, device

    print("Loading Stable Diffusion model...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL_DIR,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
        local_files_only=True,
    ).to(device)

    if device == "cuda":
        pipe.enable_attention_slicing()

    print(f"Model loaded on {device}")


def generate_image(prompt, num_inference_steps=25, guidance_scale=7.5,
                   seed=-1, width=512, height=512):
    """
    Generate an image from a text prompt.

    Args:
        prompt: Text description of the image to generate
        num_inference_steps: Number of denoising steps (default 25)
        guidance_scale: How closely to follow the prompt (default 7.5)
        seed: Random seed (-1 for random)
        width: Image width in pixels
        height: Image height in pixels

    Returns:
        tuple: (PIL Image, seed used)
    """
    if seed == -1:
        seed = random.randint(0, 2**32 - 1)

    generator = torch.Generator(device=device).manual_seed(seed)

    image = pipe(
        prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
        width=width,
        height=height,
    ).images[0]

    return image, seed


def image_to_base64(image):
    """Convert PIL Image to base64 encoded PNG string."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "model_loaded": pipe is not None,
        "device": device,
    })


@app.route("/generate", methods=["POST"])
def generate():
    """
    Generate an image from a prompt.

    Request JSON:
    {
        "prompt": "pixel art sprite, chibi character",
        "num_inference_steps": 25,
        "guidance_scale": 7.5,
        "seed": -1,
        "width": 512,
        "height": 512
    }

    Response JSON:
    {
        "success": true,
        "image_base64": "<base64 encoded PNG>",
        "seed_used": 12345,
        "generation_time_ms": 2500
    }
    """
    if pipe is None:
        return jsonify({
            "success": False,
            "error": "Model not loaded",
        }), 503

    try:
        data = request.get_json()

        prompt = data.get("prompt", "")
        if not prompt:
            return jsonify({
                "success": False,
                "error": "Prompt is required",
            }), 400

        num_inference_steps = int(data.get("num_inference_steps", 25))
        guidance_scale = float(data.get("guidance_scale", 7.5))
        seed = int(data.get("seed", -1))
        width = int(data.get("width", 512))
        height = int(data.get("height", 512))

        # Clamp values to reasonable ranges
        num_inference_steps = max(1, min(100, num_inference_steps))
        guidance_scale = max(1.0, min(30.0, guidance_scale))
        width = max(64, min(1024, width))
        height = max(64, min(1024, height))

        start_time = time.time()
        image, seed_used = generate_image(
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            width=width,
            height=height,
        )
        generation_time_ms = int((time.time() - start_time) * 1000)

        image_base64 = image_to_base64(image)

        return jsonify({
            "success": True,
            "image_base64": image_base64,
            "seed_used": seed_used,
            "generation_time_ms": generation_time_ms,
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
        }), 500


@app.route("/status", methods=["GET"])
def status():
    """Get server status information."""
    return jsonify({
        "status": "running",
        "model_loaded": pipe is not None,
        "device": device,
        "cuda_available": torch.cuda.is_available(),
    })


if __name__ == "__main__":
    load_model()
    print("Starting server on http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
