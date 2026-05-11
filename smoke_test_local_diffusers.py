import torch
from diffusers import StableDiffusionPipeline
from pathlib import Path
from datetime import datetime

MODEL_DIR = "sd15_diffusers_local"
HERE = Path(__file__).resolve().parent

def main():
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

    prompt = "chibi farmer character, facing down, 3/4 top-down view, pixel art sprite"
    gen = torch.Generator(device=device).manual_seed(123)

    
    img = pipe(prompt, num_inference_steps=25, guidance_scale=7.5, generator=gen).images[0]
    
    out_dir = HERE / "Outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"gen_{stamp}.png"
    img.save(out_path)
    print("Saved:", out_path)

if __name__ == "__main__":
    main()
