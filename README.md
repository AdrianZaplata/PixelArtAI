# PixelArtAi

Local Stable Diffusion 1.5 backend with pixel-art-focused LoRA training pipeline. Exposes a small Flask API for text-to-image generation and ships reference configs for fine-tuning LoRAs on top-down pixel art sprites.

## Stack

- Python, PyTorch, `diffusers`, `transformers`
- Flask + flask-cors for the HTTP API
- LoRA training via kohya-ss / `sd-scripts`-compatible configs

## Layout

```
server.py                      Flask backend exposing /health and /generate
prepare_dataset.py             Caption / dataset prep helper for LoRA training
smoke_test_local_diffusers.py  Sanity check that the local SD pipeline loads
requirements.txt               Python deps
start_server.cmd               Launches server.py on Windows
run_smoke.cmd                  Runs smoke_test_local_diffusers.py on Windows
001_first_training_settings.json,
002_first_training_settings.json
                               Reference LoRA training configs (paths blanked)
```

## Setup

```
python -m venv .venv
.\.venv\Scripts\activate            # Windows
# source .venv/bin/activate         # macOS / Linux
pip install -r requirements.txt
```

Download Stable Diffusion 1.5 weights into `sd15_diffusers_local/` (not redistributed here). The directory must contain `model_index.json` plus the standard subdirs: `unet/`, `text_encoder/`, `vae/`, `tokenizer/`, `scheduler/`, `feature_extractor/`.

## Run

```
python server.py
```

Server listens on `http://localhost:5000`.

### Endpoints

- `GET /health` — returns `{ status, model_loaded, device }`.
- `POST /generate` — body `{ prompt, num_inference_steps?, guidance_scale?, seed?, width?, height? }`, returns base64-encoded PNG.

## LoRA training

Reference configs (`001_first_training_settings.json`, `002_first_training_settings.json`) are sd-scripts-compatible. Edit the `*_dir` and `pretrained_model_name_or_path` fields to point at your local paths before training.

## Assets not included

- **Stable Diffusion 1.5 weights** — download from Hugging Face.
- **Trained LoRA checkpoints** — not redistributed.
- **Training dataset** — derived from third-party art, not included.
- **Cainos "Pixel Art Top Down - Village"** — commercial Unity Asset Store pack referenced by the LoRA training set; not bundled.

## License

Source: TBD — add a `LICENSE` file before publishing.

Third-party: SD 1.5 is under CreativeML OpenRAIL-M; any redistributed prompt/style references may carry their own terms.
