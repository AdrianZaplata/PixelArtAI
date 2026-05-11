from pathlib import Path
from PIL import Image
import json

# Wejście (32x32)
RAW_ROOT = Path("dataset_raw_32")
CATEGORIES = {
    "characters": "<first-char>",
    "tiles": "<first-tile>",
    "props": "<first-prop>",
}

# Wyjście (512x512)
OUT_ROOT = Path("dataset_512")
OUT_IMG_DIR = OUT_ROOT / "train"
OUT_META = OUT_ROOT / "metadata.jsonl"

STYLE_TOKEN = "<first-style>"
SCALE = 16  # 32*16 = 512

# Jeśli chcesz spłaszczyć przezroczystość na tło, ustaw np. (0, 0, 0) albo inny kolor.
# Jeśli None -> zapisuje RGBA (przezroczystość zostaje).
BG_COLOR = None  # np. (32, 32, 32)

CAPTIONS = {
    "characters": f"{STYLE_TOKEN}, <first-char>, pixel art sprite, chibi character, facing down, 3/4 top-down view, resurrect-64 palette, game-ready",
    "tiles":      f"{STYLE_TOKEN}, <first-tile>, pixel art seamless tile, top-down floor tile, resurrect-64 palette, game-ready",
    "props":      f"{STYLE_TOKEN}, <first-prop>, pixel art prop, 3/4 top-down view, resurrect-64 palette, game-ready",
}

def load_and_prepare(src_path: Path) -> Image.Image:
    img = Image.open(src_path).convert("RGBA")

    # Opcjonalnie spłaszcz na tło (RGB), jeśli BG_COLOR ustawione
    if BG_COLOR is not None:
        bg = Image.new("RGBA", img.size, BG_COLOR + (255,))
        img = Image.alpha_composite(bg, img).convert("RGB")

    # Upscale NN
    w, h = img.size
    up = img.resize((w * SCALE, h * SCALE), resample=Image.NEAREST)
    return up

def main():
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    total = 0

    for cat, cat_token in CATEGORIES.items():
        in_dir = RAW_ROOT / cat
        files = sorted(in_dir.glob("*.png"))

        if not files:
            print(f"WARNING: no PNGs in {in_dir.resolve()}")
            continue

        for src in files:
            total += 1
            out_name = f"{cat}__{src.stem}.png"
            out_path = OUT_IMG_DIR / out_name

            up = load_and_prepare(src)
            up.save(out_path)

            rec = {
                "file_name": f"train/{out_name}",
                "text": CAPTIONS[cat].replace(CATEGORIES[cat], cat_token),  # w razie gdybyś zmienił tokeny w CATEGORIES
            }
            records.append(rec)

    if total == 0:
        raise SystemExit(f"No PNG files found under: {RAW_ROOT.resolve()}")

    with OUT_META.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"Done. Converted: {total} images")
    print(f"Images -> {OUT_IMG_DIR.resolve()}")
    print(f"Metadata -> {OUT_META.resolve()}")
    print(f"BG_COLOR -> {BG_COLOR}")

if __name__ == "__main__":
    main()
