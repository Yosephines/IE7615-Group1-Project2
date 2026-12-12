"""Copy the images used by the slides into presentation/assets/ as small JPEGs.

Every image is a generated output already committed under results/ (no real COCO photos,
so the slides need no photo attribution). Run from the repository root:

    python presentation/make_assets.py
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "presentation" / "assets"
QUANT = ROOT / "results" / "milestone03_quantitative_results" / "generated"  # notebook 08, Tesla T4
COMPARISON = ROOT / "results" / "milestone03_comparison" / "images"          # notebook 11, M1 Max
DEMO = ROOT / "results" / "demo" / "images"                                  # notebook 12, M1 Max

SOURCES = {
    # final evaluation run (chosen setting), the six examples of the final report's Figure 4
    **{f"eval_{p}": QUANT / f"{p}_seed{10000 + int(p[1:])}.png" for p in ("e090", "e007", "e034", "e044", "e056", "e100")},
    # the five pipeline variants on the same caption and seed
    **{f"variant_{v}_{p}": COMPARISON / v / f"{p}_seed{10000 + int(p[1:])}.png"
       for v in ("pndm_25", "dpmpp_25", "dpmpp_10", "dpmpp_25_g3", "dpmpp_25_g1") for p in ("e096", "e044")},
    # live demo shots (new prompts)
    **{f"demo_{path.stem}": path for path in sorted(DEMO.glob("*.png"))},
}


def main(size: int = 480, quality: int = 82):
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, source in SOURCES.items():
        image = Image.open(source).convert("RGB").resize((size, size), Image.LANCZOS)
        image.save(ASSETS / f"{name}.jpg", quality=quality, optimize=True, progressive=True)
    print(f"{len(SOURCES)} images in {ASSETS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
