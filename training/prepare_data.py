import argparse
import math
import tempfile
from pathlib import Path

from PIL import Image


DEFAULT_MIP_DIR = Path(__file__).resolve().parents[1] / "data" / "mips"


def make_demo(size: int) -> Image.Image:
    """Generate a deterministic image with smooth and sharp detail."""
    pixels = bytearray()
    for y in range(size):
        v = (y + 0.5) / size
        for x in range(size):
            u = (x + 0.5) / size
            bands = 0.5 + 0.5 * math.cos(math.tau * (2 * u + 3 * v))
            radius = math.hypot(u - 0.55, v - 0.45)
            ripples = 0.5 + 0.5 * math.cos(math.tau * 9 * radius)
            checker = (int(u * 8) + int(v * 8)) % 2

            red = 0.15 + 0.45 * u + 0.25 * bands + 0.15 * checker
            green = 0.10 + 0.45 * v + 0.30 * ripples + 0.15 * (1 - checker)
            blue = 0.14 + 0.35 * (1 - u) + 0.36 * bands + 0.15 * ripples
            pixels.extend((round(red * 255), round(green * 255), round(blue * 255)))
    return Image.frombytes("RGB", (size, size), bytes(pixels))


def load_square_rgb(path: Path, size: int) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGBA")
    scale = size / max(image.size)
    width = max(1, int(image.width * scale))
    height = max(1, int(image.height * scale))
    resized = image.resize((width, height), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (size, size))
    offset = ((size - width) // 2, (size - height) // 2)
    canvas.paste(resized, offset, resized)
    return canvas


def write_mips(image: Image.Image, destination: Path) -> int:
    if destination.is_symlink() or (
        destination.exists() and (not destination.is_dir() or any(destination.iterdir()))
    ):
        raise FileExistsError(f"Choose a new or empty mip directory: {destination}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    level_count = image.width.bit_length()
    with tempfile.TemporaryDirectory(prefix=".prepare-mips-", dir=destination.parent) as folder:
        staging = Path(folder) / "mips"
        staging.mkdir()
        for level in range(level_count):
            image.save(staging / f"mip_{level}.png")
            if image.width > 1:
                side = image.width // 2
                image = image.resize((side, side), Image.Resampling.LANCZOS)

        if destination.exists():
            destination.rmdir()
        staging.rename(destination)
    return level_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a square RGB texture and its mip chain.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", type=Path, help="Use your own source image.")
    inputs.add_argument("--demo", action="store_true", help="Generate a procedural texture.")
    parser.add_argument(
        "--size", type=int, help="Square power-of-two side (default: 1024 for input, 128 for demo)."
    )
    parser.add_argument(
        "--mip-dir", type=Path, default=DEFAULT_MIP_DIR, help="New or empty output directory."
    )
    args = parser.parse_args()

    size = args.size
    if size is None:
        size = 128 if args.demo else 1024
    if size < 1 or size > 1024 or size & (size - 1):
        parser.error("--size must be a power of two between 1 and 1024.")

    try:
        image = make_demo(size) if args.demo else load_square_rgb(args.input, size)
        count = write_mips(image, args.mip_dir)
    except OSError as error:
        parser.error(str(error))
    print(f"Generated {count} RGB mip levels ({size}x{size} to 1x1) in {args.mip_dir}")


if __name__ == "__main__":
    main()
