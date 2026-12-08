#!/usr/bin/env python3
"""Chinese whispers for algorithms.

One round is a lossy channel chain:

    render -> JPEG -> palette quantization -> contour vectorization ->
    primitive recognition -> render

Every stage keeps only what it considers important: DCT keeps low frequencies,
the palette keeps eight colors, the vectorizer keeps long straight boundaries,
the recognizer keeps a small shape vocabulary, the renderer keeps the largest
shapes. Repeating the chain turns those preferences into an attractor.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import subprocess
import time

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import ConvexHull
from skimage.measure import approximate_polygon, find_contours

EDGE_THRESHOLD = 24.0
EARLY_STOP_MAD = 0.05
EARLY_STOP_ROUNDS = 20


@dataclass
class Shape:
    kind: str
    points: np.ndarray  # (N, 2) in (x, y); circles store [[cx, cy], [r, 0]]
    color: int
    area: float
    circularity: float


# ---------------------------------------------------------------- seed / color

def load_seed(path: Path, size: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    return img.resize((size, size), Image.LANCZOS)


def extract_palette(img: Image.Image, k: int) -> np.ndarray:
    """Freeze the recognizer's color vocabulary with k-means on the seed."""
    arr = np.asarray(img, dtype=np.float64).reshape(-1, 3)
    rng = np.random.default_rng(0)
    sample = arr[rng.choice(len(arr), size=min(len(arr), 40_000), replace=False)]

    q = img.quantize(colors=k, method=Image.Quantize.MEDIANCUT)
    palette = np.array(q.getpalette()[: k * 3], dtype=np.float64).reshape(-1, 3)
    if len(palette) < k:
        palette = np.resize(palette, (k, 3))

    for _ in range(12):
        dist = ((sample[:, None, :] - palette[None, :, :]) ** 2).sum(-1)
        labels = dist.argmin(1)
        for j in range(k):
            members = labels == j
            if members.any():
                palette[j] = sample[members].mean(0)
    return palette


def quantize(img: Image.Image, palette: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float64)
    dist = ((arr[:, :, None, :] - palette[None, None, :, :]) ** 2).sum(-1)
    return dist.argmin(-1).astype(np.int16)


# ------------------------------------------------------------------- geometry

def polygon_area(points: np.ndarray) -> float:
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygon_perimeter(points: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(np.vstack([points, points[:1]]), axis=0), axis=1).sum())


def polygon_centroid(points: np.ndarray) -> np.ndarray:
    x = points[:, 0]
    y = points[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = cross.sum() / 2.0
    if abs(area) < 1e-9:
        return points.mean(0)
    cx = ((x + np.roll(x, -1)) * cross).sum() / (6.0 * area)
    cy = ((y + np.roll(y, -1)) * cross).sum() / (6.0 * area)
    return np.array([cx, cy])


def rotate(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.column_stack([
        points[:, 0] * c - points[:, 1] * s,
        points[:, 0] * s + points[:, 1] * c,
    ])


def min_area_rect(points: np.ndarray) -> np.ndarray | None:
    if len(points) < 3:
        return None
    try:
        hull = points[ConvexHull(points).vertices]
    except Exception:
        return None
    best = None
    for i in range(len(hull)):
        p0, p1 = hull[i], hull[(i + 1) % len(hull)]
        angle = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
        rot = rotate(hull, -angle)
        lo, hi = rot.min(0), rot.max(0)
        area = float((hi[0] - lo[0]) * (hi[1] - lo[1]))
        if best is None or area < best[0]:
            best = (area, angle, lo, hi)
    _, angle, lo, hi = best
    corners = np.array([
        [lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]],
    ])
    return rotate(corners, angle)


def mask_to_polygons(mask: np.ndarray, tolerance: float, min_area: float) -> list[np.ndarray]:
    padded = np.pad(mask.astype(np.uint8), 1)
    polygons = []
    for contour in find_contours(padded, 0.5):
        contour = contour - 1.0  # undo padding; contour is (row, col)
        if len(contour) < 3:
            continue
        simplified = approximate_polygon(contour, tolerance=tolerance)
        pts = np.column_stack([simplified[:, 1], simplified[:, 0]]).astype(np.float64)
        if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
            pts = pts[:-1]
        if len(pts) >= 3 and abs(polygon_area(pts)) >= min_area:
            polygons.append(pts)
    return polygons


def classify(points: np.ndarray) -> Shape | None:
    """The recognizer only knows five primitives; everything else degrades."""
    if len(points) < 3:
        return None
    area = abs(polygon_area(points))
    if area < 1.0:
        return None
    perimeter = polygon_perimeter(points)
    circularity = 4.0 * math.pi * area / (perimeter * perimeter) if perimeter else 0.0

    if circularity >= 0.82 and len(points) >= 8:
        center = polygon_centroid(points)
        radius = math.sqrt(area / math.pi)
        return Shape("circle", np.array([center, [radius, 0.0]]), -1, area, circularity)

    if len(points) == 3:
        return Shape("triangle", points, -1, area, circularity)

    if len(points) == 4:
        rect = min_area_rect(points)
        if rect is not None:
            rect_area = abs(polygon_area(rect))
            if rect_area > 0 and rect_area / area < 1.06:
                return Shape("rectangle", rect, -1, area, circularity)
        return Shape("quad", points, -1, area, circularity)

    return Shape("polygon", points, -1, area, circularity)


# --------------------------------------------------------------------- stages

def jpeg_roundtrip(img: Image.Image, quality: int) -> tuple[Image.Image, int]:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality, subsampling=2)
    size = buf.tell()
    buf.seek(0)
    return Image.open(buf).convert("RGB"), size


def vectorize(labels: np.ndarray, tolerance: float, min_area: float, top_n: int):
    counts = np.bincount(labels.ravel())
    background = int(counts.argmax())
    shapes: list[Shape] = []
    raw_polygons: list[np.ndarray] = []
    for color in range(len(counts)):
        if counts[color] == 0:
            continue
        mask = labels == color
        for polygon in mask_to_polygons(mask, tolerance, min_area):
            raw_polygons.append(polygon)
            shape = classify(polygon)
            if shape is not None:
                shape.color = color
                shapes.append(shape)
    shapes.sort(key=lambda s: s.area, reverse=True)
    dropped = max(0, len(shapes) - top_n)
    return shapes[:top_n], background, dropped, raw_polygons


def render(shapes: list[Shape], palette: np.ndarray, background: int,
           size: int, supersample: int) -> Image.Image:
    side = size * supersample
    canvas = Image.new("RGB", (side, side), tuple(int(v) for v in palette[background]))
    draw = ImageDraw.Draw(canvas)
    for shape in shapes:  # large first, small details on top
        color = tuple(int(v) for v in palette[shape.color])
        if shape.kind == "circle":
            (cx, cy), (radius, _) = shape.points
            draw.ellipse(
                [(cx - radius) * supersample, (cy - radius) * supersample,
                 (cx + radius) * supersample, (cy + radius) * supersample],
                fill=color,
            )
        else:
            draw.polygon(
                [(float(x) * supersample, float(y) * supersample) for x, y in shape.points],
                fill=color,
            )
    return canvas.resize((size, size), Image.LANCZOS)


# -------------------------------------------------------------------- metrics

def measure(img: Image.Image, labels: np.ndarray, shapes: list[Shape],
            jpeg_bytes: int, previous: Image.Image | None) -> dict:
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    gy, gx = np.gradient(gray)
    magnitude = np.hypot(gx, gy)
    edge_density = float((magnitude > EDGE_THRESHOLD).mean())

    counts = np.bincount(labels.ravel()).astype(np.float64)
    probabilities = counts[counts > 0] / counts.sum()
    entropy = float(-(probabilities * np.log2(probabilities)).sum())
    active_colors = int((counts / counts.sum() > 0.001).sum())

    if previous is None:
        mad = 0.0
    else:
        delta = np.asarray(img, dtype=np.int16) - np.asarray(previous, dtype=np.int16)
        mad = float(np.abs(delta).mean())

    vocabulary: dict[str, int] = {}
    for shape in shapes:
        vocabulary[shape.kind] = vocabulary.get(shape.kind, 0) + 1

    return {
        "jpeg_bytes": jpeg_bytes,
        "entropy": round(entropy, 3),
        "active_colors": active_colors,
        "edge_density": round(edge_density, 4),
        "shapes": len(shapes),
        "vocabulary": vocabulary,
        "mad": round(mad, 3),
    }


# -------------------------------------------------------------------- outputs

def contact_sheet(frames: dict[int, Image.Image], indices: list[int], out: Path) -> None:
    indices = [i for i in indices if i in frames]
    cols = 5
    pad = 8
    label = 22
    size = next(iter(frames.values())).width
    cell = size + pad * 2
    rows = math.ceil(len(indices) / cols)
    sheet = Image.new("RGB", (cols * cell, rows * (cell + label)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for n, index in enumerate(indices):
        col, row = n % cols, n // cols
        x = col * cell + pad
        y = row * (cell + label) + label
        sheet.paste(frames[index], (x, y))
        draw.text((x, y - label + 3), f"round {index}", fill="black", font=font)
    sheet.save(out)


def stage_sheet(panels: list[tuple[str, Image.Image]], out: Path) -> None:
    """One column per stage: what it received, what it kept."""
    pad = 8
    label_height = 34
    height = max(img.height for _, img in panels)
    widths = [img.width for _, img in panels]
    sheet = Image.new("RGB", (sum(widths) + pad * (len(panels) + 1),
                              height + label_height + pad * 2), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=14)
    x = pad
    for (title, img), width in zip(panels, widths):
        sheet.paste(img, (x, label_height))
        draw.text((x, 8), title, fill="black", font=font)
        x += width + pad
    sheet.save(out)


def metrics_chart(rows: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rounds = [r["round"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), sharex=True)
    axes[0, 0].plot(rounds, [r["jpeg_bytes"] for r in rows], color="#1f77b4")
    axes[0, 0].set_ylabel("JPEG bytes @ q")
    axes[0, 1].plot(rounds, [r["entropy"] for r in rows], color="#d62728")
    axes[0, 1].set_ylabel("palette entropy, bits")
    axes[1, 0].plot(rounds, [r["edge_density"] for r in rows], color="#2ca02c")
    axes[1, 0].set_ylabel("edge density")
    shape_rows = [r for r in rows if r["shapes"] is not None]
    axes[1, 1].plot([r["round"] for r in shape_rows], [r["shapes"] for r in shape_rows],
                    color="#9467bd")
    axes[1, 1].set_ylabel("shapes kept")
    for axis in axes.flat:
        axis.grid(alpha=0.3)
    for axis in axes[1]:
        axis.set_xlabel("round")
    fig.suptitle("What survives the loop")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def make_video(frames_dir: Path, out: Path, fps: int) -> bool:
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(fps),
        "-i", str(frames_dir / "%04d.png"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        str(out),
    ]
    result = subprocess.run(command)
    return result.returncode == 0


def seed_vs_final(seed: Image.Image, final: Image.Image, rounds: int, out: Path) -> None:
    pad = 8
    label = 26
    width = seed.width
    sheet = Image.new("RGB", (width * 2 + pad * 3, seed.height + label + pad * 2), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=16)
    for index, (title, img) in enumerate([("seed", seed), (f"round {rounds}", final)]):
        x = pad + index * (width + pad)
        sheet.paste(img, (x, label))
        draw.text((x, 6), title, fill="black", font=font)
    sheet.save(out)


def detail_strip(frames: dict[int, Image.Image], indices: list[int], out: Path,
                 crop=(0.28, 0.13, 0.78, 0.60), panel_width: int = 260) -> None:
    """The same crop across rounds: the fastest way to see detail die."""
    available = [i for i in indices if i in frames]
    if not available:
        return
    left, top, right, bottom = crop
    pad = 8
    label = 26
    first = frames[available[0]]
    box = (
        int(first.width * left), int(first.height * top),
        int(first.width * right), int(first.height * bottom),
    )
    height = round(panel_width * (box[3] - box[1]) / (box[2] - box[0]))
    strip = Image.new("RGB", (len(available) * (panel_width + pad) + pad,
                              height + label + pad * 2), "white")
    draw = ImageDraw.Draw(strip)
    font = ImageFont.load_default(size=16)
    for n, index in enumerate(available):
        panel = frames[index].crop(box).resize((panel_width, height), Image.LANCZOS)
        x = pad + n * (panel_width + pad)
        strip.paste(panel, (x, label))
        draw.text((x, 6), f"round {index}", fill="black", font=font)
    strip.save(out)


def make_gif(frames_dir: Path, out: Path, fps: int, width: int) -> bool:
    filter_complex = (
        f"scale={width}:-1:flags=lanczos,split[v0][v1];"
        "[v0]palettegen=max_colors=128:stats_mode=diff[p];"
        "[v1][p]paletteuse=dither=bayer:bayer_scale=5"
    )
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-framerate", str(fps),
        "-i", str(frames_dir / "%04d.png"),
        "-filter_complex", filter_complex,
        "-loop", "0", str(out),
    ]
    return subprocess.run(command).returncode == 0


def log_round(row: dict) -> None:
    print(
        f"round {row['round']:>3}  bytes {row['jpeg_bytes']:>5}  "
        f"H {row['entropy']:.2f}  edges {row['edge_density']:.3f}  "
        f"shapes {row['shapes']:>2}  mad {row['mad']:.2f}  {row['vocabulary']}"
    )


# ----------------------------------------------------------------------- main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, default=Path("assets/seed.png"))
    parser.add_argument("--out", type=Path, default=Path("output"))
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--quality", type=int, default=35)
    parser.add_argument("--colors", type=int, default=8)
    parser.add_argument("--top-shapes", type=int, default=100)
    parser.add_argument("--simplify", type=float, default=1.8)
    parser.add_argument("--min-area", type=float, default=14.0)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--stage-round", type=int, default=1)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--early-stop", action="store_true")
    args = parser.parse_args()

    if not args.seed.exists():
        parser.error(f"seed image not found: {args.seed}")

    started = time.time()
    frames_dir = args.out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    for stale in frames_dir.glob("*.png"):  # keep repeated runs consistent
        stale.unlink()

    seed = load_seed(args.seed, args.size)
    palette = extract_palette(seed, args.colors)
    seed.save(args.out / "seed.png")

    rows: list[dict] = []
    frames: dict[int, Image.Image] = {0: seed}

    baseline_labels = quantize(seed, palette)
    _, baseline_bytes = jpeg_roundtrip(seed, args.quality)
    baseline = {"round": 0, **measure(seed, baseline_labels, [], baseline_bytes, None)}
    baseline["shapes"] = None  # the seed is not vectorized; no comparable count
    rows.append(baseline)

    current = seed
    stable = 0
    stopped_at = None
    for round_index in range(1, args.rounds + 1):
        compressed, jpeg_bytes = jpeg_roundtrip(current, args.quality)
        labels = quantize(compressed, palette)
        shapes, background, dropped, raw_polygons = vectorize(
            labels, args.simplify, args.min_area, args.top_shapes
        )
        rendered = render(shapes, palette, background, args.size, supersample=2)
        out_labels = quantize(rendered, palette)

        if round_index == args.stage_round:
            palette_img = Image.fromarray(np.clip(palette[labels], 0, 255).astype(np.uint8))
            geometry = palette_img.copy()
            geometry_draw = ImageDraw.Draw(geometry)
            for polygon in raw_polygons:
                points = [(float(x), float(y)) for x, y in polygon]
                geometry_draw.line(points + [points[0]], fill=(255, 0, 255), width=1)
            stage_sheet([
                ("input", current.copy()),
                (f"JPEG q{args.quality} · {jpeg_bytes} B", compressed.copy()),
                (f"palette · {args.colors} colors", palette_img),
                (f"vectorizer · {len(raw_polygons)} polygons", geometry),
                (f"recognizer · {len(shapes)} shapes", rendered.copy()),
            ], args.out / "pipeline_stages.png")
        row = measure(rendered, out_labels, shapes, jpeg_bytes, current)
        row["round"] = round_index
        row["dropped"] = dropped
        rows.append(row)
        frames[round_index] = rendered
        rendered.save(frames_dir / f"{round_index:04d}.png")

        if round_index % 10 == 0 or round_index <= 3:
            log_round(row)

        if args.early_stop and row["mad"] < EARLY_STOP_MAD:
            stable += 1
            if stable >= EARLY_STOP_ROUNDS:
                stopped_at = round_index
                print(f"fixed point reached at round {round_index}")
                break
        else:
            stable = 0

        current = rendered

    last = rows[-1]
    rounds_done = last["round"]
    frames[rounds_done].save(args.out / "final.png")
    indices = [0, 1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 75, 100, 150, 200, 300, 400]
    indices = sorted({i for i in indices if i <= rounds_done})
    if rounds_done not in indices:
        indices.append(rounds_done)
    contact_sheet(frames, indices, args.out / "contact_sheet.png")
    metrics_chart(rows, args.out / "metrics.png")

    with (args.out / "metrics.json").open("w") as handle:
        json.dump({
            "config": {
                "seed": str(args.seed), "size": args.size, "quality": args.quality,
                "colors": args.colors, "top_shapes": args.top_shapes,
                "simplify": args.simplify, "min_area": args.min_area,
                "rounds_requested": args.rounds,
            },
            "palette": [[round(float(v), 1) for v in c] for c in palette],
            "stopped_at": stopped_at,
            "rounds": rows,
        }, handle, indent=2)

    seed_vs_final(seed, frames[rounds_done], rounds_done, args.out / "seed_vs_final.png")
    detail_strip(frames, [0, 3, 10, 25, 50, 100, rounds_done],
                 args.out / "detail_strip.png")

    video_ok = False
    if not args.no_video:
        video_ok = make_video(frames_dir, args.out / "video.mp4", args.fps)

    gif_ok = False
    if not args.no_gif:
        gif_ok = make_gif(frames_dir, args.out / "preview.gif", args.fps, 256)

    summary = [
        f"rounds run: {rounds_done} (requested {args.rounds})",
        f"early stop: {'round ' + str(stopped_at) if stopped_at else 'disabled'}",
        f"final mean abs drift: {last['mad']}",
        f"final JPEG bytes: {last['jpeg_bytes']} (seed: {rows[0]['jpeg_bytes']})",
        f"final palette entropy: {last['entropy']} bits (seed: {rows[0]['entropy']})",
        f"final edge density: {last['edge_density']} (seed: {rows[0]['edge_density']})",
        f"final shapes: {last['shapes']} {last['vocabulary']}",
        f"video: {'yes' if video_ok else 'no'}",
        f"gif: {'yes' if gif_ok else 'no'}",
        f"elapsed: {time.time() - started:.1f}s",
    ]
    (args.out / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
