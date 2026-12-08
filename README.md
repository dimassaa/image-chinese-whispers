# Chinese Whispers for Algorithms

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)

A portrait makes 200 trips through JPEG compression, an 8-color palette, vectorization, "recognition", and flat redraw. Each stage drops what it considers unimportant; in a loop those losses compound, and after a hundred rounds only the pipeline's attractor is left.

![Animation: a portrait turns into flat color blobs over 200 rounds](output/preview.gif)

## At a glance

| | |
|---|---|
| Input | 384×384 Grace Hopper portrait (public domain) |
| One round | JPEG q35 → 8 colors → contours → primitives → flat fill |
| Output | 200 frames, MP4, GIF, contact sheet, stage breakdown, metrics |
| Final | 43 shapes, 8.0 KB JPEG, 2.09 bits of palette entropy |
| Convergence | visually by ~round 150; mean drift 0.007 at round 200 |
| Runtime | ~43 seconds for 200 rounds |

## What you are looking at

### Seed vs final

![Comparison of the original portrait and frame 200: the face and flag survive as flat masses while the details disappear](output/seed_vs_final.png)

The face and the flag's layout survive the loop as flat color masses. The glasses, the stars on the flag, and the cap insignia do not: they are smaller than the attention budget and do not fit the palette.

### What dies first

![The same crop at rounds 0, 3, 10, 25, 50, 100, and 200: the glasses turn into blobs, then into two dark slits](output/detail_strip.png)

The same crop throughout. By round 3 the glasses are polygons, by round 10 they are blobs, and by round 25 only two dark slits remain. After that, only the geometry of the large regions changes.

### One round, stage by stage

![Input, JPEG, 8 colors, 228 polygons, 100 recognized shapes](output/pipeline_stages.png)

JPEG is nearly indistinguishable from the input. The palette strips the shades. The vectorizer finds 228 polygons and the budget keeps 100; the 128 dropped polygons take the glasses, the stars, and the cap insignia with them.

### Evolution

![Contact sheet: seed and frames 1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 75, 100, 150, 200](output/contact_sheet.png)

### Metrics

![Plots of JPEG bytes, palette entropy, edge density, and shape count over the rounds](output/metrics.png)

| Metric | Seed | Round 200 |
|---|---|---|
| JPEG bytes at q=35 | 11,607 | 8,024 |
| Palette entropy, bits | 2.961 | 2.087 |
| Edge density | 0.0652 | 0.0372 |
| Shapes kept | — | 43 |
| Mean drift from the previous frame | — | 0.007 |

Final vocabulary: 40 polygons, 2 quads, 1 triangle. Drift falls below 0.02 around round 170: the composition is almost motionless, although small changes continue.

## How a round works

| Stage | What it does | Keeps | Loses |
|---|---|---|---|
| JPEG, q=35 | DCT quantization, 4:2:0 | low frequencies, large gradients | high frequencies, fine texture |
| Palette, 8 colors | maps each pixel to the nearest seed color | eight colors | every other shade, smooth transitions |
| Vectorization | contours (`find_contours`) → simplification (`approximate_polygon`) | long boundaries, large regions | the pixel grid, noise, small contours |
| Recognition | classifies into circle / rectangle / triangle / quad / polygon; circles and near-rectangles are replaced by canonical primitives | the primitives its vocabulary knows | anything that does not fit a primitive stays a generic polygon |
| Attention budget | top 100 shapes by area | large blobs | every small detail |
| Render | flat fill, 2× supersampling | color and silhouette | texture, light, shadow |

The order in code is `render → JPEG → quantize → vectorize → classify → render`. Each round's frame is the next round's input.

Why classical algorithms instead of ML: deterministic, explainable stage by stage, and hundreds of rounds in seconds. A generative model would collapse to its own priors, not to the bias of these specific algorithms.

### Stack

Python 3.14.9, Pillow 13.0.0, numpy 2.5.5, scikit-image 0.26.0, scipy 1.18.1, matplotlib 3.11.2. Pinned in `requirements.txt`. `ffmpeg` 9.0.2 is a system dependency used for MP4 and GIF output.

## Quick start

Tested locally on Linux with Python 3.14.9. No other install path has been verified.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

The full run takes about 43 seconds on the author's machine and writes to `output/`. It requires system `ffmpeg`; without it, use `--no-video --no-gif`.

Any image instead of the bundled seed:

```bash
python main.py --seed path/to/image.jpg --out runs/my-image
```

The image is center-cropped to a square and resized to `--size`.

### Output files

| File | What it is |
|---|---|
| `output/seed.png` | prepared seed |
| `output/frames/0001.png … 0200.png` | one file per round (not committed) |
| `output/video.mp4` | 200 frames, 12 fps, 16.7 s |
| `output/preview.gif` | lightweight README preview, 256 px |
| `output/seed_vs_final.png` | seed and final side by side |
| `output/detail_strip.png` | one crop across key rounds |
| `output/contact_sheet.png` | log-spaced grid of rounds |
| `output/pipeline_stages.png` | one round broken down by stage |
| `output/metrics.png`, `output/metrics.json` | per-round metrics |
| `output/final.png`, `output/summary.txt` | final frame and summary |

### Options

| Flag | Default | Effect |
|---|---|---|
| `--rounds` | 200 | loop length |
| `--size` | 384 | resolution; larger means slower and more detailed |
| `--quality` | 35 | JPEG aggressiveness |
| `--colors` | 8 | palette size |
| `--top-shapes` | 100 | attention budget |
| `--simplify` | 1.8 | polygon simplification tolerance, px |
| `--min-area` | 14 | minimum contour area, px² |
| `--stage-round` | 1 | which round is broken down in `pipeline_stages.png` |
| `--early-stop` | off | stop when drift stays below 0.05 for 20 rounds |
| `--no-video` | off | skip the MP4 render |
| `--no-gif` | off | skip `preview.gif` |

## Verification

There is no test suite: this is a visual experiment, not a library. Smoke run:

```bash
python main.py --rounds 3 --out /tmp/whispers-smoke --no-video --no-gif
```

Expected: three frames in `frames/`, plus `contact_sheet.png`, `pipeline_stages.png`, `seed_vs_final.png`, `detail_strip.png`, `metrics.png`, `metrics.json`, and `summary.txt`; exit code 0. The full 200-round run is the real verification.

## Limitations

- **"Recognition" is not ML.** It is a geometric vocabulary with thresholds. Circles and rectangles almost never fire: the final frame has none, only 40 generic polygons. Most of the attractor comes from palette snapping, the area budget, and JPEG, not from primitive fitting. That is the honest result of the current thresholds, not a bug.
- **The palette is frozen from the seed.** Colors absent from the input can never appear.
- **Convergence is visual.** A drift of 0.007 at round 200 means an almost motionless composition, not a mathematically proven fixed point.
- **One seed, no semantics.** The pipeline does not know it is looking at a face; "importance" here is geometric and colorimetric.
- **Local only.** No Docker, package, web demo, or live version.
- **No tests.** Verification is the smoke run plus inspecting the artifacts.

The obvious next experiment is loosening the recognition thresholds (circle ≥ 0.75, rectangle ratio < 1.12) or shrinking the palette/attention budget to see whether the attractor changes. This is recorded in `IMPROVEMENTS.md`.

## License

Code is released under the [MIT License](LICENSE), Copyright (c) 2026 dimassaa.

The seed image is not covered by the code license; it is public domain.

## Data

Seed: Grace Hopper, U.S. Navy photograph, public domain, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:GraceHopper2.jpg). Center square crop 1300×1300 from the 2401×1526 original.

## Project structure

```text
main.py            pipeline, metrics, and visualizations
assets/seed.png    seed at 512×512
output/            artifacts from the default run
requirements.txt   pinned Python dependencies
IMPROVEMENTS.md    decisions, findings, risks
LICENSE            MIT
```
