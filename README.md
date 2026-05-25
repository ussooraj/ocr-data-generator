<div align="center">

# M-Synth

**High-Fidelity Synthetic OCR Dataset Generator for Indic Scripts**

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-GPL--3.0-green.svg)]()

<strong><a href="#quick-start">Quick Start</a> · <a href="#features">Features</a> · <a href="#dataset-preview">Preview</a> · <a href="#configuration">Configuration</a></strong>

</div>

---

## Overview

M-Synth is a production grade, memory-safe synthetic data generator designed to solve the chronic data scarcity problem for **Indic OCR pipelines**. It produces optimally balanced, physically realistic training images by combining linguistic corpus analysis with advanced image synthesis.

Originally built for **Malayalam** (ISO: `ml`) - one of the most complex Brahmic scripts with over 900 valid character combinations - M-Synth also supports **English** text as well as **mixed-script** scenarios, making it useful for multilingual OCR training.

**Key results:**
- **128K+** training samples generated from a single-pass pipeline
- **Memory-safe:** Single-pass reservoir sampling; never loads the full corpus into RAM
- **Algebraic coverage guarantee:** Every character in `dict.txt` appears at least once; rare glyphs are boosted to ≥0.15% of the corpus
- **PaddleOCR / EasyOCR ready:** Ground-truth labels in standard `rec_gt_train.txt` / `rec_gt_val.txt` format

---

## Features

### High-Performance Acceleration
- **Parallel Reservoir Sampling** - parallelized corpus streaming that utilizes physical/logical cores, featuring a mathematically rigorous **Algorithm A-ES (Weighted Reservoir Sampling without Replacement)** to merge local reservoirs with zero statistical bias
- **GIL-Free Image Synthesis** - spawns isolated rendering subprocesses using the `'spawn'` start method to bypass Python's GIL and ensure absolute PyGObject/Cairo graphics stability
- **Zero Parent-Process I/O Bottlenecks** - worker processes write generated images directly to disk, passing only minimal metadata tuples back to the main process via IPC
- **System Environment Safety Checks** - integrates active CPU-core checks and RAM-pressure autothrottling via `psutil` (estimating ~150 MB RAM per Phase 2 worker) to automatically adjust worker count and prevent Out-Of-Memory (OOM) crashes

### Linguistic Balancing
- **Distribution-aware sampling** - control the exact ratio of Malayalam-only, English-only, mixed-language, symbol-heavy, and rare-character text
- **Character-level balancing** - ensures uniform per-character coverage, which is especially helpful for CTC-based models that require balanced character frequency distributions to avoid bias toward common glyphs
- **Reservoir sampling (Algorithm R)** - guaranteed memory O(N) regardless of corpus size
- **Synthetic augmentation** - inject rare glyphs (ൄ, ൺ, ഝ, ഢ, ...) via dictionary-based templates to ensure character-level coverage
- **Chillu canonicalization** - normalizes legacy ZWJ sequences (ണ്‍ → ൺ) to prevent silent corruption during training

### Rendering Engine
- **Pango/Cairo text shaping** - correct Malayalam conjunct rendering
- **Intelligent font selection** - fontTools-based coverage analysis with script-aware fallback chains
- **Rich backgrounds** - paper, lined, grid, and wrinkled textures with configurable opacity

### Augmentation Pipeline
-  **Geometric:** rotation, skew, shear, perspective shift
-  **Photometric:** brightness, contrast, inversion, elastic distortion
-  **Physical degradations:** motion blur, localized shadow, bleed through, salt & pepper noise, JPEG artifacts
-  **Morphological:** erosion & dilation

---

## Dataset Preview

Below are representative samples from the generated dataset, showing each linguistic category and the range of augmentations applied:

| Preview | Script |
|:---:|:---:|
| <img src="examples/ml-0000415.jpg" height="48" /> | **Malayalam** |
| <img src="examples/ml-0000059.jpg" height="48" /> | **Malayalam** |
| <img src="examples/en-0000045.jpg" height="48" /> | **English** |
| <img src="examples/en-0000512.jpg" height="48" /> | **English** |
| <img src="examples/mix-0000108.jpg" height="48" /> | **Mixed** |
| <img src="examples/mix-0000418.jpg" height="48" /> | **Mixed** |

---

## Quick Start

### Prerequisites

- Python 3.12+
- System libraries: `libcairo`, `gobject-introspection`, `pango`
- TrueType / OpenType fonts that include Malayalam glyphs

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/ussooraj/M-Synth.git && cd M-Synth

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate 

# 3. Install dependencies
pip install -r requirements.txt
```

> [!NOTE]
>
> **Prerequisites:** Before running the pipeline, ensure you have the following data in place:
>
> - **Backgrounds:** Place texture images (paper, lined, grid, etc.) in the [`backgrounds/`](backgrounds/) directory
> - **Fonts:** Place `.ttf` or `.otf` Malayalam-capable fonts in the [`fonts/`](fonts/) directory. M-Synth will auto-detect coverage via `fontTools`. Recommended fonts include *Noto Sans Malayalam*, *Manjari*, *Chilanka*, and any English-compatible fonts
> - **Raw Corpus:** Place your text corpus files (`.jsonl` or `.txt`) in the [`corpus/raw/`](corpus/raw/) directory
> - **Character Dictionary:** [`corpus/char_dict/dict.txt`](corpus/char_dict/dict.txt) (already provided, but verify it matches your target character set)
>
> **For Better Character Distribution:** Generate datasets of 32,000+ samples with a raw corpus that matches or exceeds the target sample size to ensure optimal character coverage and distribution balance.

### Generate Dataset

The generation pipeline is parallelized by default. It performs a **System Environment Safety Check** on startup to determine the number of physical and logical CPU cores, inspect available system RAM, and auto-throttle the number of worker processes to prevent Out-of-Memory (OOM) crashes.

```bash
# Full pipeline: parallel corpus balancing + parallel image rendering (default physical CPU cores)
python generate.py --config configs/main.yaml --num_samples 128000

# Run with custom parallel worker processes (e.g., 8 workers)
python generate.py --config configs/main.yaml --workers 8

# Disable parallel execution entirely (forces single-threaded safety mode)
python generate.py --config configs/main.yaml --no_parallel

# Phase 1 only: build and validate the balanced corpus (parallel)
python generate.py --config configs/main.yaml --phase 1

# Phase 2 only: render from a previously built corpus (parallel)
python generate.py --config configs/main.yaml --phase 2
```

**Output structure:**
```
output/
├── images/
│   ├── 0000001.jpg
│   └── ...
├── labels/
│   ├── rec_gt_train.txt   # tab-separated: image_path\tground_truth
│   └── rec_gt_val.txt
├── balanced_corpus.json   # full corpus manifest
└── stats.json             # distribution report
```

---

## Configuration

All behavior is driven by **three YAML profiles**: [`configs/main.yaml`](configs/main.yaml), [`configs/corpus_config.yaml`](configs/corpus_config.yaml), and [`configs/render_config.yaml`](configs/render_config.yaml).

### 1. Master ([`configs/main.yaml`](configs/main.yaml))

```yaml
paths:
  corpus_dir: ./corpus/raw
  char_dict: ./corpus/char_dict/dict.txt
  word_dict: ./corpus/word_dict/datuk.yaml
  output_dir: ./output
  fonts_dir: ./fonts
  backgrounds_dir: ./backgrounds

pipeline:
  workers: 4       # parallel workers used in Phase 1 & Phase 2 pipelines
  seed: 42         # deterministic reproducibility
  batch_size: 1000
```

### 2. Corpus Balancing ([`configs/corpus_config.yaml`](configs/corpus_config.yaml))

```yaml
target_size: 128000

distribution:          # target ratios (must sum to 1.0)
  malayalam_only: 0.35
  english_only:   0.25
  mixed:           0.20
  symbol_heavy:   0.10
  rare_char_focus: 0.10

lengths:               # length bucket ratios (must sum to 1.0)
  short:  0.25   # 1–10 chars
  medium: 0.45   # 11–30 chars
  long:   0.30   # 31–50 chars

rare_chars:
  malayalam: ["ൄ", "ൺ", "ഝ", "ഢ", "ഘ", "ഛ", "ഋ"]
  symbols: ["/", "%", "₹", "≤", "≥", "≠", "∴", "÷", "°", "±"]
```

### 3. Rendering ([`configs/render_config.yaml`](configs/render_config.yaml))

```yaml
image:
  height: 48
  font_size: 26
  format: jpg
  quality: 95

train_ratio: 0.98      # train / validation split

augmentations:
  enabled: true
  probability: 0.8     # 80% of images receive augmentations
  clean_ratio: 0.4     # 40% remain clean (no augmentation noise)

  # Geometric
  rotation: [-5, 5]
  skew: [-0.1, 0.1]
  shear: [-0.1, 0.1]
  perspective: 0.02

  # ... (see file for full gallery)
```

### Module Reference

| Module | Purpose |
|:---|:---|
| `core/stream_loader.py` | Incremental streaming of raw `.jsonl` / `.txt` corpus files |
| `core/text_utils.py` | Script detection (Malayalam / English / mixed / symbol), chillu canonicalization, length bucketing |
| `core/render.py` | Pango/Cairo text shaping with fontTools coverage analysis and intelligent font ranking |
| `core/augment.py` | 15+ augmentation primitives (blur, noise, elastic distortion, bleed-through, etc.) |
| `engine/synthesizer.py` | Synthetic text generation (rare chars, numbers, symbols) |
| `engine/stream_sampler.py` | Stratified reservoir sampling with coverage planning |
| `engine/validator.py` | Pre-render corpus validation: character coverage, distribution drift, length checks |
| `generate.py` | Unified CLI entry point orchestrating Phase 1 & 2 |

---

## Command-Line Reference

| Flag | Description |
|:---|:---|
| `--config PATH` | Path to master YAML config (default: `configs/main.yaml`) |
| `--num_samples N` | Override target sample count in corpus config |
| `--phase {1,2}` | Run only Phase 1 (corpus) or Phase 2 (render) |
| `--seed N` | Override random seed for reproducibility |
| `--no_augment` | Disable all image augmentations |
| `--workers N` | Override number of parallel worker processes to use |
| `--no_parallel` | Disable parallel processing entirely (forces single-threaded safety mode) |

---

## Project Structure

```
M-Synth/
├── generate.py              # Main CLI entry point
├── pyproject.toml           # Dependency manifest
├── configs/
│   ├── main.yaml            # Master config
│   ├── corpus_config.yaml   # Balancing rules
│   └── render_config.yaml   # Image synthesis parameters
├── core/
│   ├── render.py            # Text rendering (Cairo/Pango)
│   ├── augment.py           # Image augmentation pipeline
│   ├── text_utils.py        # Script detection & normalization
│   └── stream_loader.py     # Incremental corpus reader
├── engine/
│   ├── synthesizer.py       # Synthetic text generation
│   ├── stream_sampler.py    # Reservoir sampling & coverage planner
│   └── validator.py         # Corpus validation
├── corpus/
│   ├── raw/                 # Place raw `.jsonl` or `.txt` corpora here
│   ├── char_dict/
│   │   └── dict.txt         # Whitelist of allowed characters (one per line)
│   └── word_dict/
│       └── datuk.yaml       # Malayalam dictionary for synthetic templating
├── fonts/                   # Place .ttf / .otf Malayalam fonts here
├── backgrounds/             # Place texture backgrounds here
├── examples/                # Sample output images for documentation
└── output/                  # Generated dataset (images/ + labels/)
```

---

## Roadmap

- [ ] Multi-script support (Tamil, Telugu, Kannada, Hindi)
- [ ] Export to Hugging Face `datasets` format
- [ ] GPU-accelerated batch rendering
- [x] Multithreaded / Multiprocessed parallel synthesis & augmentation pipeline

---

## License

GNU General Public License v3.0 - see [LICENSE](LICENSE) for details.

---

<div align="center">

Built for the Indic OCR community.

</div>
