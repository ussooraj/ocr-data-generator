#!/usr/bin/env python3
"""M-Synth: Multilingual Synthetic OCR Dataset Generator.

Two-phase pipeline for generating training data for PaddleOCR:
    Phase 1: Stream corpus -> reservoir sample -> synthesize -> validate
    Phase 2: Render images -> augment -> save labels

Memory-safe: single-pass reservoir sampling holds only the final N
balanced samples (~128k) in memory (~50 MB). Phase 2 uses single-threaded
rendering for stability.

Usage:
    python generate.py --config configs/main.yaml --num_samples 128000
    python generate.py --config configs/main.yaml --phase 1    # corpus only
    python generate.py --config configs/main.yaml --phase 2    # render only
"""

import argparse
import gc
import io
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image
from tqdm import tqdm

from core.text_utils import load_allowed_chars
from core import augment
from core.render import (
    get_font_cache, FontCache,
    get_text_dimensions, render_text,
)
from engine.synthesizer import synthesize_all
from engine.stream_sampler import (
    stream_sample,
    save_corpus_manifest,
    compute_stats,
    save_stats,
    print_stats,
)
from engine.validator import verify_corpus, print_validation_report
from engine.validator import flatten_config_chars


# --- Config loading ---

def load_config(config_path: str) -> Dict:
    """Load and merge main + corpus + render configs into one dict."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(path, 'r') as f:
        main_cfg = yaml.safe_load(f)

    # Config references are relative to project root (cwd)
    base_dir = Path('.')

    corpus_cfg_path = base_dir / main_cfg.get('corpus_config', 'configs/corpus_config.yaml')
    if corpus_cfg_path.exists():
        with open(corpus_cfg_path, 'r') as f:
            corpus_cfg = yaml.safe_load(f) or {}
    else:
        corpus_cfg = {}

    render_cfg_path = base_dir / main_cfg.get('render_config', 'configs/render_config.yaml')
    if render_cfg_path.exists():
        with open(render_cfg_path, 'r') as f:
            render_cfg = yaml.safe_load(f) or {}
    else:
        render_cfg = {}

    return {
        'paths': main_cfg.get('paths', {}),
        'pipeline': main_cfg.get('pipeline', {}),
        'corpus': corpus_cfg,
        'render': render_cfg,
    }


def get_memory_usage_mb() -> float:
    """Return current process RSS in MB (requires psutil)."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    except ImportError:
        return 0.0


def audit_corpus_config(allowed_chars: set, corpus_cfg: Dict) -> None:
    """Fail fast on config issues that make coverage impossible."""
    configured_boost_chars = flatten_config_chars(corpus_cfg.get('rare_chars'))
    missing_from_dict = sorted(configured_boost_chars - allowed_chars, key=ord)
    if missing_from_dict:
        raise ValueError(
            "Configured boost chars missing from active dictionary: "
            + ", ".join(f"'{c}' (U+{ord(c):04X})" for c in missing_from_dict)
        )

    for section_name in ('distribution', 'lengths'):
        section = corpus_cfg.get(section_name, {})
        if not section:
            continue
        total = sum(float(value) for value in section.values())
        if not 0.99 <= total <= 1.01:
            raise ValueError(
                f"Config section '{section_name}' must sum to 1.0, got {total:.4f}"
            )


# --- Phase 1: Corpus processing ---

def run_phase1(cfg: Dict, target_size: int) -> List[Dict]:
    """Phase 1: Build balanced corpus via single-pass reservoir sampling.

    Steps:
        1. Load dict.txt
        2. Synthesize deficit text (rare chars, numbers, symbols)
        3. Stream corpus -> reservoir sample balanced set
        4. Validate
        5. Save manifest and stats
    """
    paths = cfg['paths']
    corpus_cfg = cfg['corpus']
    seed = cfg['pipeline'].get('seed', 42)

    char_dict = paths.get('char_dict', './corpus/char_dict/dict.txt')
    corpus_dir = paths.get('corpus_dir', './corpus/raw')
    word_dict = paths.get('word_dict', './corpus/word_dict/datuk.yaml')
    output_dir = Path(paths.get('output_dir', './output'))

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"PHASE 1: CORPUS PROCESSING (single-pass, no disk index)")
    print(f"{'='*60}")

    # 1. Load character dictionary
    print(f"\n Loading character dictionary: {char_dict}")
    allowed_chars = load_allowed_chars(char_dict)
    print(f"   Loaded {len(allowed_chars)} allowed characters")
    audit_corpus_config(allowed_chars, corpus_cfg)

    # 2. Synthesize
    sources = corpus_cfg.get('sources', {})
    synthetic_fraction = sources.get('synthetic_dict', 0.15) + sources.get('synthetic_rules', 0.15)
    synthetic_count = int(target_size * synthetic_fraction)

    synthetic_chunks = synthesize_all(
        word_dict_path=word_dict,
        allowed_chars=allowed_chars,
        rare_chars_config=corpus_cfg.get('rare_chars', {}),
        target_synthetic_count=synthetic_count,
        synthetic_mix=corpus_cfg.get('synthetic_mix'),
        lengths=corpus_cfg.get('lengths'),
        max_chars=corpus_cfg.get('length_thresholds', {}).get('long_max', 50),
        seed=seed,
    )

    # 3. Single-pass reservoir sampling
    chunking = corpus_cfg.get('chunking', {})
    word_range = tuple(chunking.get('word_range', [1, 5]))

    thresholds = corpus_cfg.get('length_thresholds', {})
    short_max  = thresholds.get('short_max',  10)
    medium_max = thresholds.get('medium_max', 30)
    long_max   = thresholds.get('long_max',   50)

    distribution = corpus_cfg.get('distribution', {
        'malayalam_only': 0.40,
        'english_only':   0.25,
        'mixed':          0.20,
        'symbol_heavy':   0.10,
        'rare_char_focus': 0.05,
    })

    lengths = corpus_cfg.get('lengths', {
        'short':  0.25,
        'medium': 0.45,
        'long':   0.30,
    })

    balanced_corpus = stream_sample(
        corpus_dir=corpus_dir,
        allowed_chars=allowed_chars,
        target_size=target_size,
        distribution=distribution,
        lengths=lengths,
        rare_chars_config=corpus_cfg.get('rare_chars'),
        word_range=word_range,
        max_chars=long_max,
        short_max=short_max,
        medium_max=medium_max,
        coverage_config=corpus_cfg.get('coverage'),
        seed=seed,
        synthetic_chunks=synthetic_chunks,
    )

    del synthetic_chunks
    gc.collect()

    # 4. Validate
    print(f"\n VALIDATOR: Checking corpus")
    report = verify_corpus(
        corpus=balanced_corpus,
        allowed_chars=allowed_chars,
        max_text_length=long_max,
        target_distribution=distribution,
        rare_chars_config=corpus_cfg.get('rare_chars'),
        coverage_config=corpus_cfg.get('coverage'),
    )
    print_validation_report(report)

    if not report['valid']:
        print("\n CORPUS VALIDATION FAILED -- aborting")
        print("Fix the errors listed above and re-run.")
        sys.exit(1)

    # 5. Save manifest and stats
    manifest_path = str(output_dir / 'balanced_corpus.json')
    save_corpus_manifest(balanced_corpus, manifest_path)

    stats = compute_stats(balanced_corpus)
    stats_path = str(output_dir / 'stats.json')
    save_stats(stats, stats_path)
    print_stats(stats)

    print(f"\n Phase 1 complete. Memory: {get_memory_usage_mb():.1f} MB")
    return balanced_corpus


# --- Phase 2: Image rendering ---

def load_backgrounds(cfg: Dict) -> List[Path]:
    """Load background image paths from the configured directory."""
    bg_dir = Path(cfg.get('paths', {}).get('backgrounds_dir', './backgrounds'))
    if not bg_dir.exists():
        return []

    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    backgrounds = []
    for ext in extensions:
        backgrounds.extend(bg_dir.glob(ext))

    return backgrounds


def _create_background(
    width: int,
    height: int,
    cfg: dict,
    backgrounds: List[Path],
    bg_color: tuple,
    use_clean: bool = False,
) -> Image.Image:
    """Create a background image (solid color or textured)."""
    if use_clean:
        return Image.new('RGB', (width, height), (255, 255, 255))

    aug_cfg = cfg.get('augmentations', {})

    use_texture = (
        backgrounds and
        aug_cfg.get('enabled', True) and
        random.random() < aug_cfg.get('texture_prob', 0.5)
    )

    if use_texture:
        bg_path = random.choice(backgrounds)
        try:
            bg_img = Image.open(bg_path).convert('RGB')

            scale = max(width / bg_img.width, height / bg_img.height)
            new_size = (int(bg_img.width * scale) + 1, int(bg_img.height * scale) + 1)
            bg_img = bg_img.resize(new_size, Image.BICUBIC)

            left = (bg_img.width - width) // 2
            top = (bg_img.height - height) // 2
            bg_img = bg_img.crop((left, top, left + width, top + height))

            opacity_range = aug_cfg.get('texture_opacity', [0.3, 0.8])
            opacity = random.uniform(opacity_range[0], opacity_range[1])
            solid = Image.new('RGB', (width, height), bg_color)
            bg_img = Image.blend(solid, bg_img, opacity)

            return bg_img
        except Exception:
            pass

    return Image.new('RGB', (width, height), bg_color)


def render_single(
    idx: int,
    text: str,
    font_cache: FontCache,
    backgrounds: List[Path],
    render_cfg: dict,
) -> Tuple[str, bytes, str]:
    """Render a single text sample to an image.

    Returns:
        (filename, image_bytes, text)
    """
    img_cfg = render_cfg.get('image', {})
    aug_cfg = render_cfg.get('augmentations', {})
    height = img_cfg.get('height', 48)
    img_format = img_cfg.get('format', 'jpg').lower()
    quality = img_cfg.get('quality', 95)
    clean_ratio = aug_cfg.get('clean_ratio', 0.0)

    font_size = img_cfg.get('font_size', height - 8)
    font_size_var = aug_cfg.get('font_size_var', [0.9, 1.1])

    use_clean = random.random() < clean_ratio

    if font_size_var and aug_cfg.get('enabled', True) and not use_clean:
        font_size = int(font_size * random.uniform(font_size_var[0], font_size_var[1]))

    if use_clean:
        text_color = (0, 0, 0)
        bg_color = (255, 255, 255)
    elif aug_cfg.get('enabled', True):
        text_color, bg_color = augment.get_contrasting_colors(render_cfg)
    else:
        text_color, bg_color = (0, 0, 0), (255, 255, 255)

    font_family, fallback_families = font_cache.get_font_for_text(text)

    width, _ = get_text_dimensions(
        text=text,
        font_family=font_family,
        fallback_families=fallback_families,
        font_size=font_size,
        height=height,
        padding=8,
    )

    bg_image = _create_background(width, height, render_cfg, backgrounds, bg_color, use_clean)

    text_image = render_text(
        text=text,
        font_cache=font_cache,
        font_size=font_size,
        text_color=text_color,
        bg_color=bg_color,
        height=height,
        padding=8,
        background_image=bg_image,
        font_family=font_family,
        fallback_families=fallback_families,
    )

    image = augment.apply_augmentations(text_image, render_cfg)

    buffer = io.BytesIO()
    save_format = 'JPEG' if img_format in ('jpg', 'jpeg') else img_format.upper()
    save_kwargs = {'quality': quality} if save_format == 'JPEG' else {}
    image.save(buffer, save_format, **save_kwargs)
    image_bytes = buffer.getvalue()

    filename = f"{str(idx).zfill(7)}.{img_format}"

    return (filename, image_bytes, text)


def run_phase2(
    cfg: Dict,
    corpus: Optional[List[Dict]] = None,
    num_samples: Optional[int] = None,
) -> Dict:
    """Phase 2: Render images from balanced corpus (single-threaded).

    If ``corpus`` is None, loads from output/balanced_corpus.json.
    """
    paths = cfg['paths']
    render_cfg = cfg['render']
    pipeline_cfg = cfg['pipeline']

    output_dir = Path(paths.get('output_dir', './output'))
    images_dir = output_dir / 'images'
    labels_dir = output_dir / 'labels'
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    fonts_dir = paths.get('fonts_dir', './fonts')
    seed = pipeline_cfg.get('seed', 42)

    random.seed(seed)
    np.random.seed(seed)

    print(f"\n{'='*60}")
    print(f"PHASE 2: IMAGE RENDERING (single-threaded)")
    print(f"{'='*60}")

    img_cfg = render_cfg.get('image', {})
    print(f"\n  Font size: {img_cfg.get('font_size', img_cfg.get('height', 48) - 8)} pt"
          f"  (height: {img_cfg.get('height', 48)}px)")

    if corpus is None:
        manifest_path = output_dir / 'balanced_corpus.json'
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Balanced corpus not found: {manifest_path}\n"
                f"Run Phase 1 first: python generate.py --config ... --phase 1"
            )
        print(f"\n  Loading corpus manifest: {manifest_path}")
        with open(manifest_path, 'r', encoding='utf-8') as f:
            corpus = json.load(f)
        print(f"  Loaded {len(corpus):,} entries")

    if num_samples and len(corpus) > num_samples:
        corpus = corpus[:num_samples]
        print(f"  Limited to {num_samples:,} samples")

    print(f"\n  Loading fonts from: {fonts_dir}")
    font_cache = get_font_cache(fonts_dir)
    print(f"  Loaded {len(font_cache.get_all_families())} font families")

    backgrounds = load_backgrounds(cfg)
    print(f"  Loaded {len(backgrounds)} backgrounds")

    img_format = render_cfg.get('image', {}).get('format', 'jpg').lower()

    print(f"\n  Rendering {len(corpus):,} images (single-threaded)")
    print(f"  Memory: {get_memory_usage_mb():.1f} MB")

    labels = []

    for i, entry in enumerate(tqdm(corpus, desc="Rendering")):
        idx = entry.get('id', i + 1)
        text = entry['text']

        try:
            filename, image_bytes, text = render_single(
                idx=idx,
                text=text,
                font_cache=font_cache,
                backgrounds=backgrounds,
                render_cfg=render_cfg,
            )

            image_path = images_dir / filename
            with open(image_path, 'wb') as f:
                f.write(image_bytes)

            labels.append((f"images/{filename}", text))
        except Exception as e:
            print(f"\n  [WARN] Failed to render entry {idx}: {e}")
            continue

        if i > 0 and i % 5000 == 0:
            gc.collect()

    print(f"\n  Rendered {len(labels):,} images. Memory: {get_memory_usage_mb():.1f} MB")

    # Train/val split
    train_ratio = render_cfg.get('train_ratio', 0.92)
    random.shuffle(labels)
    split_idx = int(len(labels) * train_ratio)
    train_labels = labels[:split_idx]
    val_labels = labels[split_idx:]

    print("  Saving labels...")
    with open(labels_dir / 'rec_gt_train.txt', 'w', encoding='utf-8') as f:
        for path, text in train_labels:
            f.write(f"{path}\t{text}\n")

    with open(labels_dir / 'rec_gt_val.txt', 'w', encoding='utf-8') as f:
        for path, text in val_labels:
            f.write(f"{path}\t{text}\n")

    result = {
        'total': len(labels),
        'train': len(train_labels),
        'val': len(val_labels),
        'output': str(output_dir),
    }

    print(f"\n{'='*60}")
    print(f"GENERATION COMPLETE")
    print(f"{'='*60}")
    print(f"  Total images: {result['total']:,}")
    print(f"  Train:        {result['train']:,}")
    print(f"  Val:          {result['val']:,}")
    print(f"  Output:       {result['output']}")
    print(f"  Memory:       {get_memory_usage_mb():.1f} MB")

    return result


# --- Main entry point ---

def main():
    parser = argparse.ArgumentParser(
        description="Balanced Synthetic OCR Dataset Generator v4",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="configs/main.yaml",
                        help="Path to main config file")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Target number of samples (overrides config)")
    parser.add_argument("--phase", type=int, choices=[1, 2], default=None,
                        help="Run only Phase 1 (corpus) or Phase 2 (render)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (overrides config)")
    parser.add_argument("--no_augment", action="store_true",
                        help="Disable image augmentations")

    args = parser.parse_args()

    cfg = load_config(args.config)

    # Apply CLI overrides
    if args.seed is not None:
        cfg['pipeline']['seed'] = args.seed
    if args.no_augment:
        cfg['render'].setdefault('augmentations', {})['enabled'] = False

    target_size = args.num_samples or cfg['corpus'].get('target_size', 128000)

    print("=" * 60)
    print("Balanced Synthetic OCR Dataset Generator v4")
    print("=" * 60)
    print(f"  Config:       {args.config}")
    print(f"  Target size:  {target_size:,}")
    print(f"  Seed:         {cfg['pipeline'].get('seed', 42)}")
    print(f"  Phase:        {'Both' if args.phase is None else args.phase}")

    start_time = time.time()

    if args.phase is None or args.phase == 1:
        corpus = run_phase1(cfg, target_size)
    else:
        corpus = None

    if args.phase is None or args.phase == 2:
        run_phase2(cfg, corpus, num_samples=target_size)

    elapsed = time.time() - start_time
    print(f"\nTotal time: {elapsed:.1f}s ({elapsed/60:.1f} min)")


if __name__ == "__main__":
    main()
