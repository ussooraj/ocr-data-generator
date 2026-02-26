"""
Streams the entire corpus once, applying Algorithm R reservoir sampling
per (script_type x length_bucket) bucket. No intermediate files written.

after scanning all N chunks, every chunk has exactly target/N probability of
being in the final set. 
"""

import gc
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Set
from collections import Counter, defaultdict

from core.text_utils import (
    load_allowed_chars,
    clean_text,
    detect_script_type,
    get_length_bucket,
    chunk_line,
)
from core.stream_loader import stream_corpus_lines


# --- Bucket quota computation ---

def compute_quotas(
    target_size: int,
    distribution: Dict[str, float],
    lengths: Dict[str, float],
) -> Dict[tuple, int]:
    """Compute per-bucket quotas from distribution x length allocations."""
    quotas = {}
    for script_type, script_frac in distribution.items():
        for length_bucket, length_frac in lengths.items():
            quota = int(target_size * script_frac * length_frac)
            quota = max(quota, 1)
            quotas[(script_type, length_bucket)] = quota
    return quotas


# --- Script type mapping ---

_SCRIPT_TO_BUCKET = {
    'malayalam': 'malayalam_only',
    'english':   'english_only',
    'mixed':     'mixed',
    'symbol':    'symbol_heavy',
}


def _classify_chunk(text: str, rare_chars_flat: Set[str]) -> str:
    """Classify a chunk into a distribution bucket name."""
    if rare_chars_flat and any(c in rare_chars_flat for c in text):
        return 'rare_char_focus'

    script = detect_script_type(text)
    return _SCRIPT_TO_BUCKET.get(script, 'symbol_heavy')


def _flatten_rare_chars(rare_chars_config: Optional[Dict]) -> Set[str]:
    """Flatten nested rare_chars config groups into a single set."""
    if not rare_chars_config:
        return set()
    flat = set()
    for group in rare_chars_config.values():
        if isinstance(group, list):
            flat.update(group)
    return flat


# --- Rare character guarantee ---

def _guarantee_rare_chars(
    corpus: List[Dict],
    rare_chars_flat: Set[str],
    allowed_chars: Set[str],
    rng: random.Random,
    min_per_char: int = 500,
) -> List[Dict]:
    """Guarantee minimum occurrences for every rare char in the corpus.

    Generation strategies:
        - Symbols: paired with numbers (e.g. "125 / 5", "45deg")
        - Malayalam rare chars: paired with common syllables
        - Digits: embedded in number patterns
    """
    if not rare_chars_flat:
        return corpus

    char_counts = Counter()
    for entry in corpus:
        for c in entry['text']:
            if c in rare_chars_flat:
                char_counts[c] += 1

    deficient = {}
    for c in rare_chars_flat:
        count = char_counts.get(c, 0)
        if count < min_per_char:
            deficient[c] = min_per_char - count

    if not deficient:
        return corpus

    print(f"\n  Rare char guarantee: {len(deficient)} chars below {min_per_char} minimum")

    ml_fragments = ['ക', 'കേ', 'അ', 'ഇ', 'ഉ', 'എ', 'ഒ', 'പ', 'മ', 'ന', 'ല',
                    'വ', 'ര', 'ത', 'സ', 'യ', 'ശ', 'ജ', 'ദ', 'ബ', 'ഗ',
                    'കള', 'ങ്ങ', 'ന്ന', 'ക്ക', 'ത്ത', 'പ്പ']
    en_fragments = ['the', 'and', 'for', 'with', 'from', 'has', 'are', 'was',
                    'not', 'but', 'all', 'can', 'had', 'her', 'one', 'our']

    ml_fragments = [w for w in ml_fragments if all(c in allowed_chars for c in w)]
    en_fragments = [w for w in en_fragments if all(c in allowed_chars for c in w)]

    generated = []

    for char, needed in deficient.items():
        is_malayalam = 0x0D00 <= ord(char) <= 0x0D7F
        is_digit = char.isdigit()

        for _ in range(needed):
            if is_malayalam and ml_fragments:
                n_parts = rng.randint(1, 4)
                parts = [rng.choice(ml_fragments) for _ in range(n_parts)]
                insert_pos = rng.randint(0, len(parts))
                parts.insert(insert_pos, char)
                text = ' '.join(parts)
            elif is_digit:
                pattern = rng.choice([
                    lambda c: f"{c}{rng.randint(0,9)}{rng.randint(0,9)}",
                    lambda c: f"{rng.randint(1,99)}{c}{rng.randint(0,9)}",
                    lambda c: f"No. {c}{rng.randint(10,99)}",
                    lambda c: f"{c},{rng.randint(100,999)}",
                    lambda c: f"Page {c}{rng.randint(0,9)}",
                ])
                text = pattern(char)
            else:
                pattern = rng.choice([
                    lambda c: f"{rng.randint(1,100)} {c} {rng.randint(1,100)}",
                    lambda c: f"{rng.randint(1,999)}{c}",
                    lambda c: f"{c} {rng.randint(1,50)}",
                    lambda c: f"{rng.randint(1,100)} {c} {rng.randint(1,100)} {c}",
                    lambda c: f"({c}{rng.randint(1,99)})",
                ])
                text = pattern(char)

            text = ''.join(c for c in text if c in allowed_chars or c == ' ')
            text = ' '.join(text.split())

            if text and len(text) <= 50:
                generated.append({
                    'text': text,
                    'script_type': detect_script_type(text),
                    'length_bucket': get_length_bucket(len(text)),
                    'source': 'synthetic_rare_guarantee',
                    'category': 'rare_char_focus',
                })

    if not generated:
        return corpus

    # Replace padding entries first, then oversampled entries
    replaceable_indices = [i for i, e in enumerate(corpus) if e.get('source') == 'padding']

    if len(replaceable_indices) < len(generated):
        other_indices = [i for i in range(len(corpus)) if i not in set(replaceable_indices)]
        rng.shuffle(other_indices)
        replaceable_indices.extend(other_indices[:len(generated) - len(replaceable_indices)])

    replaced = 0
    for gen_entry, idx in zip(generated, replaceable_indices):
        corpus[idx] = gen_entry
        replaced += 1

    print(f"  Injected {replaced:,} rare char guarantee entries "
          f"(replaced {replaced:,} padding/other entries)")

    return corpus


# --- Single-pass reservoir sampling ---

def stream_sample(
    corpus_dir: str,
    allowed_chars: Set[str],
    target_size: int = 128000,
    distribution: Optional[Dict[str, float]] = None,
    lengths: Optional[Dict[str, float]] = None,
    rare_chars_config: Optional[Dict] = None,
    word_range: tuple = (1, 5),
    max_chars: int = 60,
    short_max: int = 10,
    medium_max: int = 30,
    seed: int = 42,
    synthetic_chunks: Optional[List[Dict]] = None,
) -> List[Dict]:
    """Single-pass stratified reservoir sampling over the entire corpus.

    Returns:
        List of chunk dicts with keys: id, text, script_type,
        length_bucket, source, category.
    """
    rng = random.Random(seed)

    if distribution is None:
        distribution = {
            'malayalam_only': 0.40,
            'english_only':   0.25,
            'mixed':          0.20,
            'symbol_heavy':   0.10,
            'rare_char_focus': 0.05,
        }
    if lengths is None:
        lengths = {
            'short':  0.25,
            'medium': 0.45,
            'long':   0.30,
        }

    rare_chars_flat = _flatten_rare_chars(rare_chars_config)
    quotas = compute_quotas(target_size, distribution, lengths)

    total_quota = sum(quotas.values())
    print(f"\nSTREAM SAMPLER: Reservoir sampling {target_size:,} chunks")
    print(f"  Bucket quotas ({len(quotas)} buckets, sum={total_quota:,}):")
    for (script, length), quota in sorted(quotas.items()):
        print(f"    {script:20s} x {length:6s} = {quota:>7,}")

    reservoirs: Dict[tuple, List[Dict]] = {key: [] for key in quotas}
    seen_count: Dict[tuple, int] = Counter()

    total_lines = 0
    total_chunks = 0
    script_counts = Counter()
    start_time = time.time()

    print(f"\n  Streaming corpus from: {corpus_dir}")

    for raw_line in stream_corpus_lines(Path(corpus_dir)):
        total_lines += 1

        cleaned = clean_text(raw_line, allowed_chars)
        if not cleaned:
            continue

        chunks = chunk_line(cleaned, word_range, max_chars)

        for chunk_text in chunks:
            if not chunk_text.strip():
                continue

            total_chunks += 1

            bucket_name = _classify_chunk(chunk_text, rare_chars_flat)
            length_bucket = get_length_bucket(len(chunk_text), short_max, medium_max)
            script_type = detect_script_type(chunk_text)
            bucket_key = (bucket_name, length_bucket)

            script_counts[script_type] += 1

            if bucket_key not in quotas:
                continue

            quota = quotas[bucket_key]
            seen_count[bucket_key] += 1
            n_seen = seen_count[bucket_key]

            entry = {
                'text': chunk_text,
                'script_type': script_type,
                'length_bucket': length_bucket,
                'source': 'raw_corpus',
                'category': bucket_name,
            }

            # Algorithm R
            if len(reservoirs[bucket_key]) < quota:
                reservoirs[bucket_key].append(entry)
            else:
                j = rng.randint(0, n_seen - 1)
                if j < quota:
                    reservoirs[bucket_key][j] = entry

        if total_lines % 50_000 == 0:
            elapsed = time.time() - start_time
            fill = sum(len(r) for r in reservoirs.values())
            print(f"    {total_lines:>12,} lines -> {total_chunks:>14,} chunks"
                  f"  | reservoirs: {fill:>8,}/{total_quota:,}"
                  f"  | {elapsed:.0f}s")

    elapsed = time.time() - start_time
    print(f"\n  Scanned {total_lines:,} lines -> {total_chunks:,} chunks in {elapsed:.1f}s")
    print(f"  Script distribution in corpus:")
    for script, count in sorted(script_counts.items(), key=lambda x: -x[1]):
        pct = count / max(total_chunks, 1) * 100
        print(f"      {script:15s}: {count:>14,} ({pct:.1f}%)")

    # Report reservoir fill levels
    print(f"\n  Reservoir fill per bucket:")
    underfilled = []
    for key in sorted(quotas.keys()):
        filled = len(reservoirs[key])
        quota = quotas[key]
        status = "[OK]" if filled >= quota else "[!!]"
        print(f"    {status} {key[0]:20s} x {key[1]:6s}: {filled:>7,} / {quota:>7,}")
        if filled < quota:
            underfilled.append((key, quota - filled))

    # Inject synthetic chunks into underfilled buckets
    if synthetic_chunks and underfilled:
        print(f"\n  Injecting synthetic chunks into {len(underfilled)} underfilled buckets...")
        synth_by_bucket = defaultdict(list)
        for chunk in synthetic_chunks:
            text = chunk.get('text', '')
            bucket_name = _classify_chunk(text, rare_chars_flat)
            length_bucket = get_length_bucket(len(text))
            bk = (bucket_name, length_bucket)
            synth_by_bucket[bk].append(chunk)

        synth_injected = 0
        for (bk, deficit) in underfilled:
            available = synth_by_bucket.get(bk, [])
            if available:
                rng.shuffle(available)
                to_add = available[:deficit]
                for chunk in to_add:
                    entry = {
                        'text': chunk['text'],
                        'script_type': chunk.get('script_type', detect_script_type(chunk['text'])),
                        'length_bucket': chunk.get('length_bucket', get_length_bucket(len(chunk['text']))),
                        'source': chunk.get('source', 'synthetic'),
                        'category': bk[0],
                    }
                    reservoirs[bk].append(entry)
                    synth_injected += 1
        print(f"  Injected {synth_injected:,} synthetic chunks")

    # Fill remaining open slots with leftover synthetic chunks
    if synthetic_chunks:
        synth_extra = 0
        for chunk in synthetic_chunks:
            text = chunk.get('text', '')
            bucket_name = _classify_chunk(text, rare_chars_flat)
            length_bucket = get_length_bucket(len(text))
            bk = (bucket_name, length_bucket)
            if bk in quotas and len(reservoirs[bk]) < quotas[bk]:
                entry = {
                    'text': text,
                    'script_type': chunk.get('script_type', detect_script_type(text)),
                    'length_bucket': chunk.get('length_bucket', get_length_bucket(len(text))),
                    'source': chunk.get('source', 'synthetic'),
                    'category': bk[0],
                }
                reservoirs[bk].append(entry)
                synth_extra += 1
        if synth_extra:
            print(f"  Injected {synth_extra:,} additional synthetic chunks into open slots")

    # Assemble final corpus
    corpus = []
    for key in sorted(reservoirs.keys()):
        corpus.extend(reservoirs[key])

    # Pad if still short via oversampling
    if len(corpus) < target_size:
        deficit = target_size - len(corpus)
        print(f"\n  [WARN] {deficit:,} chunks short, padding by oversampling...")
        if corpus:
            padding = [dict(entry) for entry in rng.choices(corpus, k=deficit)]
            for p in padding:
                p['source'] = 'padding'
                p['category'] = 'padding'
            corpus.extend(padding)

    # Guarantee coverage of every character in dict.txt
    min_occ = max(10, target_size // (len(allowed_chars) * 2))
    corpus = _guarantee_rare_chars(
        corpus, allowed_chars, allowed_chars, rng,
        min_per_char=min(500, min_occ),
    )

    # Shuffle and assign sequential IDs
    rng.shuffle(corpus)
    for i, entry in enumerate(corpus):
        entry['id'] = i + 1

    corpus = corpus[:target_size]

    print(f"\n  Final balanced corpus: {len(corpus):,} chunks")

    del reservoirs
    gc.collect()

    return corpus


# --- Persistence utilities ---

def save_corpus_manifest(corpus: List[Dict], output_path: str) -> None:
    """Save balanced corpus to a JSON manifest file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(corpus, f, ensure_ascii=False, indent=None)

    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"  Saved corpus manifest: {output_path} ({len(corpus):,} entries, {size_mb:.1f} MB)")


def compute_stats(corpus: List[Dict]) -> Dict:
    """Compute distribution statistics for the final corpus."""
    stats = {
        'total': len(corpus),
        'unique_chars': len(set(''.join(e['text'] for e in corpus))),
        'avg_length': sum(len(e['text']) for e in corpus) / max(len(corpus), 1),
        'script_distribution': Counter(),
        'length_distribution': Counter(),
        'source_distribution': Counter(),
        'category_distribution': Counter(),
    }

    for entry in corpus:
        stats['script_distribution'][entry.get('script_type', 'unknown')] += 1
        stats['length_distribution'][entry.get('length_bucket', 'unknown')] += 1
        stats['source_distribution'][entry.get('source', 'unknown')] += 1
        stats['category_distribution'][entry.get('category', 'unknown')] += 1

    for key in ['script_distribution', 'length_distribution',
                'source_distribution', 'category_distribution']:
        stats[key] = dict(stats[key])

    return stats


def save_stats(stats: Dict, output_path: str) -> None:
    """Save corpus statistics to a JSON file."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"  Saved stats: {output_path}")


def print_stats(stats: Dict) -> None:
    """Print a human-readable summary of corpus statistics."""
    print(f"\nCORPUS STATISTICS")
    print(f"  Total chunks: {stats['total']:,}")
    print(f"  Unique chars: {stats['unique_chars']}")
    print(f"  Avg length:   {stats['avg_length']:.1f} chars")

    for label, key in [
        ('Script Distribution', 'script_distribution'),
        ('Length Distribution', 'length_distribution'),
        ('Source Distribution', 'source_distribution'),
        ('Category Distribution', 'category_distribution'),
    ]:
        dist = stats.get(key, {})
        if dist:
            total = sum(dist.values())
            print(f"\n  {label}:")
            for name, count in sorted(dist.items(), key=lambda x: -x[1]):
                pct = count / max(total, 1) * 100
                print(f"    {name:20s}: {count:>8,} ({pct:5.1f}%)")
