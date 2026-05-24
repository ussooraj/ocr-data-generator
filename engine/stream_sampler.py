"""
Streams the entire corpus once, applying Algorithm R reservoir sampling
per (script_type x length_bucket) bucket. No intermediate files written.

after scanning all N chunks, every chunk has exactly target/N probability of
being in the final set. 
"""

import gc
import json
import math
import multiprocessing
import random
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from collections import Counter, defaultdict

from core.text_utils import (
    clean_text,
    detect_script_type,
    get_length_bucket,
    chunk_line,
)
from core.stream_loader import stream_corpus_lines, stream_files_lines


# --- Bucket quota computation ---

def compute_quotas(
    target_size: int,
    distribution: Dict[str, float],
    lengths: Dict[str, float],
) -> Dict[tuple, int]:
    """Compute per-bucket quotas from distribution x length allocations."""
    weights = {}
    for script_type, script_frac in distribution.items():
        for length_bucket, length_frac in lengths.items():
            weights[(script_type, length_bucket)] = float(script_frac) * float(length_frac)
    return _largest_remainder_allocation(target_size, weights)


def _largest_remainder_allocation(total: int, weights: Dict[Tuple[str, str], float]) -> Dict[Tuple[str, str], int]:
    """Allocate integer counts while preserving the exact total."""
    if total <= 0 or not weights:
        return {key: 0 for key in weights}

    total_weight = sum(max(0.0, weight) for weight in weights.values())
    if total_weight <= 0:
        return {key: 0 for key in weights}

    exact = {key: total * (max(0.0, weight) / total_weight) for key, weight in weights.items()}
    allocation = {key: int(math.floor(value)) for key, value in exact.items()}
    remainder = total - sum(allocation.values())

    ranked = sorted(
        weights,
        key=lambda key: (exact[key] - allocation[key], exact[key], key),
        reverse=True,
    )
    for key in ranked[:remainder]:
        allocation[key] += 1

    return allocation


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


def _classify_entry(text: str, source: str) -> str:
    """Classify text into its primary sampling bucket."""
    if source.startswith('synthetic_rare') or source.startswith('synthetic_coverage'):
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


def _coverage_target_for_char(
    char: str,
    current_count: int,
    target_size: int,
    boost_chars: Set[str],
    coverage_config: Optional[Dict],
) -> Tuple[int, int]:
    """Return mandatory and boost targets for a character."""
    coverage_cfg = coverage_config or {}
    base_target = max(1, int(coverage_cfg.get('min_dict_occurrences', 1)))
    boost_target = max(base_target, math.ceil(target_size * float(coverage_cfg.get('boost_target_ratio', 0.0015))))
    missing_target = max(base_target, math.ceil(target_size * float(coverage_cfg.get('missing_target_ratio', 0.003))))

    mandatory_target = base_target
    dynamic_target = base_target
    if current_count == 0:
        dynamic_target = missing_target
    elif char in boost_chars:
        dynamic_target = boost_target

    return mandatory_target, dynamic_target


def _coverage_category_for_char(char: str) -> str:
    """Map a character to the least disruptive synthetic coverage bucket."""
    if ord(char) < 128 and char.isalpha():
        return 'english_only'
    if char.isdigit() or ord(char) < 128 or char in {'₹', '€', '£', '¥', '©', '®', '°', '±', '÷', '∴', '≈', '≠', '≤', '≥', '।', '॥'}:
        return 'symbol_heavy'
    return 'rare_char_focus'


def _coverage_token_for_char(char: str) -> str:
    """Create a compact structural carrier for a character."""
    codepoint = ord(char)
    category = unicodedata.category(char)

    if 0x0D00 <= codepoint <= 0x0D7F:
        if category.startswith('M'):
            return f"ക{char}"
        if 0x0D58 <= codepoint <= 0x0D5E or 0x0D70 <= codepoint <= 0x0D78:
            return f"1 {char} 2"
        return char

    if char in {'≤', '≥', '≠', '±', '÷', '∴', '≈'}:
        return f"1 {char} 2"
    if char == '₹':
        return f"{char} 1"

    return char


def _build_coverage_entries(
    char_occurrences: List[str],
    allowed_chars: Set[str],
    short_max: int,
    medium_max: int,
    max_chars: int,
    coverage_config: Optional[Dict],
    max_entries: Optional[int] = None,
) -> List[Dict]:
    """Pack coverage characters into grouped synthetic entries."""
    if not char_occurrences:
        return []

    grouped_max = min(max_chars, int((coverage_config or {}).get('grouped_entry_max_chars', 40)))
    by_category = defaultdict(list)
    for char in char_occurrences:
        by_category[_coverage_category_for_char(char)].append(char)

    entries = []
    for category in ('english_only', 'symbol_heavy', 'rare_char_focus'):
        chars = by_category.get(category, [])
        if not chars:
            continue

        tokens: List[str] = []
        current_len = 0
        for char in chars:
            token = _coverage_token_for_char(char)
            add_len = len(token) + (1 if tokens else 0)
            if tokens and current_len + add_len > grouped_max:
                text = clean_text(' '.join(tokens), allowed_chars)
                if text:
                    entries.append({
                        'text': text,
                        'script_type': detect_script_type(text),
                        'length_bucket': get_length_bucket(len(text), short_max, medium_max),
                        'source': 'synthetic_coverage',
                        'category': category,
                    })
                    if max_entries is not None and len(entries) >= max_entries:
                        return entries
                tokens = []
                current_len = 0

            tokens.append(token)
            current_len += add_len

        if tokens:
            text = clean_text(' '.join(tokens), allowed_chars)
            if text:
                entries.append({
                    'text': text,
                    'script_type': detect_script_type(text),
                    'length_bucket': get_length_bucket(len(text), short_max, medium_max),
                    'source': 'synthetic_coverage',
                    'category': category,
                })
                if max_entries is not None and len(entries) >= max_entries:
                    return entries

    return entries


def _select_replacement_indices(
    corpus: List[Dict],
    required: int,
    distribution: Optional[Dict[str, float]],
    rng: random.Random,
) -> List[int]:
    """Pick replacement slots with minimal impact on category balance."""
    if required <= 0:
        return []

    selected: List[int] = []
    used = set()

    def add_indices(indices: List[int]) -> None:
        for idx in indices:
            if idx in used:
                continue
            used.add(idx)
            selected.append(idx)
            if len(selected) >= required:
                return

    add_indices([i for i, entry in enumerate(corpus) if entry.get('source') == 'padding' or entry.get('category') == 'padding'])
    if len(selected) >= required:
        return selected

    actual_counts = Counter(entry.get('category', entry.get('script_type', 'unknown')) for entry in corpus)
    target_counts = {}
    if distribution:
        weights = {(category, 'all'): float(weight) for category, weight in distribution.items()}
        target_counts = {category: count for (category, _), count in _largest_remainder_allocation(len(corpus), weights).items()}

    surplus_categories = []
    for category, count in actual_counts.items():
        target_count = target_counts.get(category, 0)
        surplus = max(0, count - target_count)
        if surplus > 0:
            surplus_categories.append((category, surplus))

    surplus_categories.sort(key=lambda item: (item[1], item[0]), reverse=True)
    for category, _ in surplus_categories:
        synthetic_first = [
            i for i, entry in enumerate(corpus)
            if i not in used
            and entry.get('category') == category
            and str(entry.get('source', '')).startswith('synthetic')
        ]
        add_indices(synthetic_first)
        if len(selected) >= required:
            return selected

        same_category = [
            i for i, entry in enumerate(corpus)
            if i not in used and entry.get('category') == category
        ]
        add_indices(same_category)
        if len(selected) >= required:
            return selected

    fallback_synthetic = [
        i for i, entry in enumerate(corpus)
        if i not in used and str(entry.get('source', '')).startswith('synthetic')
    ]
    add_indices(fallback_synthetic)
    if len(selected) >= required:
        return selected

    fallback_all = [i for i in range(len(corpus)) if i not in used]
    rng.shuffle(fallback_all)
    add_indices(fallback_all)
    return selected


def _apply_coverage_plan(
    corpus: List[Dict],
    allowed_chars: Set[str],
    target_size: int,
    rare_chars_config: Optional[Dict],
    coverage_config: Optional[Dict],
    distribution: Optional[Dict[str, float]],
    short_max: int,
    medium_max: int,
    max_chars: int,
    rng: random.Random,
) -> List[Dict]:
    """Guarantee full dictionary coverage, then spend remaining budget on boosts."""
    boost_chars = _flatten_rare_chars(rare_chars_config) & allowed_chars
    non_space_chars = sorted(allowed_chars - {' '}, key=ord)
    char_counts = Counter(c for entry in corpus for c in entry['text'] if not c.isspace())

    mandatory_occurrences: List[str] = []
    boost_occurrences: List[str] = []
    for char in non_space_chars:
        current = char_counts.get(char, 0)
        mandatory_target, dynamic_target = _coverage_target_for_char(
            char,
            current,
            target_size,
            boost_chars,
            coverage_config,
        )

        mandatory_occurrences.extend([char] * max(0, mandatory_target - current))
        boost_occurrences.extend([char] * max(0, dynamic_target - max(current, mandatory_target)))

    mandatory_entries = _build_coverage_entries(
        mandatory_occurrences,
        allowed_chars,
        short_max,
        medium_max,
        max_chars,
        coverage_config,
    )

    max_adjustments = max(len(mandatory_entries), math.ceil(target_size * float((coverage_config or {}).get('max_adjustment_fraction', 0.20))))
    remaining_budget = max(0, max_adjustments - len(mandatory_entries))
    boost_entries = _build_coverage_entries(
        boost_occurrences,
        allowed_chars,
        short_max,
        medium_max,
        max_chars,
        coverage_config,
        max_entries=remaining_budget,
    )

    planned_entries = mandatory_entries + boost_entries
    if not planned_entries:
        return corpus

    replacement_indices = _select_replacement_indices(corpus, len(planned_entries), distribution, rng)
    for replacement_idx, coverage_entry in zip(replacement_indices, planned_entries):
        corpus[replacement_idx] = coverage_entry

    if len(boost_occurrences) > 0 and len(boost_entries) < len(_build_coverage_entries(boost_occurrences, allowed_chars, short_max, medium_max, max_chars, coverage_config)):
        print(
            f"\n  [WARN] Coverage boost capped at {max_adjustments:,} replacements; "
            "full dictionary coverage is preserved, extra boost targets may remain below goal."
        )

    print(
        f"\n  Coverage planner injected {len(planned_entries):,} grouped entries "
        f"(mandatory={len(mandatory_entries):,}, boost={len(boost_entries):,})"
    )

    return corpus


def stream_sampler_worker(
    file_paths: List[Path],
    allowed_chars: Set[str],
    quotas: Dict[tuple, int],
    word_range: tuple,
    max_chars: int,
    short_max: int,
    medium_max: int,
    seed: int,
) -> Tuple[Dict[tuple, List[Dict]], Dict[tuple, int], int, int, Dict[str, int]]:
    """Worker task for Phase 1 stream sampling."""
    rng = random.Random(seed)
    reservoirs = {key: [] for key in quotas}
    seen_count = Counter()
    total_lines = 0
    total_chunks = 0
    script_counts = Counter()

    for raw_line in stream_files_lines(file_paths):
        total_lines += 1
        cleaned = clean_text(raw_line, allowed_chars)
        if not cleaned:
            continue

        chunks = chunk_line(cleaned, word_range, max_chars)
        for chunk_text in chunks:
            if not chunk_text.strip():
                continue

            total_chunks += 1
            script_type = detect_script_type(chunk_text)
            bucket_name = _SCRIPT_TO_BUCKET.get(script_type, 'symbol_heavy')
            length_bucket = get_length_bucket(len(chunk_text), short_max, medium_max)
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

    return reservoirs, dict(seen_count), total_lines, total_chunks, dict(script_counts)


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
    coverage_config: Optional[Dict] = None,
    seed: int = 42,
    synthetic_chunks: Optional[List[Dict]] = None,
    workers: int = 1,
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

    # Discover and sort files
    corpus_path = Path(corpus_dir)
    txt_files = list(corpus_path.glob("**/*.txt"))
    jsonl_files = list(corpus_path.glob("**/*.jsonl"))
    all_files = sorted(txt_files + jsonl_files)

    if workers <= 1 or len(all_files) <= 1:
        # Fallback to pure single-threaded streaming
        for raw_line in stream_corpus_lines(corpus_path):
            total_lines += 1

            cleaned = clean_text(raw_line, allowed_chars)
            if not cleaned:
                continue

            chunks = chunk_line(cleaned, word_range, max_chars)

            for chunk_text in chunks:
                if not chunk_text.strip():
                    continue

                total_chunks += 1

                script_type = detect_script_type(chunk_text)
                bucket_name = _SCRIPT_TO_BUCKET.get(script_type, 'symbol_heavy')
                length_bucket = get_length_bucket(len(chunk_text), short_max, medium_max)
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
    else:
        # Parallel stream sampling logic!
        print(f"  Running in parallel with {workers} workers across {len(all_files)} files")

        # 1. Distribute files among workers
        file_chunks = [[] for _ in range(workers)]
        for idx, file_path in enumerate(all_files):
            file_chunks[idx % workers].append(file_path)

        # 2. Spawning process pool with 'spawn' context
        ctx = multiprocessing.get_context('spawn')

        tasks = []
        for w_idx in range(workers):
            w_files = file_chunks[w_idx]
            w_seed = seed + w_idx + 1000
            tasks.append((
                w_files,
                allowed_chars,
                quotas,
                word_range,
                max_chars,
                short_max,
                medium_max,
                w_seed,
            ))

        with ctx.Pool(processes=workers) as pool:
            worker_results = pool.starmap(stream_sampler_worker, tasks)

        # 3. Merge worker stats
        total_lines = sum(r[2] for r in worker_results)
        total_chunks = sum(r[3] for r in worker_results)

        for r in worker_results:
            for s_type, s_count in r[4].items():
                script_counts[s_type] += s_count

        # 4. Perform weighted merge of reservoirs for each bucket key
        rng_merge = random.Random(seed)
        for key in quotas:
            candidates = []
            worker_seen = []
            for r in worker_results:
                w_res = r[0].get(key, [])
                w_seen_cnt = r[1].get(key, 0)
                if w_seen_cnt > 0:
                    candidates.append(w_res)
                    worker_seen.append(w_seen_cnt)
                    seen_count[key] += w_seen_cnt

            N = seen_count[key]
            M = quotas[key]

            if N <= M:
                # Just take all
                for w_res in candidates:
                    reservoirs[key].extend(w_res)
            else:
                # Weighted sampling without replacement (Algorithm A-ES)
                all_items = []
                all_weights = []
                for w_res, n_i in zip(candidates, worker_seen):
                    k_i = len(w_res)
                    if k_i > 0:
                        w_i = n_i / k_i
                        for item in w_res:
                            all_items.append(item)
                            all_weights.append(w_i)

                # Key = r^(1/w)
                keys = [rng_merge.random() ** (1.0 / w) for w in all_weights]
                sorted_candidates = [item for _, item in sorted(zip(keys, all_items), key=lambda x: x[0], reverse=True)]
                reservoirs[key] = sorted_candidates[:M]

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
            source = chunk.get('source', 'synthetic')
            bucket_name = _classify_entry(text, source)
            length_bucket = get_length_bucket(len(text), short_max, medium_max)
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
            source = chunk.get('source', 'synthetic')
            bucket_name = _classify_entry(text, source)
            length_bucket = get_length_bucket(len(text), short_max, medium_max)
            bk = (bucket_name, length_bucket)
            if bk in quotas and len(reservoirs[bk]) < quotas[bk]:
                entry = {
                    'text': text,
                    'script_type': chunk.get('script_type', detect_script_type(text)),
                    'length_bucket': chunk.get('length_bucket', get_length_bucket(len(text), short_max, medium_max)),
                    'source': source,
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

    corpus = _apply_coverage_plan(
        corpus=corpus,
        allowed_chars=allowed_chars,
        target_size=target_size,
        rare_chars_config=rare_chars_config,
        coverage_config=coverage_config,
        distribution=distribution,
        short_max=short_max,
        medium_max=medium_max,
        max_chars=max_chars,
        rng=rng,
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
