"""Synthetic text synthesizer for gap-filling in the training corpus."""

import random
import re
import yaml
from pathlib import Path
from typing import Dict, List, Set, Optional
from collections import Counter

from core.text_utils import clean_text, detect_script_type, get_length_bucket


def load_word_dict(
    word_dict_path: str,
    allowed_chars: Set[str],
    max_entries: Optional[int] = None,
) -> List[str]:

    path = Path(word_dict_path)
    if not path.exists():
        print(f"  [WARN] Word dictionary not found: {word_dict_path}")
        return []

    import pickle
    import hashlib

    chars_str = ''.join(sorted(allowed_chars))
    chars_hash = hashlib.md5(chars_str.encode('utf-8')).hexdigest()
    mtime = path.stat().st_mtime
    cache_path = path.with_suffix('.cache.pkl')

    if cache_path.exists():
        try:
            with open(cache_path, 'rb') as cf:
                cache_data = pickle.load(cf)
            if (cache_data.get('mtime') == mtime and 
                cache_data.get('chars_hash') == chars_hash and
                cache_data.get('max_entries') == max_entries):
                words = cache_data['words']
                print(f"  Loaded word dictionary from cache: {cache_path} (instant)")
                print(f"  Extracted {len(words):,} unique Malayalam words")
                return words
        except Exception:
            pass

    print(f"  Loading word dictionary from: {word_dict_path}")

    words_set = set()

    with open(path, 'r', encoding='utf-8') as f:
        entries = yaml.safe_load(f)

    if not isinstance(entries, list):
        print(f"  [WARN] Unexpected format (expected list, got {type(entries).__name__})")
        return []

    count = 0
    for entry in entries:
        if max_entries and count >= max_entries:
            break
        count += 1

        headword = entry.get('entry', '')
        if headword:
            cleaned_head = re.sub(r'\d+$', '', headword).strip()
            if cleaned_head:
                filtered = clean_text(cleaned_head, allowed_chars)
                if filtered and _is_malayalam(filtered):
                    words_set.add(filtered)

        for defn in entry.get('defs', []):
            def_text = defn.get('entry', '')
            if def_text:
                for word in def_text.split():
                    word = word.strip('.,;:!?()"\'- ')
                    filtered = clean_text(word, allowed_chars)
                    if filtered and len(filtered) >= 2 and _is_malayalam(filtered):
                        words_set.add(filtered)

    words = sorted(words_set)

    # Save the parsed and cleaned list of words to pickle cache
    try:
        cache_data = {
            'mtime': mtime,
            'chars_hash': chars_hash,
            'max_entries': max_entries,
            'words': words,
        }
        with open(cache_path, 'wb') as cf:
            pickle.dump(cache_data, cf)
        print(f"  Saved parsed dictionary cache to: {cache_path}")
    except Exception:
        pass

    print(f"  Extracted {len(words):,} unique Malayalam words")
    return words


def _is_malayalam(text: str) -> bool:
    """Check if text contains at least one Malayalam character."""
    return any(0x0D00 <= ord(c) <= 0x0D7F for c in text)


def find_words_with_chars(
    words: List[str],
    target_chars: Set[str],
) -> Dict[str, List[str]]:
    """Map each target character to dictionary words containing it."""
    char_to_words = {c: [] for c in target_chars}

    for word in words:
        for c in target_chars:
            if c in word:
                char_to_words[c].append(word)

    return char_to_words


def generate_rare_char_texts(
    word_dict_words: List[str],
    rare_chars_config: Dict,
    allowed_chars: Set[str],
    count: int = 5000,
    seed: int = 42,
) -> List[Dict]:
    """Generate text chunks focused on rare characters.

    Returns:
        List of tagged chunk dicts with source='synthetic_rare'.
    """
    rng = random.Random(seed)

    all_rare = set()
    if rare_chars_config:
        all_rare.update(rare_chars_config.get('malayalam', []))
        all_rare.update(rare_chars_config.get('symbols', []))

    if not all_rare:
        return []

    char_to_words = find_words_with_chars(word_dict_words, all_rare)

    carriers = [
        "{word}",
        "{word} എന്ന വാക്ക്",
        "ഇത് {word} ആണ്",
        "{word} ഒരു പദം",
        "{word} എന്ന പേര്",
    ]

    results = []
    per_char = max(1, count // max(1, len(all_rare)))

    for char in all_rare:
        words_with_char = char_to_words.get(char, [])
        generated = 0

        # dictionary words (direct or in carrier phrase)
        if words_with_char:
            for _ in range(min(per_char, len(words_with_char) * 3)):
                word = rng.choice(words_with_char)

                if rng.random() < 0.5:
                    text = word
                else:
                    template = rng.choice(carriers)
                    text = template.format(word=word)

                text = clean_text(text, allowed_chars)
                if text and len(text) <= 60:
                    results.append(_make_entry(text, 'synthetic_rare'))
                    generated += 1
                    if generated >= per_char:
                        break

        # fallback simple patterns
        remaining = per_char - generated
        if remaining > 0 and char in allowed_chars:
            for _ in range(remaining):
                if word_dict_words:
                    common_word = rng.choice(word_dict_words[:1000])
                    text = f"{common_word} {char}"
                else:
                    text = char

                text = clean_text(text, allowed_chars)
                if text and len(text) <= 60:
                    results.append(_make_entry(text, 'synthetic_rare'))

    rng.shuffle(results)
    print(f"  Generated {len(results):,} rare-char-focused chunks")
    return results


def generate_number_templates(
    count: int = 5000,
    allowed_chars: Set[str] = None,
    seed: int = 42,
) -> List[Dict]:
    """
    Generate text chunks with document-style number patterns.
    Covers currency, dates, codes/IDs, math expressions, and ranges.
    """
    rng = random.Random(seed)

    templates = [
        # Currency
        lambda: f"₹ {rng.randint(1, 99999)}",
        lambda: f"Total: ₹ {rng.randint(100, 99999)}.00",
        lambda: f"₹ {rng.randint(1, 999)}.{rng.randint(0, 99):02d}",
        lambda: f"Amount: ₹ {rng.randint(1000, 99999)}",
        lambda: f"Price: ₹ {rng.randint(10, 9999)}",
        # Dates
        lambda: f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(1990, 2030)}",
        lambda: f"Date: {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(2000, 2026)}",
        lambda: f"{rng.randint(1, 28):02d}-{rng.randint(1, 12):02d}-{rng.randint(2000, 2026)}",
        # Codes & IDs
        lambda: f"File No: {rng.randint(1, 999)}/{rng.randint(2000, 2026)}",
        lambda: f"Page {rng.randint(1, 500)}",
        lambda: f"ID: {rng.randint(100, 9999)}-{rng.randint(100, 9999)}",
        lambda: f"No. {rng.randint(1, 9999)}",
        lambda: f"Reg. No. {rng.randint(1000, 99999)}",
        lambda: f"Ph: {rng.randint(7000000000, 9999999999)}",
        # Math
        lambda: f"{rng.randint(1, 100)} + {rng.randint(1, 100)} = {rng.randint(2, 200)}",
        lambda: f"{rng.randint(1, 1000)} ≤ {rng.randint(1, 1000)}",
        lambda: f"{rng.randint(1, 1000)} ≥ {rng.randint(1, 1000)}",
        lambda: f"{rng.randint(1, 100)} ≠ {rng.randint(1, 100)}",
        lambda: f"{rng.randint(1, 100)} ± {rng.randint(1, 10)}",
        lambda: f"{rng.randint(0, 360)}°",
        lambda: f"{rng.randint(1, 100)} ÷ {rng.randint(1, 10)}",
        # Ranges
        lambda: f"{rng.randint(1, 100)} - {rng.randint(100, 500)}",
        lambda: f"Rs. {rng.randint(100, 9999)} - {rng.randint(10000, 99999)}",
    ]

    results = []
    for _ in range(count):
        template_fn = rng.choice(templates)
        text = template_fn()

        if allowed_chars:
            text = clean_text(text, allowed_chars)

        if text and len(text) <= 60:
            results.append(_make_entry(text, 'synthetic_rules'))

    rng.shuffle(results)
    print(f"  Generated {len(results):,} number/math template chunks")
    return results


def generate_symbol_texts(
    allowed_chars: Set[str],
    count: int = 2000,
    length_mix: Optional[Dict[str, float]] = None,
    max_chars: int = 60,
    seed: int = 42,
) -> List[Dict]:
    """Generate text chunks heavy on symbols and punctuation."""
    rng = random.Random(seed)

    symbols = [c for c in allowed_chars if not c.isalnum() and not c.isspace()
               and ord(c) < 0x0D00]

    if not symbols:
        return []

    if not length_mix:
        length_mix = {
            'short': 0.25,
            'medium': 0.45,
            'long': 0.30,
        }

    short_templates = [
        lambda: ' '.join(rng.choice(symbols) for _ in range(rng.randint(2, 8))),
        lambda: f"{rng.randint(1, 999)} {rng.choice(symbols)} {rng.randint(1, 999)}",
        lambda: f"{rng.choice(symbols)} {rng.choice(symbols)} {rng.randint(1, 9999)}",
    ]
    medium_templates = [
        lambda: f"Ref: {rng.randint(10,999)}/{rng.randint(1000,9999)} {rng.choice(symbols)} {rng.randint(10,999)}",
        lambda: f"₹ {rng.randint(100,9999)} {rng.choice(symbols)} {rng.randint(1,99)}% {rng.choice(symbols)} {rng.randint(1,999)}",
        lambda: f"{rng.randint(10,999)} {rng.choice(symbols)} {rng.randint(10,999)} {rng.choice(symbols)} {rng.randint(10,999)} {rng.choice(symbols)} {rng.randint(10,999)}",
        lambda: f"Code {rng.randint(100,999)} {rng.choice(symbols)} ID {rng.randint(1000,9999)} {rng.choice(symbols)} {rng.randint(10,99)}",
    ]
    long_templates = [
        lambda: f"Inv {rng.randint(1000,9999)}/{rng.randint(10,99)} {rng.choice(symbols)} ₹ {rng.randint(1000,99999)} {rng.choice(symbols)} {rng.randint(1,99)}% {rng.choice(symbols)} Ref {rng.randint(100,999)}",
        lambda: f"{rng.randint(10,999)} {rng.choice(symbols)} {rng.randint(10,999)} {rng.choice(symbols)} {rng.randint(10,999)} {rng.choice(symbols)} {rng.randint(10,999)} {rng.choice(symbols)} {rng.randint(10,999)}",
        lambda: f"Acct {rng.randint(1000,9999)} {rng.choice(symbols)} Page {rng.randint(1,999)} {rng.choice(symbols)} Total ₹ {rng.randint(1000,99999)} {rng.choice(symbols)} {rng.randint(1,12)}/{rng.randint(2000,2026)}",
    ]

    template_groups = {
        'short': short_templates,
        'medium': medium_templates,
        'long': long_templates,
    }

    buckets = list(length_mix.keys())
    weights = [max(0.0, float(length_mix[bucket])) for bucket in buckets]

    results = []
    for _ in range(count):
        target_bucket = rng.choices(buckets, weights=weights, k=1)[0]
        text = rng.choice(template_groups[target_bucket])()
        text = clean_text(text, allowed_chars)

        if text and len(text) <= max_chars:
            results.append(_make_entry(text, 'synthetic_rules'))

    rng.shuffle(results)
    print(f"  Generated {len(results):,} symbol-heavy chunks")
    return results


def _make_entry(text: str, source: str) -> Dict:
    """Create a tagged entry dict for a synthetic chunk."""
    return {
        'text': text,
        'script_type': detect_script_type(text),
        'length_bucket': get_length_bucket(len(text)),
        'length': len(text),
        'has_rare_chars': False,
        'rare_chars': [],
        'source': source,
    }


def synthesize_all(
    word_dict_path: str,
    allowed_chars: Set[str],
    rare_chars_config: Dict,
    target_synthetic_count: int,
    synthetic_mix: Optional[Dict[str, float]] = None,
    lengths: Optional[Dict[str, float]] = None,
    max_chars: int = 60,
    seed: int = 42,
) -> List[Dict]:
    """Orchestrate all synthetic text generation.

    Distributes the target count as: 40% rare-char focused,
    40% number/math templates, 20% symbol-heavy.
    """
    print(f"\nSYNTHESIZER: Generating {target_synthetic_count:,} synthetic chunks")

    if not synthetic_mix:
        synthetic_mix = {
            'rare': 0.40,
            'numbers': 0.40,
            'symbols': 0.20,
        }

    rare_count = int(target_synthetic_count * synthetic_mix.get('rare', 0.40))
    number_count = int(target_synthetic_count * synthetic_mix.get('numbers', 0.40))
    symbol_count = max(0, target_synthetic_count - rare_count - number_count)

    word_dict_words = load_word_dict(word_dict_path, allowed_chars)

    rare_chunks = generate_rare_char_texts(
        word_dict_words, rare_chars_config, allowed_chars,
        count=rare_count, seed=seed
    )

    number_chunks = generate_number_templates(
        count=number_count, allowed_chars=allowed_chars, seed=seed + 1
    )

    symbol_chunks = generate_symbol_texts(
        allowed_chars,
        count=symbol_count,
        length_mix=lengths,
        max_chars=max_chars,
        seed=seed + 2,
    )

    all_synthetic = rare_chunks + number_chunks + symbol_chunks

    print(f"  Total synthetic: {len(all_synthetic):,} "
          f"(rare={len(rare_chunks)}, numbers={len(number_chunks)}, symbols={len(symbol_chunks)})")

    return all_synthetic
