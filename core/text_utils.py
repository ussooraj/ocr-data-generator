"""Text processing utilities for corpus cleaning and classification.

All character filtering is governed by dict.txt -- the sole source of truth
for allowed characters. ZWJ (U+200D) and ZWNJ (U+200C) are excluded from
dict.txt because they are invisible rendering hints with no visual features,
which degrade CTC-based OCR training.

Before filtering, legacy ZWJ-based chillu sequences are canonicalized to
their atomic Unicode equivalents (introduced in Unicode 5.1). This prevents
the silent corruption of chillus when ZWJ is stripped.
"""

import unicodedata
import re
import random
from typing import Set, List
from pathlib import Path

_RE_H_WS = re.compile(r'[ \t]+')

# Legacy chillu sequences: Consonant + Virama (U+0D4D) + ZWJ (U+200D)
# mapped to their atomic Unicode equivalents (U+0D7A–U+0D7F).
_CHILLU_MAP = {
    '\u0D23\u0D4D\u200D': '\u0D7A',  # ണ + ് + ZWJ → ൺ (Chillu NN)
    '\u0D28\u0D4D\u200D': '\u0D7B',  # ന + ് + ZWJ → ൻ (Chillu N)
    '\u0D30\u0D4D\u200D': '\u0D7C',  # ര + ് + ZWJ → ർ (Chillu RR)
    '\u0D32\u0D4D\u200D': '\u0D7D',  # ല + ് + ZWJ → ൽ (Chillu L)
    '\u0D33\u0D4D\u200D': '\u0D7E',  # ള + ് + ZWJ → ൾ (Chillu LL)
    '\u0D15\u0D4D\u200D': '\u0D7F',  # ക + ് + ZWJ → ൿ (Chillu K)
}


def canonicalize_malayalam(text: str) -> str:
    for legacy_seq, atomic in _CHILLU_MAP.items():
        text = text.replace(legacy_seq, atomic)

    text = text.replace('\u200D', '')   # Zero Width Joiner
    text = text.replace('\u200C', '')   # Zero Width Non-Joiner
    text = text.replace('\u200B', '')   # Zero Width Space
    text = text.replace('\uFEFF', '')   # Byte Order Mark

    return text


def load_allowed_chars(dict_path: str) -> Set[str]:

    allowed = set()
    path = Path(dict_path)

    if not path.exists():
        raise FileNotFoundError(f"Dictionary file not found: {dict_path}")

    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            char = line.rstrip('\n\r')
            if char:
                allowed.add(char)

    allowed.add(' ')
    return allowed


def clean_text(text: str, allowed_chars: Set[str]) -> str:

    if not text:
        return ""

    text = unicodedata.normalize('NFC', text)
    text = canonicalize_malayalam(text)

    filtered_chars = []

    for char in text:
        if char in ' \t\n\r':
            filtered_chars.append(' ')
            continue

        if char in allowed_chars:
            filtered_chars.append(char)
            continue

    result = ''.join(filtered_chars)
    result = _RE_H_WS.sub(' ', result)
    return result.strip()


def detect_script_type(text: str) -> str:

    has_ml = any(0x0D00 <= ord(c) <= 0x0D7F for c in text)
    has_en = any(ord(c) < 128 and c.isalpha() for c in text)
    has_digit = any(c.isdigit() for c in text)
    has_symbol = any(not c.isalnum() and not c.isspace() for c in text)

    if has_ml and has_en:
        return 'mixed'
    elif has_ml:
        return 'malayalam'
    elif has_symbol and not has_en and not has_ml:
        return 'symbol'
    else:
        return 'english'


def get_length_bucket(
    length: int,
    short_max: int = 10,
    medium_max: int = 30,
) -> str:

    if length <= short_max:
        return 'short'
    elif length <= medium_max:
        return 'medium'
    else:
        return 'long'


def chunk_line(
    text: str,
    word_range: tuple = (1, 12),
    max_chars: int = 60
) -> List[str]:
    """
    Args:
        text: Cleaned text line.
        word_range: (min_words, max_words) per chunk.
        max_chars: Maximum characters per chunk.

    Returns:
        List of text chunks, each <= max_chars.
    """
    words = text.split()
    if not words:
        return []

    if len(text) <= max_chars:
        return [text]

    chunks = []
    i = 0
    while i < len(words):
        n_words = random.randint(word_range[0], word_range[1])
        chunk_words = words[i:i + n_words]
        chunk = ' '.join(chunk_words)

        if len(chunk) <= max_chars and chunk.strip():
            chunks.append(chunk)
        elif len(chunk) > max_chars:
            for w in chunk_words:
                if len(w) <= max_chars and w.strip():
                    chunks.append(w)

        i += n_words

    return chunks