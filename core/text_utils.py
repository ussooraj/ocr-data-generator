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


class FilteringTable(dict):
    """Dynamic translation table for highly optimized C-level character filtering."""
    def __init__(self, allowed_chars: Set[str]):
        super().__init__()
        self.allowed_ords = {ord(c) for c in allowed_chars}
        # Pre-fill standard ASCII characters to avoid __missing__ lookup overhead
        for i in range(128):
            c = chr(i)
            if c in ' \t\n\r':
                self[i] = 32 # ord(' ')
            elif c in allowed_chars:
                self[i] = i
            else:
                self[i] = None

    def __missing__(self, key: int):
        c = chr(key)
        if c in ' \t\n\r':
            val = 32
        elif key in self.allowed_ords:
            val = key
        else:
            val = None
        self[key] = val
        return val


_TRANSLATION_TABLES = {}


def get_filtering_table(allowed_chars: Set[str]) -> FilteringTable:
    cache_key = id(allowed_chars)
    if cache_key not in _TRANSLATION_TABLES:
        _TRANSLATION_TABLES[cache_key] = FilteringTable(allowed_chars)
    return _TRANSLATION_TABLES[cache_key]


def canonicalize_malayalam(text: str) -> str:
    if text.isascii():
        return text

    for legacy_seq, atomic in _CHILLU_MAP.items():
        if legacy_seq in text:
            text = text.replace(legacy_seq, atomic)

    if '\u200D' in text:
        text = text.replace('\u200D', '')   # Zero Width Joiner
    if '\u200C' in text:
        text = text.replace('\u200C', '')   # Zero Width Non-Joiner
    if '\u200B' in text:
        text = text.replace('\u200B', '')   # Zero Width Space
    if '\uFEFF' in text:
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

    if not text.isascii():
        text = unicodedata.normalize('NFC', text)
        text = canonicalize_malayalam(text)

    table = get_filtering_table(allowed_chars)
    text = text.translate(table)
    return _RE_H_WS.sub(' ', text).strip()


def detect_script_type(text: str) -> str:
    """Detect whether a chunk is malayalam, mixed, english, or symbol in a single C-speed pass."""
    has_ml = False
    has_en = False
    has_symbol = False

    for char in text:
        o = ord(char)
        if 0x0D00 <= o <= 0x0D7F:
            has_ml = True
        elif o < 128:
            if (65 <= o <= 90) or (97 <= o <= 122):
                has_en = True
            elif o != 32 and not (48 <= o <= 57) and o not in (9, 10, 13):
                has_symbol = True
        else:
            if not char.isalnum() and not char.isspace():
                has_symbol = True

    if has_ml:
        return 'mixed' if has_en else 'malayalam'
    elif has_symbol and not has_en:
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