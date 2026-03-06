"""Pre-render corpus validator."""

import math
from typing import Dict, List, Set, Optional
from collections import Counter


def flatten_config_chars(char_config: Optional[Dict]) -> Set[str]:
    """Flatten a nested character config into a single set."""
    flat = set()
    if not char_config:
        return flat

    for chars in char_config.values():
        if isinstance(chars, list):
            flat.update(chars)
    return flat


def compute_dynamic_rare_target(total_entries: int, coverage_config: Optional[Dict] = None) -> int:
    """Return the dynamic minimum count for configured boost characters."""
    coverage_cfg = coverage_config or {}
    base_min = max(1, int(coverage_cfg.get('min_dict_occurrences', 1)))
    ratio = float(coverage_cfg.get('boost_target_ratio', 0.0015))
    return max(base_min, math.ceil(total_entries * ratio))


def verify_corpus(
    corpus: List[Dict],
    allowed_chars: Set[str],
    max_text_length: int = 60,
    target_distribution: Optional[Dict[str, float]] = None,
    rare_chars_config: Optional[Dict] = None,
    coverage_config: Optional[Dict] = None,
    tolerance: float = 0.05,
) -> Dict:
    """Validate the balanced corpus for training readiness.

    Returns:
        Dict with keys:
            valid (bool): True if corpus passes all checks.
            errors (list): Critical issues that must be fixed.
            warnings (list): Non-critical issues worth noting.
            stats (dict): Validation statistics.
    """
    errors = []
    warnings = []
    stats = {
        'total_entries': len(corpus),
        'invalid_char_entries': 0,
        'overlength_entries': 0,
        'empty_entries': 0,
    }

    if not corpus:
        errors.append("Corpus is empty")
        return {'valid': False, 'errors': errors, 'warnings': warnings, 'stats': stats}

    configured_chars = flatten_config_chars(rare_chars_config)
    missing_from_dict = sorted(configured_chars - allowed_chars, key=ord)
    if missing_from_dict:
        errors.append(
            "Configured boost chars missing from active dictionary: "
            + ", ".join(f"'{c}' (U+{ord(c):04X})" for c in missing_from_dict)
        )

    # Check 1: character validity
    invalid_chars = Counter()
    char_frequency = Counter()

    for entry in corpus:
        text = entry.get('text', '')

        if not text:
            stats['empty_entries'] += 1
            continue

        entry_has_invalid = False
        for char in text:
            if char.isspace():
                continue

            char_frequency[char] += 1

            if char not in allowed_chars:
                invalid_chars[char] += 1
                entry_has_invalid = True

        if entry_has_invalid:
            stats['invalid_char_entries'] += 1

    if invalid_chars:
        errors.append(
            f"Found {len(invalid_chars)} invalid characters "
            f"(not in dict.txt) across {stats['invalid_char_entries']} entries: "
            + ", ".join(f"'{c}' (U+{ord(c):04X}): {n}"
                       for c, n in invalid_chars.most_common(10))
        )

    stats['invalid_chars'] = dict(invalid_chars.most_common(50))
    stats['unique_chars_in_corpus'] = len(char_frequency)

    # Check 2: text length
    overlength = []
    for i, entry in enumerate(corpus):
        text = entry.get('text', '')
        if len(text) > max_text_length:
            stats['overlength_entries'] += 1
            if len(overlength) < 5:
                overlength.append((i, len(text), text[:30] + '...'))

    if overlength:
        errors.append(
            f"{stats['overlength_entries']} entries exceed max_text_length={max_text_length}: "
            + "; ".join(f"entry {i}: {l} chars" for i, l, _ in overlength)
        )

    # Check 3: distribution quotas
    if target_distribution:
        actual_dist = Counter()
        for entry in corpus:
            cat = entry.get('category', entry.get('script_type', 'unknown'))
            actual_dist[cat] += 1

        total = len(corpus)
        for category, target_frac in target_distribution.items():
            actual_count = actual_dist.get(category, 0)
            actual_frac = actual_count / total if total > 0 else 0
            deviation = abs(actual_frac - target_frac)

            if deviation > tolerance:
                warnings.append(
                    f"Distribution mismatch for '{category}': "
                    f"target={target_frac:.1%}, actual={actual_frac:.1%} "
                    f"(deviation={deviation:.1%}, tolerance={tolerance:.1%})"
                )

        stats['category_distribution'] = dict(actual_dist)

    # Check 4: rare character coverage
    if configured_chars:
        min_rare_count = compute_dynamic_rare_target(len(corpus), coverage_config)
        rare_stats = {}
        for rc in sorted(configured_chars, key=ord):
            count = char_frequency.get(rc, 0)
            rare_stats[rc] = count

            if count < min_rare_count:
                warnings.append(
                    f"Rare char '{rc}' (U+{ord(rc):04X}) has {count} occurrences "
                    f"(minimum: {min_rare_count})"
                )

        stats['rare_char_coverage'] = rare_stats

    # Check 5: dict.txt coverage
    chars_in_corpus = set(char_frequency.keys())
    non_space_allowed = allowed_chars - {' '}
    chars_not_in_corpus = non_space_allowed - chars_in_corpus

    if chars_not_in_corpus:
        missing_display = [f"'{c}' (U+{ord(c):04X})" for c in sorted(chars_not_in_corpus, key=ord)]
        if len(missing_display) > 10:
            errors.append(
                f"{len(chars_not_in_corpus)} dict.txt chars not present in corpus! "
                f"Must guarantee 100% coverage: "
                + ", ".join(missing_display[:10]) + "..."
            )
        else:
            errors.append(
                f"{len(chars_not_in_corpus)} dict.txt chars not present in corpus! "
                f"Must guarantee 100% coverage: "
                + ", ".join(missing_display)
            )

    stats['dict_coverage'] = f"{len(chars_in_corpus)}/{len(non_space_allowed)}"
    stats['configured_boost_chars'] = len(configured_chars)
    if configured_chars:
        stats['dynamic_rare_target'] = compute_dynamic_rare_target(len(corpus), coverage_config)

    if stats['empty_entries'] > 0:
        warnings.append(f"{stats['empty_entries']} empty entries in corpus")

    is_valid = len(errors) == 0

    return {
        'valid': is_valid,
        'errors': errors,
        'warnings': warnings,
        'stats': stats,
    }


def print_validation_report(report: Dict) -> None:
    """Print a human-readable corpus validation report."""
    print(f"\n{'='*60}")
    print(f"CORPUS VALIDATION REPORT")
    print(f"{'='*60}")

    stats = report['stats']
    print(f"  Total entries:      {stats['total_entries']:,}")
    print(f"  Unique chars:       {stats.get('unique_chars_in_corpus', 'N/A')}")
    print(f"  Dict coverage:      {stats.get('dict_coverage', 'N/A')}")
    print(f"  Invalid char entries: {stats['invalid_char_entries']}")
    print(f"  Overlength entries:  {stats['overlength_entries']}")
    print(f"  Empty entries:       {stats['empty_entries']}")

    if report['errors']:
        print(f"\nERRORS ({len(report['errors'])}):")
        for err in report['errors']:
            print(f"  - {err}")

    if report['warnings']:
        print(f"\nWARNINGS ({len(report['warnings'])}):")
        for warn in report['warnings']:
            print(f"  - {warn}")

    if report['valid']:
        print(f"\nCORPUS IS VALID -- ready for rendering")
    else:
        print(f"\nCORPUS VALIDATION FAILED -- fix errors before rendering")

    print(f"{'='*60}")
