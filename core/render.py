"""Text rendering engine using Pango/Cairo with font coverage analysis.

Uses fontTools to inspect glyph coverage per font, Pango for complex-script
text shaping (critical for Malayalam conjuncts), and Cairo for rasterization.
Renders text onto solid or textured backgrounds with alpha compositing.
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cairo
import gi
gi.require_version('Pango', '1.0')
gi.require_version('PangoCairo', '1.0')
from gi.repository import Pango, PangoCairo
from PIL import Image
from fontTools.ttLib import TTFont


SYSTEM_FALLBACK_FAMILIES = ["Noto Sans Malayalam", "Noto Sans", "DejaVu Sans", "sans-serif"]


def configure_fontconfig(fonts_dir: str) -> None:
    """Write a temporary fontconfig configuration pointing to `fonts_dir`.

    Sets FONTCONFIG_FILE and FONTCONFIG_PATH environment variables so that
    Pango/Cairo resolve fonts from the project's local fonts directory
    instead of system fonts only.
    """
    fonts_dir = os.path.abspath(fonts_dir)
    config_content = f"""<?xml version="1.0"?>
    <!DOCTYPE fontconfig SYSTEM "fonts.dtd">
    <fontconfig>
        <include ignore_missing="yes">/etc/fonts/fonts.conf</include>
        <dir>{fonts_dir}</dir>
        <match target="pattern">
            <edit name="prefer_outline" mode="assign"><bool>true</bool></edit>
        </match>
    </fontconfig>"""

    config_dir = Path(fonts_dir) / ".fontconfig"
    config_dir.mkdir(exist_ok=True)
    config_path = config_dir / "fonts.conf"
    config_path.write_text(config_content)

    os.environ['FONTCONFIG_FILE'] = str(config_path)
    cache_dir = config_dir / "cache"
    cache_dir.mkdir(exist_ok=True)
    os.environ['FONTCONFIG_PATH'] = str(config_dir)


class FontCache:
    """Indexed cache of available fonts with Unicode coverage metadata.

    On init, scans ``fonts_dir`` for .ttf/.otf files, extracts family names
    and cmap coverage via fontTools, and classifies each font as primary
    (has Malayalam glyphs) or fallback (Latin/other only).
    """

    def __init__(self, fonts_dir: str):
        self.fonts_dir = Path(fonts_dir)
        self.fonts: Dict[str, Dict] = {}
        self.primary_fonts: List[str] = []
        self.fallback_fonts: List[str] = []
        self._font_index = 0
        configure_fontconfig(fonts_dir)
        self._load_fonts()

    def _load_fonts(self) -> None:
        """Discover and analyze all font files in the fonts directory."""
        if not self.fonts_dir.exists():
            print(f"Warning: Fonts directory not found: {self.fonts_dir}")
            return

        font_files = self._discover_font_files()

        for font_path in font_files:
            try:
                self._analyze_font(font_path)
            except Exception as e:
                print(f"Warning: Could not load font {font_path.name}: {e}")

        print(f"FontCache: Loaded {len(self.fonts)} fonts")

    def _discover_font_files(self) -> List[Path]:
        """Recursively discover project fonts while skipping generated fontconfig files."""
        font_files: List[Path] = []
        for pattern in ("*.ttf", "*.otf"):
            font_files.extend(
                path for path in self.fonts_dir.rglob(pattern)
                if path.is_file() and ".fontconfig" not in path.parts
            )
        return sorted(set(font_files))

    def _analyze_font(self, font_path: Path) -> None:
        """Extract family name and Unicode coverage from a font file."""
        tt = TTFont(str(font_path))
        family = None
        for record in tt['name'].names:
            if record.nameID == 1:
                try:
                    family = record.toUnicode()
                    break
                except Exception:
                    pass

        if not family:
            family = font_path.stem

        coverage: Set[int] = set()
        if 'cmap' in tt:
            for table in tt['cmap'].tables:
                if hasattr(table, 'cmap'):
                    coverage.update(table.cmap.keys())

        tt.close()
        has_malayalam = any(0x0D00 <= cp <= 0x0D7F for cp in coverage)
        has_latin = any(
            (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A)
            for cp in coverage
        )
        has_digits = any(0x0030 <= cp <= 0x0039 for cp in coverage)
        has_symbols = any(
            not chr(cp).isalnum() and not chr(cp).isspace()
            for cp in coverage
            if cp <= 0x10FFFF
        )
        relative_parts = [part.lower() for part in font_path.relative_to(self.fonts_dir).parts[:-1]]

        self.fonts[str(font_path)] = {
            'family': family,
            'coverage': coverage,
            'is_primary': has_malayalam,
            'has_latin': has_latin,
            'has_digits': has_digits,
            'has_symbols': has_symbols,
            'coverage_size': len(coverage),
            'folder_hints': relative_parts,
            'path': str(font_path)
        }

        if has_malayalam:
            self.primary_fonts.append(str(font_path))
        else:
            self.fallback_fonts.append(str(font_path))

    def can_render(self, font_path: str, text: str) -> bool:
        """Check if a font has glyphs for every non-space character in ``text``."""
        if font_path not in self.fonts:
            return False
        coverage = self.fonts[font_path]['coverage']
        for char in text:
            if char.isspace():
                continue
            if ord(char) not in coverage:
                return False
        return True

    def get_compatible_fonts(self, text: str) -> List[str]:
        """Return all font paths that can fully render ``text``."""
        compatible = []
        for font_path in self.fonts:
            if self.can_render(font_path, text):
                compatible.append(font_path)
        return compatible

    def _get_text_profile(self, text: str) -> Dict[str, int]:
        """Summarize script makeup for font ranking."""
        profile = {
            'malayalam': 0,
            'latin': 0,
            'digits': 0,
            'symbols': 0,
        }

        for char in text:
            if char.isspace():
                continue

            codepoint = ord(char)
            if 0x0D00 <= codepoint <= 0x0D7F:
                profile['malayalam'] += 1
            elif char.isascii() and char.isalpha():
                profile['latin'] += 1
            elif char.isdigit():
                profile['digits'] += 1
            else:
                profile['symbols'] += 1

        return profile

    def _score_font_for_text(self, font_path: str, text: str, fully_compatible: bool) -> Tuple[float, int]:
        """Score a font for the text; higher is better."""
        data = self.fonts[font_path]
        profile = self._get_text_profile(text)
        unique_chars = {char for char in text if not char.isspace()}
        covered_chars = sum(1 for char in unique_chars if ord(char) in data['coverage'])
        family_name = data['family'].lower()

        score = float(covered_chars * 4)
        if fully_compatible:
            score += 50.0

        if profile['malayalam']:
            score += 20.0 if data['is_primary'] else -20.0
            if 'malayalam' in data['folder_hints'] or 'ml' in data['folder_hints']:
                score += 3.0
        else:
            score += 14.0 if not data['is_primary'] else -10.0
            if 'english' in data['folder_hints'] or 'latin' in data['folder_hints']:
                score += 3.0

        if profile['latin']:
            score += 10.0 if data['has_latin'] else -8.0
        if profile['digits']:
            score += 4.0 if data['has_digits'] else -4.0
        if profile['symbols']:
            score += 4.0 if data['has_symbols'] else -4.0
            if 'symbol' in data['folder_hints'] or 'symbols' in data['folder_hints']:
                score += 2.0
        elif profile['latin'] and ('symbol' in family_name or 'math' in family_name):
            score -= 8.0

        desired_scripts = sum(1 for key in ('malayalam', 'latin', 'digits', 'symbols') if profile[key] > 0)
        font_scripts = sum(
            1 for flag in ('is_primary', 'has_latin', 'has_digits', 'has_symbols')
            if data[flag]
        )
        score -= abs(font_scripts - desired_scripts) * 0.5
        score -= data['coverage_size'] / 100000.0

        return score, covered_chars

    def _pick_font(self, candidates: List[str], text: str, fully_compatible: bool, use_round_robin: bool) -> Optional[str]:
        """Pick from the highest-ranked candidates, optionally round-robin among ties."""
        if not candidates:
            return None

        scored = []
        for font_path in candidates:
            score, covered_chars = self._score_font_for_text(font_path, text, fully_compatible)
            scored.append((score, covered_chars, font_path))

        best_score = max(score for score, _, _ in scored)
        score_window = 2.0 if fully_compatible else 4.0
        best_candidates = [
            font_path for score, _, font_path in scored
            if score >= best_score - score_window
        ]

        if use_round_robin:
            idx = self._font_index % len(best_candidates)
            self._font_index += 1
            return best_candidates[idx]

        return random.choice(best_candidates)

    def _build_fallback_families(
        self,
        text: str,
        primary_path: Optional[str],
        allow_system_fallback: bool,
    ) -> List[str]:
        """Build a deduplicated local-first fallback chain."""
        scored = []
        for font_path in self.fonts:
            if font_path == primary_path:
                continue
            score, covered_chars = self._score_font_for_text(font_path, text, self.can_render(font_path, text))
            scored.append((score, covered_chars, self.fonts[font_path]['family']))

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

        seen = set()
        families: List[str] = []
        for _, _, family in scored:
            if family in seen:
                continue
            seen.add(family)
            families.append(family)

        if allow_system_fallback:
            for family in SYSTEM_FALLBACK_FAMILIES:
                if family not in seen:
                    families.append(family)
                    seen.add(family)

        return families

    def get_font_for_text(self, text: str, use_round_robin: bool = False) -> Tuple[str, List[str]]:
        """Select a primary font and build a fallback chain for `text`.

        Returns:
            (primary_family, fallback_families) name strings for Pango.
        """
        compatible = self.get_compatible_fonts(text)

        if compatible:
            selected = self._pick_font(compatible, text, fully_compatible=True, use_round_robin=use_round_robin)
            primary_family = self.fonts[selected]['family']
            fallback_families = self._build_fallback_families(
                text=text,
                primary_path=selected,
                allow_system_fallback=False,
            )
        else:
            selected = self._pick_font(
                list(self.fonts.keys()),
                text,
                fully_compatible=False,
                use_round_robin=use_round_robin,
            )

            if selected is not None:
                primary_family = self.fonts[selected]['family']
                fallback_families = self._build_fallback_families(
                    text=text,
                    primary_path=selected,
                    allow_system_fallback=True,
                )
            else:
                primary_family = "Noto Sans Malayalam"
                fallback_families = SYSTEM_FALLBACK_FAMILIES.copy()

        return primary_family, fallback_families

    def get_all_families(self) -> List[str]:
        """Return deduplicated list of all loaded font family names."""
        return list(set(data['family'] for data in self.fonts.values()))


_font_cache: Optional[FontCache] = None


def get_font_cache(fonts_dir: str) -> FontCache:
    """Return a singleton ``FontCache``, creating it on first call."""
    global _font_cache
    if _font_cache is None or str(_font_cache.fonts_dir) != fonts_dir:
        _font_cache = FontCache(fonts_dir)
    return _font_cache


def get_text_dimensions(
    text: str,
    font_family: str,
    fallback_families: List[str],
    font_size: int = 40,
    height: int = 48,
    padding: int = 8,
) -> Tuple[int, int]:
    """Measure pixel dimensions of `text` using Pango layout.

    Returns:
        (width, height) in pixels, where width includes padding.
    """
    all_families = [font_family] + fallback_families
    font_family_str = ", ".join(all_families)
    font_description = f"{font_family_str} {font_size}"

    temp_surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 1, 1)
    temp_ctx = cairo.Context(temp_surface)

    layout = PangoCairo.create_layout(temp_ctx)
    font_desc = Pango.FontDescription.from_string(font_description)
    layout.set_font_description(font_desc)
    layout.set_text(text, -1)

    text_width, text_height = layout.get_pixel_size()
    width = max(text_width + (padding * 2), 10)
    return width, height


def render_text_with_alpha(
    text: str,
    font_family: str,
    fallback_families: List[str],
    font_size: int = 40,
    text_color: Tuple[int, int, int] = (0, 0, 0),
    height: int = 48,
    padding: int = 8,
) -> Tuple[Image.Image, int]:
    """Render `text` onto a transparent RGBA surface via Pango/Cairo.

    Returns:
        (pil_image, width) -- the RGBA image and its pixel width.
    """
    all_families = [font_family] + fallback_families
    font_family_str = ", ".join(all_families)
    font_description = f"{font_family_str} {font_size}"

    text_r, text_g, text_b = text_color[0] / 255.0, text_color[1] / 255.0, text_color[2] / 255.0

    temp_surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, 1, 1)
    temp_ctx = cairo.Context(temp_surface)

    layout = PangoCairo.create_layout(temp_ctx)
    font_desc = Pango.FontDescription.from_string(font_description)
    layout.set_font_description(font_desc)
    layout.set_text(text, -1)

    text_width, text_height = layout.get_pixel_size()
    width = max(text_width + (padding * 2), 10)

    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surface)

    ctx.set_operator(cairo.OPERATOR_CLEAR)
    ctx.paint()
    ctx.set_operator(cairo.OPERATOR_OVER)
    ctx.set_source_rgb(text_r, text_g, text_b)

    layout = PangoCairo.create_layout(ctx)
    layout.set_font_description(font_desc)
    layout.set_text(text, -1)

    y_offset = (height - text_height) // 2
    ctx.move_to(padding, y_offset)
    PangoCairo.show_layout(ctx, layout)

    surface.flush()
    data = surface.get_data()

    pil_image = Image.frombuffer(
        "RGBA",
        (width, height),
        bytes(data),
        "raw",
        "BGRA",
        0,
        1
    )
    return pil_image, width


def render_text(
    text: str,
    font_cache: FontCache,
    font_size: int = 40,
    text_color: Tuple[int, int, int] = (0, 0, 0),
    bg_color: Tuple[int, int, int] = (255, 255, 255),
    height: int = 48,
    padding: int = 8,
    background_image: Optional[Image.Image] = None,
    font_family: Optional[str] = None,
    fallback_families: Optional[List[str]] = None,
) -> Image.Image:
    """Render `text` composited onto a background (solid color or image).

    If `font_family` is not provided, one is selected automatically
    via `font_cache`.

    Returns:
        Final RGB image with text composited onto the background.
    """
    if font_family is None:
        primary_family, fallbacks = font_cache.get_font_for_text(text)
    else:
        primary_family = font_family
        fallbacks = fallback_families or []

    text_img, width = render_text_with_alpha(
        text, primary_family, fallbacks,
        font_size, text_color, height, padding
    )

    if background_image is not None:
        bg = background_image.convert('RGBA')
        if bg.width != width or bg.height != height:
            scale = max(width / bg.width, height / bg.height)
            new_size = (int(bg.width * scale) + 1, int(bg.height * scale) + 1)
            bg = bg.resize(new_size, Image.BICUBIC)
            left = (bg.width - width) // 2
            top = (bg.height - height) // 2
            bg = bg.crop((left, top, left + width, top + height))
    else:
        bg = Image.new('RGBA', (width, height), bg_color + (255,))

    result = Image.alpha_composite(bg, text_img)
    return result.convert('RGB')