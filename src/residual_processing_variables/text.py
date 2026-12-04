from __future__ import annotations

import re
from collections import Counter

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]*|[一-龥ぁ-んァ-ヶー]+")
SENTENCE_RE = re.compile(r"(?<=[。！？.!?])\s+|\n+")
JAPANESE_RE = re.compile(r"^[一-龥ぁ-んァ-ヶー]+$")

# Lightweight segmentation for environments where a Japanese morphological
# analyzer is not installed. It is intentionally conservative and replaceable.
JP_BOUNDARY_RE = re.compile(
    r"(?:について|によって|による|として|けれども|しかし|ため|こと|もの|など|"
    r"から|まで|より|では|でも|には|へは|とは|って|は|が|を|に|で|と|の|も|へ|や|か)"
)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def tokenize(text: str) -> list[str]:
    """Return lightweight bilingual semantic units.

    English-like text is tokenized by words. Japanese spans are split around
    common particles so phrases such as ``少数派の視点`` become ``少数派`` and
    ``視点`` instead of one entire sentence-sized token.
    """

    units: list[str] = []
    for raw in TOKEN_RE.findall(normalize_text(text)):
        token = raw.lower()
        if JAPANESE_RE.fullmatch(token):
            parts = [part for part in JP_BOUNDARY_RE.split(token) if len(part) >= 2]
            units.extend(parts)
        else:
            units.append(token)
    return units


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]


def lexical_diversity(text: str) -> float:
    tokens = tokenize(text)
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def top_tokens(text: str, n: int = 8) -> list[str]:
    counts = Counter(tokenize(text))
    return [token for token, _ in counts.most_common(n)]
