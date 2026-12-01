"""CMUdict-based rhyme scoring for Shakespearean sonnets.

Expected Shakespearean scheme: ABAB CDCD EFEF GG.
The first three lines are supplied as the prompt, so the trainable reward
excludes the fixed A pair (line 1, line 3) and scores six pairs:
B=(2,4), C=(5,7), D=(6,8), E=(9,11), F=(10,12), G=(13,14).
All line numbers in the public API are 1-based.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from statistics import mean

TRAINABLE_PAIRS = (
    ("B", 2, 4),
    ("C", 5, 7),
    ("D", 6, 8),
    ("E", 9, 11),
    ("F", 10, 12),
    ("G", 13, 14),
)
FIXED_PROMPT_PAIR = ("A", 1, 3)
ALL_PAIRS = (FIXED_PROMPT_PAIR,) + TRAINABLE_PAIRS
_WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")


@lru_cache(maxsize=1)
def _cmu_dictionary():
    try:
        import cmudict
    except ImportError as exc:
        raise RuntimeError(
            "The rhyme scorer requires cmudict. Install it with: pip install cmudict"
        ) from exc
    return cmudict.dict()


def normalize_end_word(line):
    """Return the final alphabetic token in a line, or None."""
    words = _WORD_RE.findall(line or "")
    if not words:
        return None
    return words[-1].lower().replace("’", "'").strip("'")


def _lookup_pronunciations(word):
    dictionary = _cmu_dictionary()
    word = (word or "").lower().replace("’", "'")
    candidates = [word]
    no_apostrophe = word.replace("'", "")
    if no_apostrophe not in candidates:
        candidates.append(no_apostrophe)
    found = []
    for candidate in candidates:
        found.extend(dictionary.get(candidate, []))
    return found


def _strip_stress(phone):
    return phone[:-1] if phone and phone[-1].isdigit() else phone


@lru_cache(maxsize=100000)
def _rhyme_parts(word):
    """Return possible CMU rhyme tails, beginning at the last stressed vowel."""
    outputs = set()
    for pronunciation in _lookup_pronunciations(word):
        vowel_positions = [
            i for i, phone in enumerate(pronunciation)
            if phone and phone[-1].isdigit()
        ]
        if not vowel_positions:
            continue
        # A rhyme tail begins at the last primary/secondary stressed vowel,
        # not necessarily the final (possibly unstressed) syllable.
        stressed_positions = [
            i for i in vowel_positions if pronunciation[i][-1] in "12"
        ]
        rhyme_start = stressed_positions[-1] if stressed_positions else vowel_positions[-1]
        tail = tuple(pronunciation[rhyme_start:])
        if tail:
            outputs.add(tail)
    return tuple(outputs)


def _levenshtein(a, b):
    """Small sequence edit distance; sequences are short phoneme codas."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (x != y),
            ))
        previous = current
    return previous[-1]


def _coda_similarity(a, b):
    denominator = max(len(a), len(b))
    if denominator == 0:
        return 0.0
    return 1.0 - _levenshtein(a, b) / denominator


def rhyme_pair_score(word_a, word_b):
    """Return (graded_score, exact_rhyme, dictionary_covered).

    Exact phonetic rhymes score 1.0. Slant rhymes receive a smaller score:
    same stressed vowel + similar coda: 0.25..0.75; different vowel but
    similar coda: 0..0.25. Repeating the identical end word is not accepted
    as a rhyme. OOV pairs score zero and are exposed through coverage metrics.
    """
    if not word_a or not word_b:
        return 0.0, False, False
    a = word_a.lower().replace("’", "'").strip("'")
    b = word_b.lower().replace("’", "'").strip("'")
    parts_a = _rhyme_parts(a)
    parts_b = _rhyme_parts(b)
    covered = bool(parts_a and parts_b)
    if not covered:
        return 0.0, False, False
    if a == b:
        return 0.0, False, True

    best = 0.0
    for pa in parts_a:
        for pb in parts_b:
            if pa == pb:
                return 1.0, True, True
            vowel_a = _strip_stress(pa[0])
            vowel_b = _strip_stress(pb[0])
            coda_sim = _coda_similarity(pa[1:], pb[1:])
            if vowel_a == vowel_b:
                score = 0.25 + 0.50 * coda_sim
            else:
                score = 0.25 * coda_sim
            best = max(best, score)
    return min(float(best), 0.95), False, True


def _nonempty_lines(poem):
    return [line.strip() for line in (poem or "").splitlines() if line.strip()]


def score_sonnet_rhyme(poem, include_prompt_pair=False):
    """Score the sonnet's rhyme scheme.

    Reward mode (include_prompt_pair=False) scores only six pairs that can be
    affected by generation after the first three prompt lines. Missing lines
    and OOV word pairs score zero. No exact-14-line reward is used.
    """
    lines = _nonempty_lines(poem)
    pairs = ALL_PAIRS if include_prompt_pair else TRAINABLE_PAIRS
    pair_scores = {}
    pair_exact = {}
    pair_covered = {}
    end_words = {}

    for label, line_a, line_b in pairs:
        word_a = normalize_end_word(lines[line_a - 1]) if len(lines) >= line_a else None
        word_b = normalize_end_word(lines[line_b - 1]) if len(lines) >= line_b else None
        score, exact, covered = rhyme_pair_score(word_a, word_b)
        pair_scores[label] = score
        pair_exact[label] = int(exact)
        pair_covered[label] = int(covered)
        end_words[label] = [word_a, word_b]

    denominator = len(pairs)
    exact_count = sum(pair_exact.values())
    covered_count = sum(pair_covered.values())
    near_count = sum(0.0 < s < 1.0 for s in pair_scores.values())
    selected_end_words = [
        normalize_end_word(lines[i]) for i in range(3, min(len(lines), 14))
    ]
    selected_end_words = [w for w in selected_end_words if w]
    unique_endword_rate = (
        len(set(selected_end_words)) / len(selected_end_words)
        if selected_end_words else 0.0
    )

    return {
        "rhyme_score": sum(pair_scores.values()) / denominator,
        "rhyme_exact_pair_rate": exact_count / denominator,
        "rhyme_perfect_scheme_rate": float(exact_count == denominator),
        "rhyme_pair_coverage": covered_count / denominator,
        "rhyme_near_pair_rate": near_count / denominator,
        "rhyme_unique_endword_rate": unique_endword_rate,
        "rhyme_pair_scores": pair_scores,
        "rhyme_pair_exact": pair_exact,
        "rhyme_pair_covered": pair_covered,
        "rhyme_end_words": end_words,
        "line_count": len(lines),
    }


def aggregate_rhyme_metrics(poems, include_prompt_pair=False, prefix=""):
    if not poems:
        raise ValueError("Cannot aggregate rhyme metrics for an empty poem list")
    results = [score_sonnet_rhyme(p, include_prompt_pair) for p in poems]
    pair_labels = [x[0] for x in (ALL_PAIRS if include_prompt_pair else TRAINABLE_PAIRS)]
    output = {
        "rhyme_score": mean(x["rhyme_score"] for x in results),
        "rhyme_exact_pair_rate": mean(x["rhyme_exact_pair_rate"] for x in results),
        "rhyme_perfect_scheme_rate": mean(x["rhyme_perfect_scheme_rate"] for x in results),
        "rhyme_pair_coverage": mean(x["rhyme_pair_coverage"] for x in results),
        "rhyme_near_pair_rate": mean(x["rhyme_near_pair_rate"] for x in results),
        "rhyme_unique_endword_rate": mean(x["rhyme_unique_endword_rate"] for x in results),
        "mean_lines": mean(x["line_count"] for x in results),
        "14_line_rate": mean(x["line_count"] == 14 for x in results),
        "perfect_rhyme_count": sum(x["rhyme_perfect_scheme_rate"] for x in results),
        "poem_count": len(results),
    }
    for label in pair_labels:
        output["rhyme_pair_{}_score".format(label)] = mean(
            x["rhyme_pair_scores"][label] for x in results
        )
        output["rhyme_pair_{}_exact_rate".format(label)] = mean(
            x["rhyme_pair_exact"][label] for x in results
        )
    if prefix:
        return {prefix + key: value for key, value in output.items()}
    return output


def audit_sonnet_file(path):
    """Audit a numbered sonnet text file using the same split convention as Dataset."""
    text = Path(path).read_text(encoding="utf-8")
    sonnets = re.split(r"\n\s*\d+\s*\n", text)[1:]
    if not sonnets:
        raise ValueError("No numbered sonnets found in {}".format(path))
    poems = [s.strip() for s in sonnets]
    trainable = aggregate_rhyme_metrics(poems, include_prompt_pair=False)
    full = aggregate_rhyme_metrics(poems, include_prompt_pair=True)
    line_counts = {}
    for poem in poems:
        n = len(_nonempty_lines(poem))
        line_counts[str(n)] = line_counts.get(str(n), 0) + 1
    return {
        "path": str(path),
        "sonnet_count": len(poems),
        "line_count_distribution": line_counts,
        "trainable_six_pair_metrics": trainable,
        "full_seven_pair_metrics": full,
        "scheme": "ABAB CDCD EFEF GG",
        "reward_pairs": ["B:2-4", "C:5-7", "D:6-8", "E:9-11", "F:10-12", "G:13-14"],
        "fixed_prompt_pair_excluded_from_reward": "A:1-3",
    }
