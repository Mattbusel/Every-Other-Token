"""Turn token confidence into a decision: which spans to verify, pass or fail.

The heatmap is for a person looking at one answer. ``uncertain_spans`` and
``check`` are for code that handles many answers: route the unsure ones to a
human or a retrieval step, or fail a CI job when a prompt change makes the
model less sure of itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence, Tuple

from ._parse import Token, parse
from ._render import DEFAULT_HIGH, DEFAULT_MID, Summary, summarize

__all__ = ["Check", "Span", "check", "uncertain_spans"]


@dataclass(frozen=True)
class Span:
    """A run of consecutive low-confidence tokens.

    ``start``/``end`` are character offsets into the answer text (the tokens
    joined together), so ``answer[span.start:span.end] == span.text``.
    """

    start: int
    end: int
    text: str
    min_confidence: float
    tokens: int


@dataclass(frozen=True)
class Check:
    """The result of :func:`check`. ``bool(check)`` is ``passed``."""

    passed: bool
    reasons: Tuple[str, ...]
    summary: Summary
    spans: Tuple[Span, ...] = field(default_factory=tuple)

    @property
    def low_fraction(self) -> Optional[float]:
        """Share of scored tokens below the amber threshold, or ``None``."""
        s = self.summary
        return None if not s.scored else s.low / s.scored

    def __bool__(self) -> bool:
        return self.passed


def _tokens(resp_or_tokens: Any, choice: int) -> List[Token]:
    if isinstance(resp_or_tokens, (list, tuple)) and resp_or_tokens and all(
        isinstance(t, Token) for t in resp_or_tokens
    ):
        return list(resp_or_tokens)
    return parse(resp_or_tokens, choice=choice)


def uncertain_spans(
    resp_or_tokens: Any,
    threshold: float = DEFAULT_MID,
    max_gap: int = 1,
    choice: int = 0,
) -> List[Span]:
    """Group tokens with confidence below ``threshold`` into text spans.

    ``max_gap`` confident tokens between two unsure ones still join them into
    one span (default 1, so " the" between two guesses does not split a
    claim). Tokens with no logprob never start a span. Spans are trimmed of
    surrounding whitespace and returned in answer order.
    """
    tokens = _tokens(resp_or_tokens, choice)
    offsets = []
    pos = 0
    for t in tokens:
        offsets.append(pos)
        pos += len(t.text)
    answer = "".join(t.text for t in tokens)

    spans: List[Span] = []
    run: List[int] = []
    gap = 0

    def close() -> None:
        if not run:
            return
        a, b = run[0], run[-1]
        start, end = offsets[a], offsets[b] + len(tokens[b].text)
        raw = answer[start:end]
        lead = len(raw) - len(raw.lstrip())
        trail = len(raw) - len(raw.rstrip())
        start, end = start + lead, end - trail
        if end > start:
            low = [tokens[i].confidence for i in run if tokens[i].confidence is not None]
            spans.append(Span(start, end, answer[start:end], min(low), len(run)))  # type: ignore[type-var]

    for i, t in enumerate(tokens):
        c = t.confidence
        if c is not None and c < threshold:
            if run and gap:
                run.extend(range(run[-1] + 1, i))
            run.append(i)
            gap = 0
        elif run:
            gap += 1
            if gap > max_gap:
                close()
                run, gap = [], 0
    close()
    return spans


def check(
    resp_or_tokens: Any,
    min_mean_confidence: Optional[float] = None,
    max_low_fraction: Optional[float] = None,
    min_token_confidence: Optional[float] = None,
    high: float = DEFAULT_HIGH,
    mid: float = DEFAULT_MID,
    choice: int = 0,
) -> Check:
    """Pass or fail an answer on its token confidence.

    Every limit is optional; an answer passes when it meets all the limits
    given. An answer with no logprobs fails any limit (there is nothing to
    measure), with a reason that says so.

    >>> result = check(resp, min_mean_confidence=0.8, max_low_fraction=0.05)  # doctest: +SKIP
    >>> if not result:
    ...     send_to_review(resp, result.reasons, result.spans)  # doctest: +SKIP
    """
    tokens = _tokens(resp_or_tokens, choice)
    s = summarize(tokens, high, mid)
    reasons: List[str] = []
    limits = [min_mean_confidence, max_low_fraction, min_token_confidence]
    if not s.scored:
        if any(x is not None for x in limits):
            reasons.append("no logprobs in the response: request logprobs=True to measure confidence")
    else:
        if min_mean_confidence is not None and s.mean_confidence < min_mean_confidence:  # type: ignore[operator]
            reasons.append(f"mean confidence {s.mean_confidence:.3f} < {min_mean_confidence:g}")
        frac = s.low / s.scored
        if max_low_fraction is not None and frac > max_low_fraction:
            reasons.append(f"low-confidence tokens {frac:.3f} > {max_low_fraction:g} ({s.low} of {s.scored})")
        if min_token_confidence is not None:
            worst = min(t.confidence for t in tokens if t.confidence is not None)  # type: ignore[type-var]
            if worst < min_token_confidence:
                reasons.append(f"least confident token {worst:.3f} < {min_token_confidence:g}")
    spans = tuple(uncertain_spans(tokens, threshold=mid))
    return Check(not reasons, tuple(reasons), s, spans)
