"""Distribution-level speculative decoding primitives."""

from __future__ import annotations

import random
from collections.abc import Sequence


def _validate_distribution(probabilities: Sequence[float]) -> None:
    if not probabilities or any(value < 0 for value in probabilities):
        raise ValueError("probabilities must be non-empty and non-negative")
    if abs(sum(probabilities) - 1.0) > 1e-8:
        raise ValueError("probabilities must sum to one")


def _sample(probabilities: Sequence[float], rng: random.Random) -> int:
    draw = rng.random()
    cumulative = 0.0
    for index, probability in enumerate(probabilities):
        cumulative += probability
        if draw < cumulative:
            return index
    return len(probabilities) - 1


def verify_token(
    draft_token: int,
    draft_probabilities: Sequence[float],
    target_probabilities: Sequence[float],
    rng: random.Random,
) -> tuple[int, bool]:
    """Accept a draft token by min(1,p/q), otherwise sample residual mass."""
    _validate_distribution(draft_probabilities)
    _validate_distribution(target_probabilities)
    if len(draft_probabilities) != len(target_probabilities):
        raise ValueError("draft and target vocabularies must match")
    if not 0 <= draft_token < len(draft_probabilities) or draft_probabilities[draft_token] <= 0:
        raise ValueError("draft token must have positive draft probability")
    ratio = min(1.0, target_probabilities[draft_token] / draft_probabilities[draft_token])
    if rng.random() < ratio:
        return draft_token, True
    residual = [max(target - draft, 0.0) for target, draft in zip(target_probabilities, draft_probabilities)]
    total = sum(residual)
    if total <= 1e-12:
        return _sample(target_probabilities, rng), False
    return _sample([value / total for value in residual], rng), False


def verify_proposals(
    draft_tokens: Sequence[int],
    draft_distributions: Sequence[Sequence[float]],
    target_distributions: Sequence[Sequence[float]],
    seed: int = 0,
) -> dict[str, object]:
    """Verify proposals until the first rejection and return emitted tokens."""
    if not (len(draft_tokens) == len(draft_distributions) == len(target_distributions)):
        raise ValueError("one draft and target distribution is required per proposal")
    rng = random.Random(seed)
    emitted: list[int] = []
    accepted = 0
    for token, draft, target in zip(draft_tokens, draft_distributions, target_distributions):
        chosen, was_accepted = verify_token(token, draft, target, rng)
        emitted.append(chosen)
        if not was_accepted:
            break
        accepted += 1
    return {"tokens": emitted, "accepted_proposals": accepted, "verified_positions": len(emitted)}
