"""A bounded schema-derived grammar for token-level JSON filtering."""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable, Mapping, Sequence


class FiniteJSONGrammar:
    """Filter candidate tokens to prefixes of enumerated valid JSON objects.

    This intentionally supports finite scalar choices instead of pretending to
    compile arbitrary JSON Schema or context-free grammars.
    """

    def __init__(self, fields: Mapping[str, Sequence[object]], max_outputs: int = 4096):
        if not fields or any(not choices for choices in fields.values()):
            raise ValueError("provide at least one field and one choice per field")
        keys = list(fields)
        count = 1
        for choices in fields.values():
            count *= len(choices)
        if count > max_outputs:
            raise ValueError("schema expands beyond max_outputs")
        self.outputs = frozenset(
            json.dumps(dict(zip(keys, values)), separators=(",", ":"), ensure_ascii=False)
            for values in itertools.product(*(fields[key] for key in keys))
        )

    def allowed_tokens(self, prefix: str, candidates: Iterable[str]) -> list[str]:
        """Return candidate tokens that preserve at least one valid completion."""
        return [
            token for token in candidates
            if token and any(output.startswith(prefix + token) for output in self.outputs)
        ]

    def is_complete(self, text: str) -> bool:
        return text in self.outputs

    def decode(self, candidate_tokens: Sequence[str]) -> str:
        """Build one allowed output by repeatedly taking the first valid token."""
        prefix = ""
        while not self.is_complete(prefix):
            allowed = self.allowed_tokens(prefix, candidate_tokens)
            if not allowed:
                raise ValueError(f"candidate token set cannot complete the grammar at {prefix!r}")
            prefix += allowed[0]
        return prefix
