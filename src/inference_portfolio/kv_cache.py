"""A small tiered block store with LRU promotion and disk spill."""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path


class TieredBlockStore:
    """Keep recent blocks in fast/host memory and spill older blocks to disk."""

    def __init__(self, fast_blocks: int, host_bytes: int, disk_dir: str | Path):
        if fast_blocks < 0 or host_bytes < 0:
            raise ValueError("tier capacities cannot be negative")
        self.fast_blocks = fast_blocks
        self.host_bytes = host_bytes
        self.disk_dir = Path(disk_dir)
        self.disk_dir.mkdir(parents=True, exist_ok=True)
        self.fast: OrderedDict[str, bytes] = OrderedDict()
        self.host: OrderedDict[str, bytes] = OrderedDict()
        self.disk: dict[str, Path] = {}

    @property
    def host_size(self) -> int:
        return sum(map(len, self.host.values()))

    def put(self, key: str, value: bytes) -> None:
        if not key or not isinstance(value, bytes):
            raise ValueError("key must be non-empty and value must be bytes")
        self.delete(key)
        if self.fast_blocks:
            self.fast[key] = value
            self._rebalance_fast()
        elif self.host_bytes:
            self.host[key] = value
            self._rebalance_host()
        else:
            self._spill(key, value)

    def get(self, key: str) -> bytes | None:
        if key in self.fast:
            self.fast.move_to_end(key)
            return self.fast[key]
        if key in self.host:
            value = self.host.pop(key)
            if self.fast_blocks:
                self.fast[key] = value
                self._rebalance_fast()
            else:
                self.host[key] = value
                self.host.move_to_end(key)
            return value
        path = self.disk.get(key)
        if path is None or not path.exists():
            return None
        value = path.read_bytes()
        if self.fast_blocks:
            self.fast[key] = value
            self._rebalance_fast()
        elif self.host_bytes:
            self.host[key] = value
            self._rebalance_host()
        return value

    def delete(self, key: str) -> None:
        self.fast.pop(key, None)
        self.host.pop(key, None)
        path = self.disk.pop(key, None)
        if path is not None:
            path.unlink(missing_ok=True)

    def tier_of(self, key: str) -> str | None:
        if key in self.fast:
            return "fast"
        if key in self.host:
            return "host"
        if key in self.disk and self.disk[key].exists():
            return "disk"
        return None

    def _rebalance_fast(self) -> None:
        while len(self.fast) > self.fast_blocks:
            key, value = self.fast.popitem(last=False)
            if self.host_bytes:
                self.host[key] = value
                self._rebalance_host()
            else:
                self._spill(key, value)

    def _rebalance_host(self) -> None:
        while self.host and self.host_size > self.host_bytes:
            key, value = self.host.popitem(last=False)
            self._spill(key, value)

    def _spill(self, key: str, value: bytes) -> None:
        name = hashlib.sha256(key.encode("utf-8")).hexdigest() + ".block"
        target = self.disk_dir / name
        temporary = target.with_suffix(".tmp")
        temporary.write_bytes(value)
        os.replace(temporary, target)
        self.disk[key] = target


class PromptPrefixCache:
    """Bounded local cache keyed by tenant and immutable prompt prefix inputs."""

    def __init__(self, max_entries: int = 1024):
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.max_entries = max_entries
        self.entries: OrderedDict[str, bytes] = OrderedDict()

    @staticmethod
    def key(tenant: str, model: str, system_prompt: str, tool_schema: object) -> str:
        if not tenant or not model:
            raise ValueError("tenant and model must be non-empty")
        serialized = json.dumps(
            [tenant, model, system_prompt, tool_schema],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get(self, key: str) -> bytes | None:
        value = self.entries.get(key)
        if value is not None:
            self.entries.move_to_end(key)
        return value

    def put(self, key: str, value: bytes) -> None:
        if not key or not isinstance(value, bytes):
            raise ValueError("key must be non-empty and value must be bytes")
        self.entries[key] = value
        self.entries.move_to_end(key)
        while len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)
