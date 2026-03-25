"""LRU cache for decoded row data to limit memory usage with large multimedia datasets."""

from collections import OrderedDict
from threading import Lock
from typing import Any, Optional


class DecodedRowCache:
    """LRU cache for decoded dataset row data, keyed by integer row index.

    This cache limits the number of decoded rows (e.g., decoded images, video frames)
    kept in memory at any given time. When the cache exceeds ``max_size``, the least
    recently used entries are evicted automatically.

    This is particularly useful when working with large datasets containing heavy
    multimedia features (images, video) where decoded data can quickly exhaust
    available RAM.

    Args:
        max_size (``int``):
            Maximum number of decoded rows to keep in cache.
            Must be a positive integer.

    Example::

        >>> cache = DecodedRowCache(max_size=100)
        >>> cache.put(0, {"image": "<PIL.Image>", "label": 1})
        >>> cache.get(0)
        {"image": "<PIL.Image>", "label": 1}
        >>> cache.get(999)  # cache miss
    """

    def __init__(self, max_size: int):
        if max_size <= 0:
            raise ValueError(f"max_size must be a positive integer, got {max_size}")
        self.max_size = max_size
        self._cache: OrderedDict = OrderedDict()
        self._lock = Lock()

    def get(self, key: int) -> Optional[Any]:
        """Return cached decoded data for row index, or ``None`` on cache miss.

        On a cache hit the entry is moved to the most-recently-used position.
        """
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        return None

    def put(self, key: int, value: Any) -> None:
        """Cache decoded data for a row index, evicting LRU entries if needed."""
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self._cache[key] = value
            else:
                self._cache[key] = value
                while len(self._cache) > self.max_size:
                    self._cache.popitem(last=False)

    def clear(self) -> None:
        """Remove all entries from the cache."""
        with self._lock:
            self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)

    def __contains__(self, key: int) -> bool:
        return key in self._cache

    def __repr__(self) -> str:
        return f"DecodedRowCache(max_size={self.max_size}, current_size={len(self._cache)})"
