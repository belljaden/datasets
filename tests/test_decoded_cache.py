"""Tests for the DecodedRowCache and its integration with Dataset."""

import threading
from unittest.mock import patch

import pyarrow as pa
import pytest

from datasets import Dataset, Features, Value
from datasets.decoded_cache import DecodedRowCache


# ──────────────────────────────────────────────────────────────────────
# Unit tests for DecodedRowCache
# ──────────────────────────────────────────────────────────────────────


class TestDecodedRowCache:
    def test_init_positive_max_size(self):
        cache = DecodedRowCache(max_size=10)
        assert cache.max_size == 10
        assert len(cache) == 0

    def test_init_invalid_max_size(self):
        with pytest.raises(ValueError, match="max_size must be a positive integer"):
            DecodedRowCache(max_size=0)
        with pytest.raises(ValueError, match="max_size must be a positive integer"):
            DecodedRowCache(max_size=-1)

    def test_put_and_get(self):
        cache = DecodedRowCache(max_size=5)
        cache.put(0, {"text": "hello"})
        assert cache.get(0) == {"text": "hello"}
        assert len(cache) == 1

    def test_get_miss(self):
        cache = DecodedRowCache(max_size=5)
        assert cache.get(42) is None

    def test_lru_eviction(self):
        cache = DecodedRowCache(max_size=3)
        cache.put(0, {"v": 0})
        cache.put(1, {"v": 1})
        cache.put(2, {"v": 2})
        assert len(cache) == 3

        # Adding a 4th entry should evict key 0 (LRU)
        cache.put(3, {"v": 3})
        assert len(cache) == 3
        assert cache.get(0) is None
        assert cache.get(1) == {"v": 1}
        assert cache.get(3) == {"v": 3}

    def test_lru_access_order(self):
        cache = DecodedRowCache(max_size=3)
        cache.put(0, {"v": 0})
        cache.put(1, {"v": 1})
        cache.put(2, {"v": 2})

        # Access key 0 to make it recently used
        cache.get(0)

        # Adding key 3 should evict key 1 (now LRU), not key 0
        cache.put(3, {"v": 3})
        assert cache.get(0) == {"v": 0}
        assert cache.get(1) is None

    def test_put_update_existing(self):
        cache = DecodedRowCache(max_size=3)
        cache.put(0, {"v": "old"})
        cache.put(0, {"v": "new"})
        assert cache.get(0) == {"v": "new"}
        assert len(cache) == 1

    def test_clear(self):
        cache = DecodedRowCache(max_size=5)
        cache.put(0, {"v": 0})
        cache.put(1, {"v": 1})
        cache.clear()
        assert len(cache) == 0
        assert cache.get(0) is None

    def test_contains(self):
        cache = DecodedRowCache(max_size=5)
        cache.put(0, {"v": 0})
        assert 0 in cache
        assert 1 not in cache

    def test_repr(self):
        cache = DecodedRowCache(max_size=10)
        cache.put(0, {"v": 0})
        assert "max_size=10" in repr(cache)
        assert "current_size=1" in repr(cache)

    def test_thread_safety(self):
        cache = DecodedRowCache(max_size=100)
        errors = []

        def writer(start):
            try:
                for i in range(start, start + 50):
                    cache.put(i, {"v": i})
            except Exception as e:
                errors.append(e)

        def reader(start):
            try:
                for i in range(start, start + 50):
                    cache.get(i)
            except Exception as e:
                errors.append(e)

        threads = [
            threading.Thread(target=writer, args=(0,)),
            threading.Thread(target=writer, args=(50,)),
            threading.Thread(target=reader, args=(0,)),
            threading.Thread(target=reader, args=(50,)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert len(cache) <= 100


# ──────────────────────────────────────────────────────────────────────
# Integration tests with Dataset
# ──────────────────────────────────────────────────────────────────────


def _create_simple_dataset(n=20):
    return Dataset.from_dict(
        {"text": [f"row_{i}" for i in range(n)], "value": list(range(n))},
        features=Features({"text": Value("string"), "value": Value("int64")}),
    )


class TestDatasetDecodedCache:
    def test_set_decoded_cache_enables_cache(self):
        ds = _create_simple_dataset()
        assert ds._decoded_cache is None
        ds.set_decoded_cache(max_size=10)
        assert ds._decoded_cache is not None
        assert ds._decoded_cache.max_size == 10

    def test_set_decoded_cache_disable(self):
        ds = _create_simple_dataset()
        ds.set_decoded_cache(max_size=10)
        ds.set_decoded_cache(max_size=0)
        assert ds._decoded_cache is None

    def test_with_decoded_cache_returns_new_dataset(self):
        ds = _create_simple_dataset()
        ds2 = ds.with_decoded_cache(max_size=5)
        assert ds._decoded_cache is None
        assert ds2._decoded_cache is not None
        assert ds2._decoded_cache.max_size == 5

    def test_cache_hit_returns_same_result(self):
        ds = _create_simple_dataset()
        ds.set_decoded_cache(max_size=10)

        result1 = ds[0]
        result2 = ds[0]
        assert result1 == result2
        # The second access should return the cached object
        assert ds._decoded_cache.get(0) is not None

    def test_cache_evicts_lru(self):
        ds = _create_simple_dataset(n=20)
        ds.set_decoded_cache(max_size=5)

        # Access rows 0-9
        for i in range(10):
            ds[i]

        # Only last 5 should be in cache
        assert len(ds._decoded_cache) == 5
        assert ds._decoded_cache.get(0) is None
        assert ds._decoded_cache.get(9) is not None

    def test_cache_not_used_for_slice(self):
        ds = _create_simple_dataset()
        ds.set_decoded_cache(max_size=10)

        # Slice access should not populate cache
        ds[0:3]
        assert len(ds._decoded_cache) == 0

    def test_cache_not_used_for_string_key(self):
        ds = _create_simple_dataset()
        ds.set_decoded_cache(max_size=10)

        # Column access should not populate cache
        ds["text"]
        assert len(ds._decoded_cache) == 0

    def test_cache_cleared_on_set_format(self):
        ds = _create_simple_dataset()
        ds.set_decoded_cache(max_size=10)
        ds[0]  # populate cache
        assert len(ds._decoded_cache) == 1

        ds.set_format("numpy")
        assert len(ds._decoded_cache) == 0

    def test_cache_cleared_on_reset_format(self):
        ds = _create_simple_dataset()
        ds.set_decoded_cache(max_size=10)
        ds.set_format("numpy")
        ds[0]  # populate cache
        assert len(ds._decoded_cache) == 1

        ds.reset_format()
        assert len(ds._decoded_cache) == 0

    def test_getitems_uses_cache(self):
        ds = _create_simple_dataset()
        ds.set_decoded_cache(max_size=10)

        results = ds.__getitems__([0, 1, 2])
        assert len(results) == 3
        assert results[0]["text"] == "row_0"
        assert results[1]["text"] == "row_1"
        assert results[2]["text"] == "row_2"

        # All three should be cached
        assert ds._decoded_cache.get(0) is not None
        assert ds._decoded_cache.get(1) is not None
        assert ds._decoded_cache.get(2) is not None

    def test_getitems_cache_hit_avoids_recompute(self):
        ds = _create_simple_dataset()
        ds.set_decoded_cache(max_size=10)

        # Pre-populate cache
        ds[0]
        ds[1]

        # Count query_table calls to verify cache hits skip decoding
        call_count = [0]

        from datasets.formatting import query_table as original_query_table

        def counting_query_table(*args, **kwargs):
            call_count[0] += 1
            return original_query_table(*args, **kwargs)

        # Access [0, 1, 2] — 0 and 1 are cached, only 2 should trigger query_table
        with patch("datasets.arrow_dataset.query_table", counting_query_table):
            results = ds.__getitems__([0, 1, 2])

        assert len(results) == 3
        # Only key 2 should have caused a query_table call
        assert call_count[0] == 1

    def test_select_does_not_share_cache(self):
        ds = _create_simple_dataset()
        ds.set_decoded_cache(max_size=10)
        ds[0]

        ds2 = ds.select(range(5))
        # New dataset from select should not have the old cache entries
        assert ds2._decoded_cache is None or len(ds2._decoded_cache) == 0


class TestLoadDatasetDecodedCache:
    def test_load_from_disk_no_cache_by_default(self, tmp_path):
        ds = _create_simple_dataset()
        ds.save_to_disk(str(tmp_path / "test_ds"))

        from datasets import load_from_disk

        loaded = load_from_disk(str(tmp_path / "test_ds"))
        assert loaded._decoded_cache is None

    def test_config_env_var(self):
        from datasets import config

        assert hasattr(config, "DECODED_CACHE_MAX_SIZE")
        assert hasattr(config, "DEFAULT_DECODED_CACHE_MAX_SIZE")
        assert config.DEFAULT_DECODED_CACHE_MAX_SIZE == 0
