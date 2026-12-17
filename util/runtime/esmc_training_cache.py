"""Exact observed-sequence disk cache; keep the original single-sequence ESMC forward."""

# Locate the project after moving the checkout.
import sys as _pgd_sys
from pathlib import Path as _PgdPath
_pgd_base = next(p for p in _PgdPath(__file__).resolve().parents if (p / 'util' / '_project_layout.py').is_file())
_pgd_sys.path.insert(0, str(_pgd_base))
from util._project_layout import ROOT as _PGD_ROOT, script_path as _pgd_script_path
import hashlib
import json
import sqlite3
import shutil
import time
import zlib
from pathlib import Path

import numpy as np
from esmc_feature_client import ESMCFeatureClient, DEFAULT_WEIGHTS


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class ExactTrainingCache:
    def __init__(self, path, max_cache=8192):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=60)
        self.db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS embeddings (sequence TEXT PRIMARY KEY,n INTEGER NOT NULL,data BLOB NOT NULL)')
        base = _PGD_ROOT
        metadata = dict(weights_sha256=sha(DEFAULT_WEIGHTS),
                        worker_sha256=sha(_pgd_script_path('esmc_feature_server.py')),
                        client_sha256=sha(_pgd_script_path('esmc_feature_client.py')),
                        slice='1:L+1', width=1152,
                        forward='original single-sequence BF16 forward; float16 pipe',
                        storage='lossless zlib of original float16 pipe values')
        found = self.db.execute("SELECT value FROM metadata WHERE key='configuration'").fetchone()
        if found and json.loads(found[0]) != metadata:
            self.db.close()
            raise RuntimeError('Cache provenance mismatch; select a new cache file')
        if not found:
            self.db.execute('INSERT INTO metadata VALUES (?,?)', ('configuration', json.dumps(metadata, sort_keys=True)))
            self.db.commit()
        self.client = ESMCFeatureClient(max_cache=max_cache)
        self.memory_hits = self.disk_hits = self.computed = 0
        self.lookup_seconds = 0.0
        self.path = str(path.resolve())
        self.stored_bytes = self.db.execute('SELECT COALESCE(SUM(length(data)),0) FROM embeddings').fetchone()[0]
        self.max_stored_bytes = 4 * 1024 ** 3

    def __call__(self, sequence):
        started = time.perf_counter()
        cache = self.client.cache
        if sequence in cache:
            self.memory_hits += 1
            cache.move_to_end(sequence)
            value = cache[sequence]
        else:
            row = self.db.execute('SELECT n,data FROM embeddings WHERE sequence=?', (sequence,)).fetchone()
            if row:
                n, data = row
                if n != len(sequence):
                    raise ValueError('Invalid cached sequence length')
                value = np.frombuffer(zlib.decompress(data), dtype=np.float16).reshape(n, 1152).astype(np.float32)
                if not np.isfinite(value).all():
                    raise ValueError('Nonfinite cached features')
                self.disk_hits += 1
            else:
                # Deliberately keep request size one: do not change padding or batching numerics.
                value = self.client(sequence)
                blob = zlib.compress(value.astype(np.float16).tobytes(), level=1)
                if (self.stored_bytes + len(blob) <= self.max_stored_bytes
                        and shutil.disk_usage(Path(self.path).parent).free > 2 * 1024 ** 3):
                    result = self.db.execute('INSERT OR IGNORE INTO embeddings VALUES (?,?,?)', (sequence, len(sequence), blob))
                    if result.rowcount:
                        self.stored_bytes += len(blob)
                self.computed += 1
                if self.computed % 64 == 0:
                    self.db.commit()
            cache[sequence] = value
            cache.move_to_end(sequence)
            while len(cache) > self.client.max_cache:
                cache.popitem(last=False)
        self.lookup_seconds += time.perf_counter() - started
        return value

    def flush(self):
        if self.db is not None:
            self.db.commit()

    def statistics(self):
        total = self.memory_hits + self.disk_hits + self.computed
        return dict(memory_hits=self.memory_hits, disk_hits=self.disk_hits,
                    new_embeddings=self.computed,
                    hit_fraction=(self.memory_hits + self.disk_hits) / total if total else 0,
                    feature_lookup_seconds=self.lookup_seconds, cache_path=self.path,
                    disk_payload_bytes=self.stored_bytes, disk_payload_limit=self.max_stored_bytes,
                    **self.client.statistics())

    def close(self):
        self.client.close()
        if self.db is not None:
            self.db.commit()
            self.db.close()
            self.db = None
