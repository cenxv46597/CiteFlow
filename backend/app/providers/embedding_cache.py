"""按内容寻址的持久化向量缓存：同一模型身份下相同文本只付费计算一次，进程中断后可续跑。

缓存键 = sha256(provider | model | dimensions | text)。
- 模型、接口或维度任一变化都会得到不同的键，不会把旧向量误用到新向量空间；
- 每个外部批次返回后立即提交，进程被强杀最多丢失正在进行的那一批；
- 向量以 float32 小端字节存储（与 pgvector 精度一致），读出后再经 validate_embeddings 复核。
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence
import hashlib
from pathlib import Path
import sqlite3
import sys
from threading import Lock

from app.providers.embeddings import EmbeddingError, EmbeddingProfile, EmbeddingProvider, validate_embeddings


_SCHEMA = """
CREATE TABLE IF NOT EXISTS embedding_cache (
    cache_key   TEXT PRIMARY KEY,
    provider    TEXT NOT NULL,
    model       TEXT NOT NULL,
    dimensions  INTEGER NOT NULL,
    vector      BLOB NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
)
"""


class EmbeddingBudgetExceededError(EmbeddingError):
    """本次运行需要付费计算的新文本数超过显式预算上限。"""


def cache_key(profile: EmbeddingProfile, text: str) -> str:
    material = "\x1f".join((profile.provider, profile.model, str(profile.dimensions), text))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _encode(vector: Sequence[float]) -> bytes:
    packed = array("f", vector)
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes()


def _decode(blob: bytes, dimensions: int) -> list[float]:
    packed = array("f")
    packed.frombytes(blob)
    if sys.byteorder != "little":
        packed.byteswap()
    if len(packed) != dimensions:
        raise EmbeddingError("缓存向量维度与模型身份不一致")
    return packed.tolist()


class PersistentEmbeddingCache:
    """SQLite 单文件缓存；线程安全，适合本机评测与离线批处理。"""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        self._lock = Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute(_SCHEMA)

    def get_many(self, profile: EmbeddingProfile, texts: Sequence[str]) -> dict[str, list[float]]:
        keys = {cache_key(profile, text): text for text in dict.fromkeys(texts)}
        found: dict[str, list[float]] = {}
        key_list = list(keys)
        with self._lock:
            for start in range(0, len(key_list), 500):
                batch = key_list[start:start + 500]
                placeholders = ",".join("?" * len(batch))
                rows = self._conn.execute(
                    f"SELECT cache_key, vector FROM embedding_cache WHERE cache_key IN ({placeholders})",
                    batch,
                ).fetchall()
                for key, blob in rows:
                    found[keys[key]] = _decode(blob, profile.dimensions)
        return found

    def put_many(self, profile: EmbeddingProfile, items: Sequence[tuple[str, Sequence[float]]]) -> None:
        rows = [
            (cache_key(profile, text), profile.provider, profile.model, profile.dimensions, _encode(vector))
            for text, vector in items
        ]
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO embedding_cache "
                    "(cache_key, provider, model, dimensions, vector) VALUES (?, ?, ?, ?, ?)",
                    rows,
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def count(self, profile: EmbeddingProfile | None = None) -> int:
        with self._lock:
            if profile is None:
                return self._conn.execute("SELECT count(*) FROM embedding_cache").fetchone()[0]
            return self._conn.execute(
                "SELECT count(*) FROM embedding_cache WHERE provider=? AND model=? AND dimensions=?",
                (profile.provider, profile.model, profile.dimensions),
            ).fetchone()[0]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class CachedEmbeddingProvider:
    """包装任意 EmbeddingProvider：先查持久缓存，仅对未命中文本按批付费调用，并逐批落盘。"""

    def __init__(
        self,
        inner: EmbeddingProvider,
        cache: PersistentEmbeddingCache,
        *,
        batch_size: int = 10,
        max_new_texts: int | None = None,
    ) -> None:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("批大小必须为正整数")
        if max_new_texts is not None and (type(max_new_texts) is not int or max_new_texts < 0):
            raise ValueError("预算上限必须为非负整数")
        self._inner = inner
        self._cache = cache
        self._batch_size = batch_size
        self._max_new_texts = max_new_texts
        self._lock = Lock()
        self.cache_hits = 0
        self.paid_texts = 0

    @property
    def profile(self) -> EmbeddingProfile:
        return self._inner.profile

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        texts_list = list(texts)
        profile = self.profile
        resolved = self._cache.get_many(profile, texts_list)
        missing = [text for text in dict.fromkeys(texts_list) if text not in resolved]

        with self._lock:
            if self._max_new_texts is not None and self.paid_texts + len(missing) > self._max_new_texts:
                raise EmbeddingBudgetExceededError(
                    f"新增付费向量 {self.paid_texts + len(missing)} 条将超过本次上限 {self._max_new_texts}"
                )
            self.cache_hits += len(texts_list) - sum(1 for text in texts_list if text in missing)

        for start in range(0, len(missing), self._batch_size):
            batch = missing[start:start + self._batch_size]
            vectors = validate_embeddings(
                self._inner.embed_texts(batch), expected_count=len(batch), dimensions=profile.dimensions
            )
            # 每批成功即提交：被强杀时已付费的批次不会丢失
            self._cache.put_many(profile, list(zip(batch, vectors, strict=True)))
            with self._lock:
                self.paid_texts += len(batch)
            resolved.update(zip(batch, vectors, strict=True))

        return validate_embeddings(
            [resolved[text] for text in texts_list], expected_count=len(texts_list), dimensions=profile.dimensions
        )
