"""验证持久化向量缓存：中断续跑零重复付费、模型身份隔离、预算熔断与 float32 往返精度。"""

from pathlib import Path

import pytest

from app.providers.embedding_cache import (
    CachedEmbeddingProvider,
    EmbeddingBudgetExceededError,
    PersistentEmbeddingCache,
)
from app.providers.embeddings import EmbeddingProfile


DIMS = 8


class CountingProvider:
    """记录每次真实付费调用的文本；可在第 N 批时模拟进程被强杀。"""

    def __init__(self, model: str = "text-embedding-v4", *, crash_on_batch: int | None = None) -> None:
        self._profile = EmbeddingProfile("https://emb.example.test/v1", model, DIMS)
        self.calls: list[list[str]] = []
        self._crash_on_batch = crash_on_batch

    @property
    def profile(self) -> EmbeddingProfile:
        return self._profile

    def embed_texts(self, texts):
        if self._crash_on_batch is not None and len(self.calls) + 1 == self._crash_on_batch:
            raise KeyboardInterrupt("模拟服务器重启强杀进程")
        self.calls.append(list(texts))
        return [[float(len(t)) + 0.5, 1.0] + [0.25] * (DIMS - 2) for t in texts]


def test_second_run_hits_disk_cache_with_zero_paid_calls(tmp_path: Path) -> None:
    texts = [f"制度条款第{i}段" for i in range(25)]
    db = tmp_path / "emb.sqlite3"

    first = CachedEmbeddingProvider(CountingProvider(), PersistentEmbeddingCache(db), batch_size=10)
    vectors_first = first.embed_texts(texts)
    assert first.paid_texts == 25

    # 模拟新进程：全新的 provider 与缓存连接
    inner = CountingProvider()
    second = CachedEmbeddingProvider(inner, PersistentEmbeddingCache(db), batch_size=10)
    vectors_second = second.embed_texts(texts)
    assert inner.calls == []
    assert second.paid_texts == 0 and second.cache_hits == 25
    for got, expected in zip(vectors_second, vectors_first, strict=True):
        assert got == pytest.approx(expected)


def test_interrupted_run_keeps_completed_batches_and_resumes_only_remainder(tmp_path: Path) -> None:
    texts = [f"块{i}" for i in range(30)]
    db = tmp_path / "emb.sqlite3"

    crashing = CachedEmbeddingProvider(
        CountingProvider(crash_on_batch=3), PersistentEmbeddingCache(db), batch_size=10
    )
    with pytest.raises(KeyboardInterrupt):
        crashing.embed_texts(texts)

    # 前两批（20 条）已落盘，续跑只为剩余 10 条付费
    resumed_inner = CountingProvider()
    resumed = CachedEmbeddingProvider(resumed_inner, PersistentEmbeddingCache(db), batch_size=10)
    resumed.embed_texts(texts)
    assert [len(batch) for batch in resumed_inner.calls] == [10]
    assert resumed_inner.calls[0] == texts[20:]


def test_model_identity_isolation_prevents_cross_model_reuse(tmp_path: Path) -> None:
    db = tmp_path / "emb.sqlite3"
    CachedEmbeddingProvider(CountingProvider("model-a"), PersistentEmbeddingCache(db)).embed_texts(["同一句话"])

    other = CountingProvider("model-b")
    CachedEmbeddingProvider(other, PersistentEmbeddingCache(db)).embed_texts(["同一句话"])
    assert other.calls == [["同一句话"]]


def test_budget_fuse_counts_only_uncached_texts(tmp_path: Path) -> None:
    db = tmp_path / "emb.sqlite3"
    CachedEmbeddingProvider(CountingProvider(), PersistentEmbeddingCache(db)).embed_texts(["a", "b", "c"])

    guarded = CachedEmbeddingProvider(CountingProvider(), PersistentEmbeddingCache(db), max_new_texts=2)
    guarded.embed_texts(["a", "b", "c", "d", "e"])  # 仅 d、e 需付费，恰好等于上限
    with pytest.raises(EmbeddingBudgetExceededError):
        guarded.embed_texts(["f"])
