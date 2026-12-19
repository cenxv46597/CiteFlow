"""验证 SSE TraceEvent 流式推送、首 Token 响应耗时（TTFT）测量、引文流尾拦截与 MCP 工具受控 Fallback 降级。"""

import json
from time import sleep
from uuid import UUID, uuid4

import httpx
from pydantic import BaseModel, SecretStr
import pytest

from app.agents.contracts import FinishAction, ToolAction, ToolContext, ToolExecutionError, ToolOutput
from app.agents.fallback import FallbackSearchTool
from app.agents.tools import SearchArguments
from app.knowledge.retrieval import SearchHit, SearchResult
from app.observability.runtime_trace import ReplayTraceBundle
from app.observability.streaming_pipeline import stream_agent_run_events, stream_answer_events
from app.providers.compatible_generation import OpenAICompatibleGenerationProvider
from app.providers.embeddings import EmbeddingProfile
from app.providers.generation import GeneratedAnswer, GeneratedCitation


DOC_ID = UUID("00000000-0000-0000-0000-000000000501")
CHUNK_ID = UUID("00000000-0000-0000-0000-000000000502")
WS_ID = UUID("00000000-0000-0000-0000-000000000503")
KB_ID = UUID("00000000-0000-0000-0000-000000000504")


def _parse_sse_frames(frames: list[str]) -> list[dict]:
    parsed = []
    for raw in "".join(frames).strip().split("\n\n"):
        if not raw.strip():
            continue
        for line in raw.splitlines():
            if line.startswith("data: "):
                parsed.append(json.loads(line[6:]))
    return parsed


def test_openai_compatible_sse_streaming_measures_ttft_and_yields_deltas() -> None:
    sse_payload = (
        'data: {"id":"1","model":"deepseek-flash","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n'
        'data: {"id":"1","model":"deepseek-flash","choices":[{"index":0,"delta":{"content":"{\\"answer\\":\\"一线城市住宿"},"finish_reason":null}]}\n\n'
        'data: {"id":"1","model":"deepseek-flash","choices":[{"index":0,"delta":{"content":"上限为每晚 650 元。\\",\\"abstained\\":false,"},"finish_reason":null}]}\n\n'
        'data: {"id":"1","model":"deepseek-flash","choices":[{"index":0,"delta":{"content":"\\"citations\\":[{\\"source_id\\":1,\\"quote\\":\\"住宿上限为每晚 650 元\\"}]}"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        sleep(0.01)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
            content=sse_payload.encode("utf-8"),
        )

    from app.providers.generation import GenerationSource

    with httpx.Client(transport=httpx.MockTransport(handler)) as http_client:
        provider = OpenAICompatibleGenerationProvider(
            "https://api.deepseek.com",
            SecretStr("test-secret-key"),
            "deepseek-flash",
            client=http_client,
        )
        deltas: list[str] = []
        final_draft = None
        ttft_ms = None
        for kind, val in provider.iter_answer_stream(
            "一线城市住宿标准是多少？",
            (GenerationSource(source_id=1, content="北上广深普通员工住宿上限为每晚 650 元。"),),
        ):
            if kind == "delta":
                deltas.append(str(val))
            elif kind == "draft":
                final_draft, ttft_ms = val  # type: ignore[misc]

    assert len(deltas) == 3
    assert final_draft is not None and not final_draft.abstained
    assert "650 元" in final_draft.answer
    assert ttft_ms is not None and ttft_ms > 0.0


def test_stream_answer_events_emits_lifecycle_latency_and_sealed_replay_bundle(monkeypatch) -> None:
    content = "第三章 住宿报销标准：北上广深普通员工住宿上限为每晚 650 元，须附增值税专用发票。"
    hit = SearchHit(
        chunk_id=CHUNK_ID,
        document_id=DOC_ID,
        document_name="差旅制度-2026.md",
        chunk_index=3,
        content=content,
        start_char=120,
        end_char=120 + len(content),
        distance=0.09,
        section_path="差旅管理制度 > 第三章 住宿报销标准",
    )

    def fake_search(_session, emb, *_args, **_kwargs):
        emb.embed_texts(["一线城市住宿标准？"])
        return SearchResult(
            metric="reciprocal_rank_fusion",
            model="text-embedding-v4",
            dimensions=1024,
            results=[hit],
            strategy="pg_hybrid",
        )

    monkeypatch.setattr("app.observability.streaming_pipeline.search_with_reranking", fake_search)

    class _FakeEmb:
        profile = EmbeddingProfile("https://emb.test/v1", "text-embedding-v4", 1024)

        def embed_texts(self, texts):
            return [[1.0] + [0.0] * 1023 for _ in texts]

    class _FakeStreamGen:
        def iter_answer_stream(self, _question, _sources):
            yield ("delta", "普通员工一线城市")
            yield ("delta", "住宿上限为每晚 650 元。")
            yield (
                "draft",
                (
                    GeneratedAnswer(
                        answer="普通员工一线城市住宿上限为每晚 650 元。",
                        abstained=False,
                        citations=[GeneratedCitation(source_id=1, quote="住宿上限为每晚 650 元")],
                    ),
                    12.5,
                ),
            )

        def generate_answer(self, _q, _s):
            raise AssertionError("应优先走流式接口")

    frames = list(
        stream_answer_events(
            trace_id="trace-demo-001",
            session=None,  # type: ignore[arg-type]
            embedding_provider=_FakeEmb(),
            generation_provider=_FakeStreamGen(),
            rerank_provider=None,
            workspace_id=WS_ID,
            knowledge_base_id=KB_ID,
            question="一线城市住宿标准？",
            top_k=5,
            strategy="pg_hybrid",
        )
    )
    events = _parse_sse_frames(frames)
    names = [e["event"] for e in events]
    assert names == [
        "run_started",
        "retrieval_completed",
        "token_delta",
        "token_delta",
        "citation_verified",
        "run_completed",
    ]
    completed = events[-1]["payload"]
    assert completed["abstained"] is False
    assert completed["citations"][0]["quote"] == "住宿上限为每晚 650 元"
    assert completed["latency"]["ttft_ms"] is not None
    bundle = ReplayTraceBundle.model_validate(completed["replay_bundle"])
    assert bundle.bundle_sha256 == bundle.compute_digest()


def test_stream_answer_events_rejects_spoofed_citation_before_completion(monkeypatch) -> None:
    content = "普通员工一线城市住宿上限为每晚 650 元，须附增值税专用发票。"
    hit = SearchHit(
        chunk_id=CHUNK_ID,
        document_id=DOC_ID,
        document_name="差旅制度.md",
        chunk_index=1,
        content=content,
        start_char=0,
        end_char=len(content),
        distance=0.1,
    )
    monkeypatch.setattr(
        "app.observability.streaming_pipeline.search_with_reranking",
        lambda *_a, **_kw: SearchResult("cosine_distance", "m", 1024, [hit], "vector"),
    )

    class _FakeEmb:
        profile = EmbeddingProfile("https://emb.test/v1", "m", 1024)

        def embed_texts(self, texts):
            return [[1.0] + [0.0] * 1023 for _ in texts]

    class _SpoofGen:
        def generate_answer(self, _q, _s):
            # 试图用纯数字 "650" 蒙混过关
            return GeneratedAnswer(
                answer="每天补贴 650 元无需凭证。",
                abstained=False,
                citations=[GeneratedCitation(source_id=1, quote="650")],
            )

    events = _parse_sse_frames(
        list(
            stream_answer_events(
                trace_id="trace-spoof-002",
                session=None,  # type: ignore[arg-type]
                embedding_provider=_FakeEmb(),
                generation_provider=_SpoofGen(),
                rerank_provider=None,
                workspace_id=WS_ID,
                knowledge_base_id=KB_ID,
                question="住宿标准？",
            )
        )
    )
    names = [e["event"] for e in events]
    assert "citation_rejected" in names
    assert names[-1] == "run_failed"
    assert events[-1]["payload"]["error_code"] == "citation_grounding_failed"
    assert "run_completed" not in names


def test_fallback_search_tool_degrades_on_mcp_timeout_but_blocks_security_errors() -> None:
    hit = SearchHit(
        chunk_id=CHUNK_ID,
        document_id=DOC_ID,
        document_name="运维手册.md",
        chunk_index=1,
        content="主备切换应在 30 秒内完成健康检查。",
        start_char=0,
        end_char=18,
        distance=0.1,
    )

    class _FailingPrimary:
        name = "search_knowledge_base"
        description = "primary"
        argument_schema = SearchArguments

        def __init__(self, code: str) -> None:
            self.code = code

        def execute(self, arguments: BaseModel, context: ToolContext = ToolContext()) -> ToolOutput:
            raise ToolExecutionError(self.code)

    class _LocalSecondary:
        name = "search_knowledge_base"
        description = "fallback"
        argument_schema = SearchArguments

        def execute(self, arguments: BaseModel, context: ToolContext = ToolContext()) -> ToolOutput:
            return ToolOutput((hit,))

    # 1. MCP 超时故障 -> 自动降级到本地检索并记录可审计事件
    recorded = []
    resilient = FallbackSearchTool(
        _FailingPrimary("mcp_timeout"),
        _LocalSecondary(),
        on_fallback=recorded.append,
    )
    out = resilient.execute(SearchArguments(query="主备切换"))
    assert len(out.hits) == 1 and out.hits[0].chunk_id == CHUNK_ID
    assert len(recorded) == 1
    assert recorded[0].trigger_error == "mcp_timeout"
    assert recorded[0].from_backend == "mcp" and recorded[0].to_backend == "local"

    # 2. MCP 证据越权/篡改（mcp_evidence_invalid） -> 严禁静默降级掩盖安全告警
    strict_tool = FallbackSearchTool(_FailingPrimary("mcp_evidence_invalid"), _LocalSecondary())
    with pytest.raises(ToolExecutionError) as exc_info:
        strict_tool.execute(SearchArguments(query="主备切换"))
    assert exc_info.value.code == "mcp_evidence_invalid"
    assert strict_tool.records == []
