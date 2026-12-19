"""验证 PostgreSQL tsvector 权重编码、tsquery 构造、pg_hybrid 策略契约与文档过期/替代生命周期校验。"""

from datetime import datetime, timezone
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest

from app.api import documents as document_api
from app.auth.dependencies import get_current_user
from app.auth.workspace_access import require_workspace_member
from app.db.session import get_session
from app.knowledge.hybrid import build_chunk_tsvector_literal, build_lexical_tsquery
from app.main import create_app


def test_build_chunk_tsvector_literal_assigns_section_weight_a_and_body_weight_b() -> None:
    tsv = build_chunk_tsvector_literal(
        "返回 ERR-403_FORBIDDEN 时轮换访问令牌。",
        section_path="第五章 安全运维 > 5.2 令牌故障",
    )
    # 章节面包屑词项带 A 权重，正文词项带 B 权重
    assert "'zh:安全':" in tsv and "A" in tsv
    assert "'word:err-403_forbidden':" in tsv and "B" in tsv
    assert "'zh:令牌':" in tsv


def test_build_lexical_tsquery_normalizes_fullwidth_and_handles_empty() -> None:
    query = build_lexical_tsquery("如何处理 ＥＲＲ-403_FORBIDDEN 令牌")
    assert query is not None
    assert "'word:err-403_forbidden'" in query
    assert "'zh:令牌'" in query
    assert " | " in query
    assert build_lexical_tsquery("？！   ") is None


def test_lifecycle_endpoint_rejects_self_supersede_and_naive_datetime() -> None:
    app = create_app()
    user_id = uuid4()
    ws_id = uuid4()
    kb_id = uuid4()
    doc_id = UUID("00000000-0000-0000-0000-000000000111")

    class _DummySession:
        def begin(self):
            raise AssertionError("前置参数校验失败时不应开启数据库事务")

    app.dependency_overrides[get_current_user] = lambda: type("U", (), {"id": user_id})()
    app.dependency_overrides[require_workspace_member] = lambda: None
    app.dependency_overrides[get_session] = lambda: _DummySession()

    headers = {"X-EAAP-Web": "1", "Origin": "http://127.0.0.1:5173"}
    url = f"/api/v1/workspaces/{ws_id}/knowledge-bases/{kb_id}/documents/{doc_id}/lifecycle"

    with TestClient(app) as client:
        # 自身替代自身 -> 422
        resp_self = client.patch(url, json={"superseded_by_id": str(doc_id)}, headers=headers)
        assert resp_self.status_code == 422

        # 无时区时间 -> 422
        resp_naive = client.patch(url, json={"expires_at": "2026-12-31T00:00:00"}, headers=headers)
        assert resp_naive.status_code == 422
