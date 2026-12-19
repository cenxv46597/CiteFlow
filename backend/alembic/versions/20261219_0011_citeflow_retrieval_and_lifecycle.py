"""增加结构感知章节路径、PostgreSQL GIN 全文索引、pgvector HNSW 向量索引与文档过期/版本替代生命周期字段。"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy import text
from sqlalchemy.dialects import postgresql

from app.knowledge.hybrid import build_chunk_tsvector_literal


revision = "20261219_0011"
down_revision = "20261013_0010"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("documents", sa.Column("superseded_by_id", postgresql.UUID(as_uuid=True), nullable=True))
    op.create_foreign_key(
        op.f("fk_documents_superseded_by_id_documents"),
        "documents",
        "documents",
        ["superseded_by_id"],
        ["id"],
        ondelete="RESTRICT",
    )
    op.create_check_constraint(
        op.f("ck_documents_not_self_superseded"),
        "documents",
        "superseded_by_id IS NULL OR superseded_by_id <> id",
    )

    op.add_column("chunks", sa.Column("section_path", sa.String(500), nullable=True))
    op.add_column("chunks", sa.Column("search_tsv", postgresql.TSVECTOR(), nullable=True))
    op.create_check_constraint(
        op.f("ck_chunks_section_path_nonblank"),
        "chunks",
        "section_path IS NULL OR char_length(btrim(section_path)) > 0",
    )

    # 回填既有文本块的确定性 tsvector，保证升级后历史块立即可被 pg_hybrid GIN 检索命中
    bind = op.get_bind()
    existing_rows = bind.execute(text("SELECT id, content, section_path FROM chunks")).mappings().all()
    for row in existing_rows:
        tsv_literal = build_chunk_tsvector_literal(row["content"], row["section_path"])
        bind.execute(
            text("UPDATE chunks SET search_tsv = CAST(:tsv AS tsvector) WHERE id = :id"),
            {"tsv": tsv_literal, "id": row["id"]},
        )

    op.create_index(
        "ix_chunks_search_tsv",
        "chunks",
        ["search_tsv"],
        unique=False,
        postgresql_using="gin",
    )
    op.create_index(
        "ix_chunks_embedding_hnsw",
        "chunks",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    bind = op.get_bind()
    bind.execute(sa.text("LOCK TABLE documents, chunks IN ACCESS EXCLUSIVE MODE"))
    if bind.scalar(sa.text(
        "SELECT EXISTS (SELECT 1 FROM documents WHERE expires_at IS NOT NULL OR superseded_by_id IS NOT NULL) "
        "OR EXISTS (SELECT 1 FROM chunks WHERE section_path IS NOT NULL)"
    )):
        raise RuntimeError("存在文档生命周期记录或结构感知章节路径，不能无损降级")

    op.drop_index("ix_chunks_embedding_hnsw", table_name="chunks")
    op.drop_index("ix_chunks_search_tsv", table_name="chunks")
    op.drop_constraint(op.f("ck_chunks_section_path_nonblank"), "chunks", type_="check")
    op.drop_column("chunks", "search_tsv")
    op.drop_column("chunks", "section_path")

    op.drop_constraint(op.f("ck_documents_not_self_superseded"), "documents", type_="check")
    op.drop_constraint(op.f("fk_documents_superseded_by_id_documents"), "documents", type_="foreignkey")
    op.drop_column("documents", "superseded_by_id")
    op.drop_column("documents", "expires_at")
