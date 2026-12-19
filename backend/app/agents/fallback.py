"""智能体检索工具的受控降级（Fallback）：仅对传输/超时故障降级至本地索引，绝不掩盖越权或证据篡改错误。"""

from collections.abc import Callable
from time import monotonic
from pydantic import BaseModel

from app.agents.contracts import ToolContext, ToolExecutionError, ToolOutput
from app.agents.tools import Tool
from app.observability.runtime_trace import ToolFallbackRecord


# 仅外部 MCP 进程超时或通道异常允许降级到本地 PostgreSQL 检索；
# mcp_evidence_invalid / invalid_arguments 等安全或契约违规严禁静默降级。
FALLBACK_ELIGIBLE_ERRORS = frozenset({
    "mcp_timeout",
    "mcp_service_error",
    "mcp_connection_error",
    "mcp_protocol_error",
})


class FallbackSearchTool:
    """主工具故障时按白名单错误码切换备用工具，并输出可审计的 ToolFallbackRecord。"""

    def __init__(
        self,
        primary: Tool,
        fallback: Tool,
        *,
        primary_backend: str = "mcp",
        fallback_backend: str = "local",
        on_fallback: Callable[[ToolFallbackRecord], None] | None = None,
    ) -> None:
        if primary.name != fallback.name:
            raise ValueError("主备工具必须共享同一工具契约名称")
        self.name = primary.name
        self.description = primary.description
        self.argument_schema = primary.argument_schema
        self._primary = primary
        self._fallback = fallback
        self._primary_backend = primary_backend
        self._fallback_backend = fallback_backend
        self._on_fallback = on_fallback
        self.records: list[ToolFallbackRecord] = []

    def execute(self, arguments: BaseModel, context: ToolContext = ToolContext()) -> ToolOutput:
        primary_started = monotonic()
        try:
            return self._primary.execute(arguments, context)
        except ToolExecutionError as primary_error:
            primary_ms = round((monotonic() - primary_started) * 1000, 2)
            if primary_error.code not in FALLBACK_ELIGIBLE_ERRORS:
                raise
            fallback_started = monotonic()
            output = self._fallback.execute(arguments, context)
            fallback_ms = round((monotonic() - fallback_started) * 1000, 2)
            record = ToolFallbackRecord(
                tool_name=self.name,
                from_backend=self._primary_backend,
                to_backend=self._fallback_backend,
                trigger_error=primary_error.code,
                primary_ms=primary_ms,
                fallback_ms=fallback_ms,
            )
            self.records.append(record)
            if self._on_fallback is not None:
                self._on_fallback(record)
            return output
