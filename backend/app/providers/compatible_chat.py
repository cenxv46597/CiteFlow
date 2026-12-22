"""有限 HTTP 传输与 JSON 正文协议；工具协议使用独立解码器。"""

from abc import ABC, abstractmethod
from contextlib import nullcontext
from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from time import monotonic
from urllib.parse import unquote, urlsplit
from typing import Generic, TypeVar

import httpx
from pydantic import SecretStr


MAX_RESPONSE_BYTES = 256 * 1024


class JsonChatError(RuntimeError):
    """只携带固定错误信息，不携带接口响应和凭据。"""


class JsonChatTimeoutError(JsonChatError):
    """模型请求超过等待期限。"""


@dataclass(frozen=True, slots=True)
class JsonChatResult:
    content: dict
    model: str
    usage: dict | None
    ttft_ms: float | None = None


ChatResult = TypeVar("ChatResult")


class CompatibleChatTransport(ABC, Generic[ChatResult]):
    """复用配置验证、有限响应和总期限；失败不自动重试。"""

    def __init__(
        self, base_url: str, api_key: SecretStr, model: str,
        timeout_seconds: float = 30, total_timeout_seconds: float = 60,
        max_tokens: int = 2000, client: httpx.Client | None = None,
        *, request_observer: Callable[[dict], None] | None = None,
    ) -> None:
        if not isinstance(base_url, str):
            raise JsonChatError("模型服务地址配置无效。")
        normalized = base_url.strip().rstrip("/")
        try:
            parsed = urlsplit(normalized)
            parsed.port
            decoded = unquote(normalized)
            parts = unquote(parsed.path).lower().strip("/").split("/")
            full_endpoint = any(parts[i:i + 2] == ["chat", "completions"] for i in range(len(parts) - 1))
            address = httpx.URL(normalized)
        except (httpx.InvalidURL, TypeError, ValueError):
            raise JsonChatError("模型服务地址配置无效。") from None
        if (
            not 1 <= len(normalized) <= 512 or parsed.scheme != "https"
            or not parsed.hostname or not address.host
            or parsed.username is not None or parsed.password is not None
            or "?" in normalized or "#" in normalized or "\\" in decoded
            or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in decoded)
            or any(char in decoded for char in "{}<>") or full_endpoint
        ):
            raise JsonChatError("模型服务地址必须是有效的 HTTPS 基础地址。")
        if not isinstance(api_key, SecretStr) or not api_key.get_secret_value().strip():
            raise JsonChatError("模型服务密钥未配置。")
        if not isinstance(model, str) or not 1 <= len(model.strip()) <= 200:
            raise JsonChatError("模型名称配置无效。")
        for timeout in (timeout_seconds, total_timeout_seconds):
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
                raise JsonChatError("模型服务等待时间配置无效。")
        if type(max_tokens) is not int or max_tokens <= 0:
            raise JsonChatError("模型输出长度配置无效。")
        self.model = model.strip()
        self._base_url = normalized
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds
        self._total_timeout_seconds = total_timeout_seconds
        self._max_tokens = max_tokens
        self._client = client
        self._request_observer = request_observer

    def _send_request(self, request: dict) -> ChatResult:
        """只发送已核对且已复制的正文；失败不重试。"""
        deadline = monotonic() + self._total_timeout_seconds
        context = nullcontext(self._client) if self._client is not None else httpx.Client(follow_redirects=False, trust_env=False)
        try:
            with context as client:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise JsonChatTimeoutError("模型请求超过本次处理的等待期限。")
                if self._request_observer is not None:
                    try:
                        # 仅传请求正文副本；回调不能修改实际待发送消息，也看不到认证头。
                        self._request_observer(json.loads(json.dumps(request, ensure_ascii=False)))
                    except Exception:
                        raise JsonChatError("模型请求快照保存失败。") from None
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        raise JsonChatTimeoutError("模型请求超过本次处理的等待期限。")
                with client.stream(
                    "POST", self._base_url + "/chat/completions",
                    headers={"Authorization": "Bearer " + self._api_key.get_secret_value()},
                    json=request,
                    timeout=min(self._timeout_seconds, remaining), follow_redirects=False,
                ) as response:
                    response.raise_for_status()
                    if response.headers.get("content-type", "").lower().startswith("text/event-stream"):
                        raise JsonChatError("模型服务返回了不支持的流式消息。")
                    payload = bytearray()
                    for part in response.iter_bytes():
                        if monotonic() >= deadline:
                            raise JsonChatTimeoutError("模型请求超过本次处理的等待期限。")
                        if len(payload) + len(part) > MAX_RESPONSE_BYTES:
                            raise JsonChatError("模型服务响应超过允许的体积。")
                        payload.extend(part)
                    if monotonic() >= deadline:
                        raise JsonChatTimeoutError("模型请求超过本次处理的等待期限。")
                    decoded = json.loads(payload)
                result = self._decode(decoded)
                if monotonic() >= deadline:
                    raise JsonChatTimeoutError("模型请求超过本次处理的等待期限。")
                return result
        except httpx.TimeoutException:
            raise JsonChatTimeoutError("模型服务响应超时，请稍后重试。") from None
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError, RecursionError):
            raise JsonChatError("模型服务调用失败，请检查配置或稍后重试。") from None

    @staticmethod
    @abstractmethod
    def _decode(payload: object) -> ChatResult:
        """子类只解码自己的协议；传输层负责期限、响应上限和错误脱敏。"""
        raise NotImplementedError


class CompatibleJsonChatClient(CompatibleChatTransport[JsonChatResult]):
    """JSON 正文协议；拒绝原生工具调用，不放宽快照重放契约。"""

    def complete(self, system_prompt: str, data: dict, *, temperature: float | None = None) -> JsonChatResult:
        """把资料编码为用户消息数据，只接受一次完整 JSON 响应。"""
        user_content = json.dumps(data, ensure_ascii=False)
        if temperature is not None and (
            isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or not 0 <= temperature <= 2
        ):
            raise JsonChatError("模型采样参数配置无效。")
        request = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_content}],
            "stream": False, "response_format": {"type": "json_object"}, "max_tokens": self._max_tokens,
        }
        if temperature is not None:
            request["temperature"] = temperature
        # DeepSeek 官网默认开启思考模式，会在 max_tokens=512 的重排请求中直接耗尽预算导致失败。
        if urlsplit(self._base_url).hostname == "api.deepseek.com":
            request["thinking"] = {"type": "disabled"}
        return self.complete_request(request)

    def stream_complete(
        self,
        system_prompt: str,
        data: dict,
        *,
        on_delta: Callable[[str], None] | None = None,
        temperature: float | None = None,
    ) -> JsonChatResult:
        """通过 stream=True 增量接收生成流，精确测量首 Token 响应耗时（TTFT），并在结束时严格核验完整 JSON。"""
        user_content = json.dumps(data, ensure_ascii=False)
        if temperature is not None and (
            isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or not 0 <= temperature <= 2
        ):
            raise JsonChatError("模型采样参数配置无效。")
        request: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "stream": True,
            "response_format": {"type": "json_object"},
            "max_tokens": self._max_tokens,
        }
        if temperature is not None:
            request["temperature"] = temperature
        # DeepSeek 官网默认开启思考模式，会大量消耗 max_tokens 预算并拖慢 TTFT；
        # 仅对官方域名显式关闭思考模式，不向其他兼容服务发送专属扩展。
        if urlsplit(self._base_url).hostname == "api.deepseek.com":
            request["thinking"] = {"type": "disabled"}

        started = monotonic()
        deadline = started + self._total_timeout_seconds
        first_token_ms: float | None = None
        context = (
            nullcontext(self._client)
            if self._client is not None
            else httpx.Client(follow_redirects=False, trust_env=False)
        )
        try:
            with context as client:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise JsonChatTimeoutError("模型请求超过本次处理的等待期限。")
                if self._request_observer is not None:
                    try:
                        self._request_observer(json.loads(json.dumps(request, ensure_ascii=False)))
                    except Exception:
                        raise JsonChatError("模型请求快照保存失败。") from None
                with client.stream(
                    "POST",
                    self._base_url + "/chat/completions",
                    headers={"Authorization": "Bearer " + self._api_key.get_secret_value()},
                    json=request,
                    timeout=min(self._timeout_seconds, max(0.01, deadline - monotonic())),
                    follow_redirects=False,
                ) as response:
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "").lower()
                    # 若上游模拟服务返回普通非流式 JSON，仍兼容解码并记录首包到达时间
                    if not content_type.startswith("text/event-stream"):
                        payload = bytearray()
                        for part in response.iter_bytes():
                            if monotonic() >= deadline:
                                raise JsonChatTimeoutError("模型请求超过本次处理的等待期限。")
                            if len(payload) + len(part) > MAX_RESPONSE_BYTES:
                                raise JsonChatError("模型服务响应超过允许的体积。")
                            if first_token_ms is None and part:
                                first_token_ms = round((monotonic() - started) * 1000, 2)
                            payload.extend(part)
                        decoded_result = self._decode(json.loads(payload))
                        if on_delta is not None:
                            ans = decoded_result.content.get("answer")
                            if isinstance(ans, str) and ans:
                                on_delta(ans)
                        return JsonChatResult(
                            decoded_result.content,
                            decoded_result.model,
                            decoded_result.usage,
                            ttft_ms=first_token_ms,
                        )

                    fragments: list[str] = []
                    total_bytes = 0
                    resolved_model = self.model
                    finish_reason: str | None = None
                    usage: dict | None = None
                    for raw_line in response.iter_lines():
                        if monotonic() >= deadline:
                            raise JsonChatTimeoutError("模型请求超过本次处理的等待期限。")
                        total_bytes += len(raw_line.encode("utf-8"))
                        if total_bytes > MAX_RESPONSE_BYTES:
                            raise JsonChatError("模型服务响应超过允许的体积。")
                        line = raw_line.strip()
                        if not line or line.startswith(":"):
                            continue
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk_obj = json.loads(data_str)
                        if not isinstance(chunk_obj, dict):
                            raise JsonChatError("模型流式分片格式无效。")
                        if isinstance(chunk_obj.get("model"), str) and chunk_obj["model"].strip():
                            resolved_model = chunk_obj["model"].strip()
                        if isinstance(chunk_obj.get("usage"), dict):
                            usage = chunk_obj["usage"]
                        choices = chunk_obj.get("choices")
                        if not isinstance(choices, list) or not choices:
                            continue
                        choice = choices[0]
                        if not isinstance(choice, dict):
                            raise JsonChatError("模型流式选项格式无效。")
                        if choice.get("finish_reason") is not None:
                            finish_reason = choice.get("finish_reason")
                        delta = choice.get("delta") or {}
                        if not isinstance(delta, dict):
                            raise JsonChatError("模型流式增量格式无效。")
                        if delta.get("tool_calls") or delta.get("function_call"):
                            raise JsonChatError("问答流协议拒绝非预期的原生工具调用。")
                        piece = delta.get("content")
                        if isinstance(piece, str) and piece:
                            if first_token_ms is None:
                                first_token_ms = round((monotonic() - started) * 1000, 2)
                            fragments.append(piece)
                            if on_delta is not None:
                                on_delta(piece)

                    if finish_reason not in ("stop", None):
                        raise JsonChatError(f"模型服务未正常完成生成（finish_reason={finish_reason}）。")
                    assembled = "".join(fragments).strip()
                    if assembled.startswith("```"):
                        lines = assembled.splitlines()
                        if len(lines) >= 2 and lines[-1].strip() == "```":
                            assembled = "\n".join(lines[1:-1]).strip()
                    if not assembled:
                        raise JsonChatError("模型流式输出为空。")
                    parsed_json = json.loads(assembled)
                    if not isinstance(parsed_json, dict):
                        raise JsonChatError("模型输出必须是 JSON 对象。")
                    return JsonChatResult(parsed_json, resolved_model, usage, ttft_ms=first_token_ms)
        except httpx.TimeoutException:
            raise JsonChatTimeoutError("模型服务响应超时，请稍后重试。") from None
        except JsonChatError:
            raise
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError, RecursionError):
            raise JsonChatError("模型服务调用失败，请检查配置或稍后重试。") from None

    def iter_stream_complete(
        self,
        system_prompt: str,
        data: dict,
        *,
        temperature: float | None = None,
    ) -> Iterator[tuple[str, object]]:
        """无线程生成器：逐块产出 ('delta', str) 并在流结束时产出 ('result', JsonChatResult)。"""
        user_content = json.dumps(data, ensure_ascii=False)
        if temperature is not None and (
            isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature) or not 0 <= temperature <= 2
        ):
            raise JsonChatError("模型采样参数配置无效。")
        request: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "stream": True,
            "response_format": {"type": "json_object"},
            "max_tokens": self._max_tokens,
        }
        if temperature is not None:
            request["temperature"] = temperature
        # DeepSeek 官网默认开启思考模式，会大量消耗 max_tokens 预算并拖慢 TTFT；
        # 仅对官方域名显式关闭思考模式，不向其他兼容服务发送专属扩展。
        if urlsplit(self._base_url).hostname == "api.deepseek.com":
            request["thinking"] = {"type": "disabled"}

        started = monotonic()
        deadline = started + self._total_timeout_seconds
        first_token_ms: float | None = None
        context = (
            nullcontext(self._client)
            if self._client is not None
            else httpx.Client(follow_redirects=False, trust_env=False)
        )
        try:
            with context as client:
                if deadline - monotonic() <= 0:
                    raise JsonChatTimeoutError("模型请求超过本次处理的等待期限。")
                if self._request_observer is not None:
                    try:
                        self._request_observer(json.loads(json.dumps(request, ensure_ascii=False)))
                    except Exception:
                        raise JsonChatError("模型请求快照保存失败。") from None
                with client.stream(
                    "POST",
                    self._base_url + "/chat/completions",
                    headers={"Authorization": "Bearer " + self._api_key.get_secret_value()},
                    json=request,
                    timeout=min(self._timeout_seconds, max(0.01, deadline - monotonic())),
                    follow_redirects=False,
                ) as response:
                    response.raise_for_status()
                    content_type = response.headers.get("content-type", "").lower()
                    if not content_type.startswith("text/event-stream"):
                        payload = bytearray()
                        for part in response.iter_bytes():
                            if monotonic() >= deadline:
                                raise JsonChatTimeoutError("模型请求超过本次处理的等待期限。")
                            if len(payload) + len(part) > MAX_RESPONSE_BYTES:
                                raise JsonChatError("模型服务响应超过允许的体积。")
                            if first_token_ms is None and part:
                                first_token_ms = round((monotonic() - started) * 1000, 2)
                            payload.extend(part)
                        decoded_result = self._decode(json.loads(payload))
                        ans = decoded_result.content.get("answer")
                        if isinstance(ans, str) and ans:
                            yield ("delta", ans)
                        yield (
                            "result",
                            JsonChatResult(
                                decoded_result.content,
                                decoded_result.model,
                                decoded_result.usage,
                                ttft_ms=first_token_ms,
                            ),
                        )
                        return

                    fragments: list[str] = []
                    total_bytes = 0
                    resolved_model = self.model
                    finish_reason: str | None = None
                    usage: dict | None = None
                    for raw_line in response.iter_lines():
                        if monotonic() >= deadline:
                            raise JsonChatTimeoutError("模型请求超过本次处理的等待期限。")
                        total_bytes += len(raw_line.encode("utf-8"))
                        if total_bytes > MAX_RESPONSE_BYTES:
                            raise JsonChatError("模型服务响应超过允许的体积。")
                        line = raw_line.strip()
                        if not line or line.startswith(":") or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk_obj = json.loads(data_str)
                        if not isinstance(chunk_obj, dict):
                            raise JsonChatError("模型流式分片格式无效。")
                        if isinstance(chunk_obj.get("model"), str) and chunk_obj["model"].strip():
                            resolved_model = chunk_obj["model"].strip()
                        if isinstance(chunk_obj.get("usage"), dict):
                            usage = chunk_obj["usage"]
                        choices = chunk_obj.get("choices")
                        if not isinstance(choices, list) or not choices:
                            continue
                        choice = choices[0]
                        if not isinstance(choice, dict):
                            raise JsonChatError("模型流式选项格式无效。")
                        if choice.get("finish_reason") is not None:
                            finish_reason = choice.get("finish_reason")
                        delta = choice.get("delta") or {}
                        if not isinstance(delta, dict) or delta.get("tool_calls") or delta.get("function_call"):
                            raise JsonChatError("问答流协议拒绝非预期的增量或工具调用。")
                        piece = delta.get("content")
                        if isinstance(piece, str) and piece:
                            if first_token_ms is None:
                                first_token_ms = round((monotonic() - started) * 1000, 2)
                            fragments.append(piece)
                            yield ("delta", piece)

                    if finish_reason not in ("stop", None):
                        raise JsonChatError(f"模型服务未正常完成生成（finish_reason={finish_reason}）。")
                    assembled = "".join(fragments).strip()
                    if assembled.startswith("```"):
                        lines = assembled.splitlines()
                        if len(lines) >= 2 and lines[-1].strip() == "```":
                            assembled = "\n".join(lines[1:-1]).strip()
                    if not assembled:
                        raise JsonChatError("模型流式输出为空。")
                    parsed_json = json.loads(assembled)
                    if not isinstance(parsed_json, dict):
                        raise JsonChatError("模型输出必须是 JSON 对象。")
                    yield ("result", JsonChatResult(parsed_json, resolved_model, usage, ttft_ms=first_token_ms))
        except httpx.TimeoutException:
            raise JsonChatTimeoutError("模型服务响应超时，请稍后重试。") from None
        except JsonChatError:
            raise
        except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError, RecursionError):
            raise JsonChatError("模型服务调用失败，请检查配置或稍后重试。") from None

    def complete_request(self, body: dict) -> JsonChatResult:
        """重放已经构造的正文；保留用户消息字符串，不重新编码证据。"""
        try:
            required = {"model", "messages", "stream", "response_format", "max_tokens"}
            optional = {"temperature", "thinking"}
            if not isinstance(body, dict) or not required <= set(body) <= required | optional:
                raise ValueError
            if "thinking" in body and body["thinking"] != {"type": "disabled"}:
                raise ValueError
            if (
                not isinstance(body["model"], str) or body["model"] != self.model
                or type(body["max_tokens"]) is not int or body["max_tokens"] != self._max_tokens
                or body["stream"] is not False
                or not isinstance(body["response_format"], dict)
                or body["response_format"] != {"type": "json_object"}
            ):
                raise ValueError
            messages = body["messages"]
            if not isinstance(messages, list) or len(messages) != 2:
                raise ValueError
            for message, role in zip(messages, ("system", "user"), strict=True):
                if (
                    not isinstance(message, dict) or set(message) != {"role", "content"}
                    or message["role"] != role or not isinstance(message["content"], str)
                    or not message["content"].strip()
                ):
                    raise ValueError
            if "temperature" in body:
                temperature = body["temperature"]
                if (
                    isinstance(temperature, bool) or not isinstance(temperature, (int, float))
                    or not math.isfinite(temperature) or not 0 <= temperature <= 2
                ):
                    raise ValueError
            request = deepcopy(body)
        except (ValueError, TypeError, KeyError, RecursionError):
            raise JsonChatError("模型重放请求不符合约定格式。") from None
        return self._send_request(request)

    @staticmethod
    def _decode(payload: object) -> JsonChatResult:
        if not isinstance(payload, dict) or not isinstance(payload.get("model"), str) or not 1 <= len(payload["model"].strip()) <= 200:
            raise JsonChatError("模型服务返回的模型信息无效。")
        choices = payload.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise JsonChatError("模型服务返回的消息数量无效。")
        choice = choices[0]
        if not isinstance(choice, dict) or type(choice.get("index")) is not int or choice["index"] != 0 or choice.get("finish_reason") != "stop":
            raise JsonChatError("模型服务未正常完成生成。")
        message = choice.get("message")
        if (
            not isinstance(message, dict) or message.get("role") != "assistant"
            or message.get("tool_calls") not in (None, []) or message.get("function_call") is not None
            or not isinstance(message.get("content"), str) or not message["content"].strip()
        ):
            raise JsonChatError("模型服务返回的消息格式无效。")
        content = json.loads(message["content"])
        if not isinstance(content, dict):
            raise JsonChatError("模型输出必须是 JSON 对象。")
        return JsonChatResult(content, payload["model"].strip(), payload.get("usage"))
