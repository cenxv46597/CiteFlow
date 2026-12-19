/**
 * CiteFlow SSE TraceEvent 流式解析客户端：支持跨 TCP 分片边界拼接、AbortSignal 即时取消与分段延迟提取。
 */

export type TraceEventKind =
  | 'run_started'
  | 'retrieval_completed'
  | 'planner_decided'
  | 'tool_started'
  | 'fallback_triggered'
  | 'tool_completed'
  | 'token_delta'
  | 'citation_verified'
  | 'citation_rejected'
  | 'run_completed'
  | 'run_failed';

export type LatencyBreakdown = {
  embedding_ms: number;
  retrieval_ms: number;
  rerank_ms: number;
  planner_ms: number;
  tool_execution_ms: number;
  ttft_ms: number | null;
  generation_ms: number;
  verification_ms: number;
  total_ms: number;
};

export type TraceEventFrame = {
  seq: number;
  trace_id: string;
  event: TraceEventKind;
  elapsed_ms: number;
  payload: Record<string, unknown>;
};

export function parseSseBlock(block: string): TraceEventFrame | null {
  const lines = block.split(/\r?\n/);
  const dataLines: string[] = [];
  for (const line of lines) {
    if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trimStart());
    }
  }
  if (dataLines.length === 0) return null;
  const parsed: unknown = JSON.parse(dataLines.join('\n'));
  if (
    typeof parsed !== 'object' ||
    parsed === null ||
    Array.isArray(parsed) ||
    typeof (parsed as Record<string, unknown>).seq !== 'number' ||
    typeof (parsed as Record<string, unknown>).trace_id !== 'string' ||
    typeof (parsed as Record<string, unknown>).event !== 'string' ||
    typeof (parsed as Record<string, unknown>).elapsed_ms !== 'number'
  ) {
    throw new Error('Invalid TraceEvent frame');
  }
  return parsed as TraceEventFrame;
}

export async function consumeTraceStream(
  response: Response,
  onEvent: (frame: TraceEventFrame) => void,
  signal?: AbortSignal,
): Promise<TraceEventFrame[]> {
  if (!response.ok || !response.body) {
    throw new Error(`SSE stream unavailable (HTTP ${response.status})`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  const frames: TraceEventFrame[] = [];
  let buffer = '';

  try {
    while (true) {
      if (signal?.aborted) {
        await reader.cancel();
        break;
      }
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n\r?\n/);
      buffer = parts.pop() ?? '';
      for (const part of parts) {
        if (!part.trim()) continue;
        const frame = parseSseBlock(part);
        if (frame) {
          frames.push(frame);
          onEvent(frame);
        }
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      const frame = parseSseBlock(buffer);
      if (frame) {
        frames.push(frame);
        onEvent(frame);
      }
    }
  } finally {
    reader.releaseLock();
  }
  return frames;
}
