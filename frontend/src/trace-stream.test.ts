import { describe, expect, it } from 'vitest';
import { consumeTraceStream, type TraceEventFrame } from './trace-stream';

describe('CiteFlow SSE TraceEvent 流式解析', () => {
  it('正确跨分片边界重组 TraceEvent 并提取分段延迟与增量 Token', async () => {
    const rawFrames = [
      'id: 1\nevent: trace\ndata: {"seq":1,"trace_id":"t-1","event":"run_started","elapsed_ms":0.2,"payload":{"strategy":"pg_hybrid"}}\n\n',
      'id: 2\nevent: trace\ndata: {"seq":2,"trace_id":"t-1","event":"token_delta","elapsed_ms":48.5,"payload":{"delta":"一线城市住宿"}}\n\n',
      'id: 3\nevent: trace\ndata: {"seq":3,"trace_id":"t-1","event":"run_completed","elapsed_ms":112.4,"payload":{"abstained":false,"latency":{"ttft_ms":48.5,"total_ms":112.4}}}\n\n',
    ].join('');

    const encoder = new TextEncoder();
    // 故意在 JSON 字符串中间截断，模拟真实网络半包分片
    const bytes = encoder.encode(rawFrames);
    const split1 = bytes.slice(0, 73);
    const split2 = bytes.slice(73, 191);
    const split3 = bytes.slice(191);

    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(split1);
        controller.enqueue(split2);
        controller.enqueue(split3);
        controller.close();
      },
    });

    const response = new Response(stream, {
      status: 200,
      headers: { 'Content-Type': 'text/event-stream' },
    });

    const seen: TraceEventFrame[] = [];
    const all = await consumeTraceStream(response, (frame) => seen.push(frame));
    expect(all).toHaveLength(3);
    expect(seen.map((f) => f.event)).toEqual(['run_started', 'token_delta', 'run_completed']);
    expect(seen[1].payload.delta).toBe('一线城市住宿');
    expect((seen[2].payload.latency as { ttft_ms: number }).ttft_ms).toBe(48.5);
  });
});
