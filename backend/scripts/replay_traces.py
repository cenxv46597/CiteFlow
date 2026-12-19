"""批量回放 ReplayTraceBundle JSON/JSONL 文件并输出回归 Scorecard。"""

import argparse
import json
from pathlib import Path
import sys

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.evaluation.replay import evaluate_replay_scorecard
from app.observability.runtime_trace import ReplayTraceBundle


def load_bundles(path: Path) -> list[ReplayTraceBundle]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".jsonl":
        return [ReplayTraceBundle.model_validate_json(line) for line in raw.splitlines() if line.strip()]
    parsed = json.loads(raw)
    if isinstance(parsed, list):
        return [ReplayTraceBundle.model_validate(item) for item in parsed]
    return [ReplayTraceBundle.model_validate(parsed)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_file", type=Path, help="ReplayTraceBundle JSON 或 JSONL 文件路径")
    parser.add_argument("--output", type=Path, help="可选的 Scorecard JSON 输出路径")
    args = parser.parse_args(argv)

    bundles = load_bundles(args.trace_file)
    scorecard = evaluate_replay_scorecard(bundles)
    report = scorecard.to_dict()
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if scorecard.passed_count == scorecard.total_cases else 1


if __name__ == "__main__":
    raise SystemExit(main())
