from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from evals.framework import evaluate_scorecard, render_markdown_scorecard


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 5-Layer AI Agent Test Pyramid Scorecard")
    parser.add_argument("--out-dir", default="outputs", help="Directory to write scorecard report")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory() as tmp:
        report = evaluate_scorecard(Path(tmp))

    md = render_markdown_scorecard(report)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval_scorecard.md").write_text(md, encoding="utf-8")
    (out_dir / "eval_scorecard.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(md)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
