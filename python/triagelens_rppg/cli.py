"""Command line entry point: python -m triagelens_rppg video.mp4"""

from __future__ import annotations

import argparse
import json
import sys

from .pipeline import analyze_video


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="triagelens_rppg",
        description="Estimate heart rate and breathing rate from a face video (wellness only, not a medical device).",
    )
    parser.add_argument("video", help="Path to a recorded face video file")
    parser.add_argument("--fps", type=float, default=None, help="Override sampling fps")
    parser.add_argument("--max-seconds", type=float, default=None, help="Analyze only the first N seconds")
    parser.add_argument("--pretty", action="store_true", help="Pretty-print JSON")
    args = parser.parse_args(argv)

    try:
        result = analyze_video(args.video, fps=args.fps, max_seconds=args.max_seconds)
    except Exception as exc:
        print(json.dumps({"error": str(exc)}))
        return 1
    print(json.dumps(result, indent=2 if args.pretty else None))
    return 0 if result.get("quality_ok") else 2


if __name__ == "__main__":
    sys.exit(main())
