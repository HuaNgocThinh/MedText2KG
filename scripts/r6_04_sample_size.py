"""Print the transparent, CPU-only R6-04 sample-size planning scenarios."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from medtext2kg.evaluation.r6_sample_size import default_sensitivity_proposal  # noqa: E402


def main() -> int:
    print(json.dumps(default_sensitivity_proposal(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
