#!/usr/bin/env python3
from __future__ import annotations

import sys

from collect_text_gender_aligned import main


if __name__ == "__main__":
    # Force the mapping here so the misaligned batch cannot accidentally run
    # the aligned condition. Reject an explicit conflicting value.
    if "--gender-mapping" in sys.argv:
        index = sys.argv.index("--gender-mapping")
        if index + 1 >= len(sys.argv) or sys.argv[index + 1] != "misaligned":
            raise SystemExit(
                "collect_text_gender_misaligned.py requires "
                "--gender-mapping misaligned"
            )
    else:
        sys.argv.extend(["--gender-mapping", "misaligned"])
    main()
