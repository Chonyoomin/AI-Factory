import sys

import pytest

sys.path[:0] = ["/project", "/project/src"]
raise SystemExit(
    pytest.main(
        [
            "-c",
            "/dev/null",
            "--rootdir=/project",
            "-p",
            "no:cacheprovider",
            "-q",
            *sys.argv[1:],
        ]
    )
)
