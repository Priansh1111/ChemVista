"""python -m chemvista [train|predict] ..."""

from __future__ import annotations

import sys

from chemvista.cli import predict_main, train_main


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        predict_main()
    else:
        if len(sys.argv) > 1 and sys.argv[1] == "train":
            sys.argv = [sys.argv[0]] + sys.argv[2:]
        train_main()


if __name__ == "__main__":
    main()
