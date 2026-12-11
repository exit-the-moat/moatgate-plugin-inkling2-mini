"""Real runner: wraps inkling2-mini-p150x1-4 (DSpark + batched speculative decode) behind Moatgate.

TODO(phase 1a/2, needs cards):
- Use tt-metal 70222e90 + Ep0 patch runtime (or port bsfp4/DSpark kernels to unified tt-metal);
- Serve POST /v1/chat/completions (streaming + non-streaming) and POST /tokenize with up to 8 streams;
- Close mesh cleanly on SIGTERM and print the close marker.
"""

import sys


def main() -> None:
    sys.stderr.write("inkling2-mini: real card adapter is not implemented yet. "
                     "Run Moatgate with MOATGATE_FAKE=1 to use the fake runner.\n")
    sys.exit(2)


if __name__ == "__main__":
    main()
