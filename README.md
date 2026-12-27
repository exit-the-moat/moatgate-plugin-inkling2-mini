# moatgate-plugin-inkling2-mini

A [Moatgate](https://github.com/exit-the-moat/moatgate) plugin for **Inkling-2-Mini** (26.4B looped MoE, 3.4B active, NVFP4 -> bsfp4 experts, DSpark lossless speculative decoding) on 1, 2 or 4 Tenstorrent p150a cards.

- Single stream DSpark: 90.7 / 98.8 / 118.0 tok/s on 1 / 2 / 4 cards.
- 8 streams total: 187.2 / 214.0 / 255.2 tok/s.
- Max context: 262k (1 card), 786k (2 cards), 1,048,576 tokens (4 cards).
- Self-contained: `engine/` bundles the Inkling-2-Mini DSpark Python + Tensix C++ runtime (`serve.sh` defaults `INKLING2_ROOT` to `engine/`).

Test in fake mode: `pytest -q tests/fake`.
