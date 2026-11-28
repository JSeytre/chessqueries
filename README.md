**♟️ ChessQ models are now integrated into**
- [lichess.org](lichess.org), 2nd-biggest chess website, fully open-source and non-profit (see announcement [here](https://lichess.org/feed#dfs7OI))
- [ChessCam](https://www.chesscam.net/), chess video to PGN, code available [here](https://github.com/Pbatch/ChessCam), HuggingFace repository [here](https://huggingface.co/PBatch23888/chessq-chesscam)
- [CameraChess](https://camerachess.com/), lets you play a bot via your webcam, code available [here](https://github.com/AmethystineAlpaca/camera_chess)
- [ChessBar](https://www.chess-bar.com/), organizer of real-life chess meetups

# ChessQueries

Chess board recognition: provide a photo of a real-life chessboard and receive
its chess position.

🌐 [Demo](https://chessq.org) ·
📄 [Paper](https://arxiv.org/abs/2608.30762) ·
📊 [Dataset](https://huggingface.co/datasets/joelseytre/slcc) ·
🤖 [Model weights](https://huggingface.co/joelseytre/chessqueries)

[Try it online](https://chessq.org). The website uses a ChessQueries model further
trained on proprietary data.

![ChessQueries predictions across ChessReD, ChessCog, SLCC, and CVChess](assets/readme/hero.jpg)

## Model

ChessQueries consists of a 304M-parameter ViT-L/14 encoder that maps a 644 × 644
input image to patch tokens. Sixty-four learned queries—one for each board
square—cross-attend to those tokens through a DETR-style decoder. A single
shared linear head maps each decoded query to its per-square class.

Best exact-board accuracy reported in the paper for a model trained on the
ChessReD, ChessCog, and SLCC training splits:

| ChessReD | ChessCog | SLCC | CVChess (zero-shot) |
|---:|---:|---:|---:|
| **99.5%** | **98.5%** | **87.1%** | **87.6%** |

## Quick start

ChessQueries requires Python 3.12 and [Poetry](https://python-poetry.org/).
Install the visualizer and launch the local Gradio demo:

```bash
poetry install --with viz
poetry run chessqueries-demo
```

You can also predict directly from one or more images:

```bash
poetry run chessqueries-predict photo.jpg --viz prediction.png
```

On first use, both commands download and verify the FP16 paper ViT-L
[safetensors checkpoint](https://huggingface.co/joelseytre/chessqueries), then
cache it under `checkpoints/release/`. CUDA runs in FP16; CPU uses the same
download with FP32 arithmetic. Preprocessing stays FP32; the default batch size is one.

### ChessQ V6 Nano

Run the 11.7M-parameter model on a tight board crop. Include all 64 squares and the tops of the pieces. The first prediction downloads and verifies the 23.6 MB checkpoint. Later calls reuse the cached weights.

```sh
poetry install
poetry run chessqueries-predict board-crop.jpg --model chessq-v6-nano --device cpu --json
```

The JSON contains the recognized FEN. See the [portable inference guide](chessqueries/PORTABLE.md) for Python and browser ONNX inference and [ChessQ V5 Lite](chessqueries/PORTABLE.md#chessq-v5-lite) for a model that also predicts viewing direction.

For other checkpoints and their download instructions, see the Hugging Face
pages for [paper models](https://huggingface.co/joelseytre/chessqueries) and
[ChessQ Lite and Nano](https://huggingface.co/joelseytre/chessq-lite).

## Citation

```bibtex
@misc{seytre2026chessqueries,
  title         = {ChessQueries: Toward Better Chess Board Recognition},
  author        = {Seytre, Jo{\"e}l},
  year          = {2026},
  eprint        = {2608.30762},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  doi           = {10.48550/arXiv.2608.30762},
  url           = {https://arxiv.org/abs/2608.30762}
}
```

## Licenses

- **Code** — [PolyForm Noncommercial 1.0.0](LICENSE), including the required
  notice: Copyright (c) 2026 the chessqueries authors.
- **Model weights** — [PolyForm Noncommercial 1.0.0](https://huggingface.co/joelseytre/chessqueries#license).
- **SLCC annotations** — [CC BY-NC 4.0](DATA_LICENSE). The source broadcasts
  and reconstructed frames are not distributed and remain the property of
  their respective rights holders.

Commercial use is not licensed.

## Going further

See [DEVELOPMENT.md](DEVELOPMENT.md) for repository layout, data preparation,
training and evaluation commands, experiment utilities, and checks.

See the [minimal reproduction guide](minimal_reproduction/README.md) for a
self-contained implementation of the model, training, evaluation, and leakage
checks used in the paper.

## Contact

Questions and enquiries: contact "at" chessq.org
