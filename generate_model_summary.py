from __future__ import annotations

from io import StringIO

from src.config import RESULTS_DIR
from src.model import build_model


def main() -> None:
    model = build_model()
    backbone_stream = StringIO()
    model.backbone.summary(print_fn=lambda line: backbone_stream.write(line + "\n"))
    model_stream = StringIO()
    model.summary(print_fn=lambda line: model_stream.write(line + "\n"))

    output = RESULTS_DIR / "model_architecture.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "Shared Backbone Summary\n"
        + backbone_stream.getvalue()
        + "\nFull Multi-Task Model Summary\n"
        + model_stream.getvalue(),
        encoding="utf-8",
    )
    print(output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
