"""The Hugging Face Space (huggingface/spaces/app.py) starts and answers (128.41).

The model is replaced by a stub: what is tested is the page, not generation.
Needs gradio, which only the Space installs; skipped without it.
"""

import importlib.util
import sys
import types
import warnings
from pathlib import Path
from typing import Any

import pytest

gr = pytest.importorskip("gradio", minversion="6.0")

APP = Path(__file__).resolve().parent.parent / "huggingface" / "spaces" / "app.py"


class _NoGrad:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


class _Ids(list):  # type: ignore[type-arg]
    shape = (1, 3)


class _Inputs(dict):  # type: ignore[type-arg]
    def to(self, device: str) -> "_Inputs":
        return self


class _Tokenizer:
    eos_token_id = 0

    def __call__(self, text: str, return_tensors: str) -> _Inputs:
        return _Inputs(input_ids=_Ids())

    def decode(self, ids: list[int], skip_special_tokens: bool) -> str:
        assert ids == [7, 8]  # the prompt's three ids are cut off
        return "m=t;f=main():i64{<0};\n```\ntrailing"

    def encode(self, code: str, add_special_tokens: bool) -> list[int]:
        return list(range(5))


class _Model:
    device = "cpu"

    def generate(self, **kw: Any) -> list[list[int]]:
        assert kw["max_new_tokens"] == 128
        return [[1, 2, 3, 7, 8]]


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> Any:
    torch: Any = types.ModuleType("torch")
    torch.no_grad, torch.float16 = _NoGrad, "float16"
    tf: Any = types.ModuleType("transformers")
    tf.AutoTokenizer = tf.AutoModelForCausalLM = object
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tf)
    spec = importlib.util.spec_from_file_location("space_app", APP)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # gradio's "moved" notices
        spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "_load_model", lambda: (_Model(), _Tokenizer()))
    return mod


def test_generate_through_the_page(app: Any) -> None:
    from gradio_client import Client

    _, url, _ = app.demo.launch(
        prevent_thread_lock=True, quiet=True, theme=gr.themes.Monochrome(),
        server_name="127.0.0.1",
    )
    try:
        client = Client(url, verbose=False)
        code, stats = client.predict("anything", 128, 0.4, api_name="/generate_toke")
        assert code == "m=t;f=main():i64{<0};"
        assert "| 5 |" in stats
        assert client.predict("  ", 128, 0.4, api_name="/generate_toke") == ("", "")
    finally:
        app.demo.close()


def test_main_block_passes_only_known_arguments() -> None:
    import inspect

    text = APP.read_text()
    assert "demo.launch(theme=" in text
    assert "theme" in inspect.signature(gr.Blocks.launch).parameters
