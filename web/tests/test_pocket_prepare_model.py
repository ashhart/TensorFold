"""prepare_model.py: what it changes in a GGUF file, what it leaves alone, and what it refuses."""

import importlib.util
import re
import struct
from pathlib import Path

import pytest

POCKET = Path(__file__).parent.parent / "pocket"
spec = importlib.util.spec_from_file_location("pocket_prepare_model", POCKET / "prepare_model.py")
prepare_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_model)


def text(value):
    return struct.pack("<Q", len(value)) + value


def number(key, value):
    return text(key) + struct.pack("<II", 4, value)


def gguf(entries, alignment=32):
    """A GGUF file with these metadata entries and one tensor of eight numbered bytes."""
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(entries)) + b"".join(entries)
    head += text(b"t.weight") + struct.pack("<IQIQ", 1, 2, 0, 0)
    return head + bytes(-len(head) % alignment) + bytes(range(8))


WORDS = text(b"tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + text(b"a") + text(b"bc")
TEMPLATE = text(b"tokenizer.chat_template") + struct.pack("<I", 8) + text(prepare_model.TEMPLATE.encode())


@pytest.mark.parametrize("alignment", [32, 64])
def test_drops_unset_ids_and_replaces_the_template(alignment):
    keep = [number(b"tokenizer.ggml.eos_token_id", 2), WORDS, number(b"general.alignment", alignment)]
    old = text(b"tokenizer.chat_template") + struct.pack("<I", 8) + text(b"{{ old }}")
    unset = number(b"tokenizer.ggml.padding_token_id", 0xFFFFFFFF)
    prepared = prepare_model.prepare(gguf([old, *keep, unset], alignment))
    assert prepared == gguf([*keep, TEMPLATE], alignment)
    assert prepare_model.prepare(prepared) == prepared


def test_the_page_and_the_script_agree_on_the_template():
    source = (POCKET / "gguf.js").read_text(encoding="utf-8")
    assert re.search(r'PASSTHROUGH_TEMPLATE = "(.*)"', source).group(1) == prepare_model.TEMPLATE


@pytest.mark.parametrize(
    "data",
    [b"", b"<!doctype html>", gguf([])[:20], gguf([WORDS])[:70], b"GGUF" + struct.pack("<IQQ", 2, 0, 0)],
)
def test_refuses_what_is_not_a_whole_gguf_v3_file(data):
    with pytest.raises(ValueError):
        prepare_model.prepare(data)


def test_a_failed_run_leaves_the_old_file(tmp_path, monkeypatch, capsys):
    source, output = tmp_path / "bad.gguf", tmp_path / "pocket.gguf"
    source.write_bytes(b"not a model")
    output.write_bytes(b"old")
    monkeypatch.setattr("sys.argv", ["prepare_model.py", "--source", str(source), "--output", str(output)])
    assert prepare_model.main() == 1
    assert "not a GGUF version 3 file" in capsys.readouterr().err
    source.write_bytes(gguf([WORDS]))
    assert prepare_model.main() == 0
    assert output.read_bytes() == gguf([WORDS, TEMPLATE])
    assert sorted(path.name for path in tmp_path.iterdir()) == ["bad.gguf", "pocket.gguf"]
