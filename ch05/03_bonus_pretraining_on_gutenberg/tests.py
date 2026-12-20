# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

# File for internal use (unit tests)

from pathlib import Path
import os
import subprocess
import sys
import types


def test_debug_argument():
    import pytest
    from pretraining_simple import parse_args

    assert parse_args([]).debug is False
    assert parse_args(["--debug"]).debug is True
    with pytest.raises(SystemExit):
        parse_args(["--debug", "false"])


def test_pretraining():

    sequence = "a b c d"
    repetitions = 1000
    content = sequence * repetitions

    folder_path = Path("gutenberg") / "data"
    file_name = "repeated_sequence.txt"

    os.makedirs(folder_path, exist_ok=True)

    with open(folder_path/file_name, "w") as file:
        file.write(content)

    result = subprocess.run(
        [sys.executable, "pretraining_simple.py", "--debug"],
        capture_output=True, text=True
    )
    print(result.stdout)
    assert "Maximum GPU memory allocated" in result.stdout


def test_checkpoints_follow_save_ckpt_freq(tmp_path):

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    # In debug mode this input takes exactly 60 updates, ending on a checkpoint.
    (data_dir / "repeated_sequence.txt").write_text("a b c d" * 900, encoding="utf-8")

    script = Path(__file__).with_name("pretraining_simple.py")
    subprocess.run(
        [sys.executable, str(script), "--debug", "--data_dir", str(data_dir),
         "--output_dir", str(tmp_path), "--save_ckpt_freq", "20"],
        cwd=tmp_path, check=True
    )

    saved_steps = [
        int(path.stem.split("_")[-1]) for path in tmp_path.glob("model_pg_*.pth")
        if path.stem != "model_pg_final"
    ]
    assert sorted(saved_steps) == [20, 40, 60]


def test_combine_files_skips_empty_books(tmp_path, monkeypatch):

    # The cleanup module comes from the separately cloned gutenberg repository
    for name in ("gutenberg", "gutenberg.src", "gutenberg.src.cleanup"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["gutenberg.src.cleanup"].strip_headers = lambda text: text
    from prepare_dataset import combine_files

    def combine(name, *books):
        paths = []
        for i, book in enumerate(books):
            paths.append(tmp_path / f"{name}_{i}.txt")
            paths[-1].write_text(book, encoding="utf-8")
        num_files = combine_files(paths, str(tmp_path / name), max_size_mb=1)
        return num_files, [path.read_text(encoding="utf-8") for path in sorted((tmp_path / name).iterdir())]

    large_book = "a" * (1024 * 1024 + 1)

    assert combine("empty_book", "first", "", "last") == (1, ["first<|endoftext|>last"])
    assert combine("large_first_book", large_book, "last") == (2, [large_book, "last"])
    assert combine("no_books") == (0, [])
