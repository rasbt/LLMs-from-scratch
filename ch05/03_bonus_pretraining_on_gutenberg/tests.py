# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

# File for internal use (unit tests)

from pathlib import Path
import os
import subprocess
import sys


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


def test_eta_covers_all_epochs(tmp_path, monkeypatch, capsys):
    import torch
    import pretraining_simple as script

    clock = {"now": 0}

    def read_text_file(path):
        clock["now"] += 3600  # Each book takes one hour
        return ""

    monkeypatch.setattr(script.time, "time", lambda: clock["now"])
    monkeypatch.setattr(script, "all_files", ["book_1.txt", "book_2.txt"], raising=False)
    monkeypatch.setattr(script, "total_files", 2, raising=False)
    monkeypatch.setattr(script, "GPT_CONFIG_124M", {"context_length": 1}, raising=False)
    monkeypatch.setattr(script, "read_text_file", read_text_file)
    monkeypatch.setattr(script, "create_dataloaders", lambda *args, **kwargs: ([], []))

    script.train_model_simple(
        torch.nn.Linear(1, 1), optimizer=None, device="cpu", n_epochs=2,
        eval_freq=1, eval_iter=1, print_sample_iter=1, start_context="",
        output_dir=tmp_path, save_ckpt_freq=1, tokenizer=None
    )

    etas = [line.split(": ")[1] for line in capsys.readouterr().out.splitlines() if line.startswith("ETA")]
    assert etas == ["3h 0m 0s", "2h 0m 0s", "1h 0m 0s", "0h 0m 0s"]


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
