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


def test_interrupted_checkpoint_counts_completed_updates(tmp_path, monkeypatch):
    import torch
    import pretraining_simple as script

    model = torch.nn.Linear(1, 1)
    losses = iter([model.weight.sum(), model.weight.sum(), model.weight.sum()])

    def calc_loss_batch(*args):
        loss = next(losses, None)
        if loss is None:
            raise KeyboardInterrupt
        return loss

    batch = (torch.zeros(1, 1), torch.zeros(1, 1))
    monkeypatch.setattr(script, "all_files", ["book.txt"], raising=False)
    monkeypatch.setattr(script, "total_files", 1, raising=False)
    monkeypatch.setattr(script, "GPT_CONFIG_124M", {"context_length": 1}, raising=False)
    monkeypatch.setattr(script, "read_text_file", lambda path: "")
    monkeypatch.setattr(script, "create_dataloaders", lambda *args, **kwargs: ([batch] * 5, [batch]))
    monkeypatch.setattr(script, "calc_loss_batch", calc_loss_batch)
    monkeypatch.setattr(script, "evaluate_model", lambda *args: (0.0, 0.0))
    monkeypatch.setattr(script, "generate_and_print_sample", lambda *args: None)

    script.train_model_simple(
        model, torch.optim.SGD(model.parameters(), lr=0.1), "cpu", n_epochs=1,
        eval_freq=100, eval_iter=1, print_sample_iter=100, start_context="",
        output_dir=tmp_path, save_ckpt_freq=100, tokenizer=None
    )

    # Interrupted during the 4th update, so 3 updates are in the saved weights
    assert [path.name for path in tmp_path.iterdir()] == ["model_pg_3_interrupted.pth"]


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
