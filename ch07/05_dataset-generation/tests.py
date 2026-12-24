# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

# File for internal use (unit tests)

import sys
import types
from pathlib import Path

import pytest

from llms_from_scratch.utils import import_definitions_from_notebook

ENTRIES = [
    {"instruction": "Name the author of 'Pride and Prejudice'.", "input": "", "output": "Jane Austen."},
    {"instruction": "Edit the following sentence for grammar.",
     "input": "He go to the park every day.", "output": "He goes to the park every day."},
]


@pytest.fixture
def notebook(monkeypatch):
    # Stub out openai so that the tests require neither the package nor an API key
    openai_stub = types.ModuleType("openai")
    openai_stub.OpenAI = None
    monkeypatch.setitem(sys.modules, "openai", openai_stub)
    return import_definitions_from_notebook(Path(__file__).resolve().parent, "reflection-gpt4.ipynb")


@pytest.mark.parametrize("reply", ["1. The answer is already good.", ""])
def test_reflect_responses_keeps_output_without_better_answer(notebook, monkeypatch, reply):
    monkeypatch.setattr(notebook, "run_chatgpt", lambda **kwargs: reply)

    assert notebook.reflect_responses(ENTRIES, client=None) == ENTRIES


def test_reflect_responses_uses_better_answer(notebook, monkeypatch):
    reply = "1. The answer is too short.\n2. [Better Answer] A longer answer. [End]"
    monkeypatch.setattr(notebook, "run_chatgpt", lambda **kwargs: reply)

    new_entries = notebook.reflect_responses(ENTRIES, client=None)

    assert new_entries == [{**entry, "output": "A longer answer."} for entry in ENTRIES]
