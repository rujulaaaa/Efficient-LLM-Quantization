"""Math calibration data, formatted the way the model sees it at evaluation.

The leaderboard runs with thinking enabled, so each sample is a chat prompt
followed by a long reasoning trace rather than plain text.
"""

from __future__ import annotations

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

THINK_OPEN = "<think>"


def _split_messages(messages: list[dict]) -> tuple[str, str] | None:
    user = next((m["content"] for m in messages if m["role"] == "user"), None)
    assistant = next((m["content"] for m in messages if m["role"] == "assistant"), None)
    if not user or not assistant:
        return None
    return user, assistant


def format_sample(tokenizer, user: str, assistant: str) -> str:
    """Render one conversation with the model's own template, thinking on."""
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )
    # The template may already open the think block; do not open it twice.
    if prompt.rstrip().endswith(THINK_OPEN) and assistant.lstrip().startswith(THINK_OPEN):
        assistant = assistant.lstrip()[len(THINK_OPEN) :].lstrip("\n")
    return prompt + assistant


def load_token_counts(
    tokenizer, dataset_name: str, data_file: str, num_rows: int, vocabulary: int
) -> torch.Tensor:
    """Count how often each token id occurs in the first ``num_rows`` samples."""
    path = hf_hub_download(dataset_name, data_file, repo_type="dataset")
    column = pq.read_table(path, columns=["messages"]).column("messages")

    counts = torch.zeros(vocabulary, dtype=torch.long)
    for row in range(min(num_rows, len(column))):
        parts = _split_messages(column[row].as_py())
        if parts is None:
            continue
        ids = tokenizer(format_sample(tokenizer, *parts), add_special_tokens=False)["input_ids"]
        counts += torch.bincount(torch.tensor(ids), minlength=vocabulary)
    return counts


def load_token_sequences(
    tokenizer,
    dataset_name: str,
    data_file: str,
    num_samples: int,
    seq_len: int,
    seed: int,
    skip: int = 0,
) -> list[torch.Tensor]:
    """Return ``num_samples`` token tensors of shape ``[1, <=seq_len]``.

    Reads one fixed parquet shard in a seeded order, so the calibration set is
    exactly reproducible. ``skip`` drops the first accepted samples, which gives
    a held-out set that does not overlap the calibration samples.
    """
    path = hf_hub_download(dataset_name, data_file, repo_type="dataset")
    column = pq.read_table(path, columns=["messages"]).column("messages")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(column), generator=generator).tolist()

    sequences: list[torch.Tensor] = []
    accepted = 0
    for row in order:
        parts = _split_messages(column[row].as_py())
        if parts is None:
            continue
        text = format_sample(tokenizer, *parts)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"][:seq_len]
        if len(ids) < seq_len // 4:
            continue

        accepted += 1
        if accepted <= skip:
            continue
        sequences.append(torch.tensor(ids, dtype=torch.long).unsqueeze(0))
        if len(sequences) == num_samples:
            return sequences

    raise RuntimeError(
        f"{data_file} yielded {len(sequences)} usable samples, needed {num_samples}"
    )
