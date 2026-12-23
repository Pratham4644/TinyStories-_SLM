"""Evaluate the TinyStories SLM on held-out validation stories.

Reports next-token loss, perplexity, and accuracy. Lower loss / perplexity
and higher accuracy mean the model predicts TinyStories text more reliably.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer
from tqdm import tqdm


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, num_heads, block_size):
        super().__init__()
        assert embedding_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.proj = nn.Linear(embedding_dim, embedding_dim)
        self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        Q = Q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        output = weights @ V

        output = output.transpose(1, 2).contiguous()
        output = output.view(B, T, C)
        output = self.proj(output)
        return output


class FeedForward(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),
            nn.GELU(),
            nn.Linear(embedding_dim * 4, embedding_dim),
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self, embedding_dim, num_heads, block_size):
        super().__init__()
        self.attention = MultiHeadAttention(embedding_dim, num_heads, block_size)
        self.feed_forward = FeedForward(embedding_dim)
        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        x = x + self.attention(self.ln1(x))
        x = x + self.feed_forward(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, embedding_dim, num_heads, num_layers, block_size):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position_embedding = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.Sequential(
            *[TransformerBlock(embedding_dim, num_heads, block_size) for _ in range(num_layers)]
        )
        self.ln = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size)

    def forward(self, x):
        B, T = x.shape
        positions = torch.arange(T, device=x.device)
        x = self.token_embedding(x) + self.position_embedding(positions)
        x = self.blocks(x)
        x = self.ln(x)
        return self.head(x)


def load_model(checkpoint_path: Path, device: str):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = GPT(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=checkpoint["embedding_dim"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"],
        block_size=checkpoint["block_size"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def build_validation_tokens(tokenizer: Tokenizer, max_stories: int | None) -> tuple[torch.Tensor, int]:
    dataset = load_dataset("roneneldan/TinyStories", split="validation")
    eos_id = tokenizer.token_to_id("[EOS]")
    token_ids: list[int] = []
    kept = 0

    for row in dataset:
        text = row["text"].strip()
        if not text:
            continue
        token_ids.extend(tokenizer.encode(text).ids)
        token_ids.append(eos_id)
        kept += 1
        if max_stories is not None and kept >= max_stories:
            break

    if len(token_ids) < 2:
        raise RuntimeError("Validation split produced too few tokens to evaluate.")

    return torch.tensor(token_ids, dtype=torch.long), kept


@torch.inference_mode()
def evaluate(model, tokens, block_size, batch_size, device):
    n_windows = (len(tokens) - 1) // block_size
    if n_windows == 0:
        raise RuntimeError("Not enough validation tokens for one full context window.")

    total_loss = 0.0
    total_tokens = 0
    top1_correct = 0
    top5_correct = 0

    starts = list(range(0, n_windows * block_size, block_size))
    for batch_start in tqdm(range(0, len(starts), batch_size), desc="Evaluating"):
        batch_starts = starts[batch_start : batch_start + batch_size]
        x = torch.stack([tokens[i : i + block_size] for i in batch_starts]).to(device)
        y = torch.stack([tokens[i + 1 : i + block_size + 1] for i in batch_starts]).to(device)

        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="sum",
        )

        preds = logits.argmax(dim=-1)
        top5 = logits.topk(5, dim=-1).indices
        n = y.numel()

        total_loss += loss.item()
        total_tokens += n
        top1_correct += (preds == y).sum().item()
        top5_correct += (top5 == y.unsqueeze(-1)).any(dim=-1).sum().item()

    mean_loss = total_loss / total_tokens
    return {
        "windows": n_windows,
        "tokens_scored": total_tokens,
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        "top1_accuracy": top1_correct / total_tokens,
        "top5_accuracy": top5_correct / total_tokens,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the TinyStories SLM.")
    parser.add_argument("--checkpoint", default="tinystories_checkpoint.pt")
    parser.add_argument("--tokenizer", default="tinystories_bpe.json")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--max-stories",
        type=int,
        default=None,
        help="Optional cap on validation stories. Default uses the full split.",
    )
    parser.add_argument("--output", default="eval_results.json")
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = Tokenizer.from_file(args.tokenizer)
    model, checkpoint = load_model(Path(args.checkpoint), device)
    tokens, story_count = build_validation_tokens(tokenizer, args.max_stories)

    metrics = evaluate(
        model=model,
        tokens=tokens,
        block_size=checkpoint["block_size"],
        batch_size=args.batch_size,
        device=device,
    )

    vocab_size = checkpoint["vocab_size"]
    results = {
        "checkpoint": args.checkpoint,
        "step": checkpoint.get("step"),
        "device": device,
        "parameters": sum(p.numel() for p in model.parameters()),
        "vocab_size": vocab_size,
        "block_size": checkpoint["block_size"],
        "validation_stories": story_count,
        "validation_tokens": int(tokens.numel()),
        "random_baseline_loss": math.log(vocab_size),
        "random_baseline_perplexity": float(vocab_size),
        **metrics,
    }

    Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nTinyStories SLM evaluation")
    print(f"Device:                 {results['device']}")
    print(f"Checkpoint step:        {results['step']}")
    print(f"Validation stories:     {results['validation_stories']}")
    print(f"Tokens scored:          {results['tokens_scored']}")
    print(f"Validation loss:        {results['loss']:.4f}")
    print(f"Validation perplexity:  {results['perplexity']:.2f}")
    print(f"Top-1 accuracy:         {results['top1_accuracy'] * 100:.2f}%")
    print(f"Top-5 accuracy:         {results['top5_accuracy'] * 100:.2f}%")
    print(f"Random baseline ppl:    {results['random_baseline_perplexity']:.0f}")
    print(f"Saved results to:       {args.output}")


if __name__ == "__main__":
    main()
