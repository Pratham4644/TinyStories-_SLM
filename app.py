import math
import torch
import torch.nn as nn
import streamlit as st
from tokenizers import Tokenizer

# ---------------------------------------------------------
# 1. Model Architecture (copied from your notebook)
# ---------------------------------------------------------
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
        logits = self.head(x)
        return logits


# ---------------------------------------------------------
# 2. Load Model & Tokenizer (cached so it loads only once)
# ---------------------------------------------------------
@st.cache_resource
def load_assets():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = Tokenizer.from_file("tinystories_bpe.json")
    eos_id = tokenizer.token_to_id("[EOS]")

    checkpoint = torch.load("tinystories_checkpoint.pt", map_location=device, weights_only=True)
    model = GPT(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=checkpoint["embedding_dim"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"],
        block_size=checkpoint["block_size"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, tokenizer, eos_id, checkpoint["block_size"], device


@torch.no_grad()
def generate_story(model, tokenizer, eos_id, block_size, device, prompt, max_new_tokens, temperature):
    ids = tokenizer.encode(prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits = model(idx_cond)
        logits = logits[:, -1, :] / temperature
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, next_token), dim=1)
        if next_token.item() == eos_id:
            break

    return tokenizer.decode(idx[0].tolist())


# ---------------------------------------------------------
# 3. Streamlit UI
# ---------------------------------------------------------
st.set_page_config(page_title="TinyStories SLM", page_icon="📖")
st.title("TinyStories SLM Generator")
st.caption("2.8M-parameter GPT trained from scratch on TinyStories")

model, tokenizer, eos_id, block_size, device = load_assets()

prompt = st.text_area("Starting prompt", value="Once upon a time", height=80)

col1, col2 = st.columns(2)
with col1:
    max_new_tokens = st.slider("Max new tokens", min_value=20, max_value=300, value=100, step=10)
with col2:
    temperature = st.slider("Temperature", min_value=0.1, max_value=1.5, value=0.8, step=0.1)

if st.button("Generate Story", type="primary"):
    if not prompt.strip():
        st.warning("Please enter a prompt.")
    else:
        with st.spinner("Generating..."):
            story = generate_story(
                model, tokenizer, eos_id, block_size, device,
                prompt, max_new_tokens, temperature
            )
        st.subheader("Generated Story")
        st.write(story)