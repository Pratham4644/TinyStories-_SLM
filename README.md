# Build a Small Language Model (SLM) From Scratch

This is the story of building a small language model from zero: choose a tight dataset, turn stories into tokens, teach a GPT-style network to predict the next token, then let it write new stories of its own.

Dr. Raj Dandekar (MIT PhD, co-founder of Vizuara AI Labs) walks through the full path with whiteboard intuition and Google Colab code, inspired by Andrej Karpathy's nanoGPT.

## Why a small model can still tell a story

Large models grow by scale. GPT-3 is about 175 billion parameters, and GPT-4 is often described as around 1 trillion. A small language model takes the opposite bet: keep the network focused, often in the 10 million to 30 million parameter range, and train it on a narrow, high-signal dataset.

That is enough for the model to learn grammar, sentence flow, and the shape of a domain. It will not know the whole internet. It can still write coherent text inside the world it was trained on.

The pipeline is simple to name and rich to build:

1. Choose and prepare the dataset
2. Preprocess and tokenize the text
3. Design the model architecture
4. Set up the training loop
5. Pre-train the model
6. Run inference and generate new stories

## Part 1: The dataset — TinyStories

The training world is TinyStories, a 2023 dataset of short stories written in language a 3- to 4-year-old child can follow. The vocabulary is small, the plots are simple, and the sentences stay clear. That is the point. A tiny model does not need the whole web. It needs many clean examples of how English stories begin, move, and end.

On Hugging Face, TinyStories has about 2.12 million training stories and roughly 20,000 to 22,000 validation stories. The model starts with no knowledge of English. From these stories alone, it must learn two things at once:

- **Form:** how to write grammatical sentences
- **Meaning:** how to keep a short story coherent from start to finish

A typical TinyStories tale is small enough to hold in one glance: a child, an animal, a lost toy, a kind helper, a happy ending. That simplicity is what makes the later training story possible.

## Part 2: Turning stories into tokens

A language model never sees raw paragraphs. It sees numbers. The workflow has three stages: an input block, a processor block, and an output block. Preprocessing is the bridge from story text to the processor.

Tokenization splits text into pieces and maps each piece to an ID. This project uses Byte Pair Encoding, a subword method: common words stay whole, rare words break into smaller units. In the lecture pipeline, that conversion is done with `tiktoken` and GPT-2's BPE vocabulary.

The token IDs are then written to disk instead of being kept entirely in RAM. Stories are tokenized in batches, merged, and stored as `train.bin` and `validation.bin`. Those files are read with NumPy memory mapping (`np.memmap`), so training can stream data without overloading memory.

## Part 3: Learning to predict the next token

The training task is next-token prediction. Given a sequence, the model guesses what token comes next. The loss compares that guess with the true next token.

Training examples are cut with a context window called `block_size`, for example 128 tokens. For each window, the input `X` is the sequence, and the target `Y` is the same sequence shifted by one position. Batches of these pairs are fed to the model together.

The model returns logits for every position in the batch. Those logits are flattened to shape `(batch * block_size, vocab_size)`, and the targets are flattened to match. Cross-entropy, also called negative log-likelihood, then scores how well the predicted distributions match the true token IDs.

In story terms: the model reads "Once upon a time there was a little" and is trained to put high probability on the next word, such as "girl" or "dog", rather than a random token.

## Part 4: The architecture that reads a story

Token IDs first become dense token embeddings. Positional embeddings are added so the model knows not only *which* token it saw, but *where* that token sits in the sequence. Word order matters in a story: "the dog chased the cat" is not the same event as "the cat chased the dog".

Causal multi-head attention is the core of the reader. Each token is projected into Query, Key, and Value matrices. Attention scores are computed as scaled dot products:

`Q @ K^T / sqrt(d_k)`

A causal mask then writes `-inf` above the diagonal, so a token cannot look at future tokens. Softmax turns the masked scores into weights, and those weights mix the Value vectors into context-aware representations. Each head can follow a different thread: who is acting, what object is in play, how the sentence is likely to end.

Transformer blocks stack this machinery. A block applies layer normalization, causal attention, and a feed-forward MLP, with residual connections so information can flow cleanly through depth. Trainable weights are initialized carefully, for example from a normal distribution with standard deviation 0.02, so early training stays stable.

## Part 5: Training the storyteller

Pre-training is the long practice loop. The model sees batch after batch of TinyStories windows, predicts the next token, measures loss, and updates its weights.

The lecture setup uses:

- the AdamW optimizer
- a learning-rate schedule with linear warmup and cosine decay
- mixed precision (`autocast`) for faster GPU training
- gradient accumulation, with settings such as batch size 32 and block size 128

On an A100 GPU, about 20,000 iterations can take roughly 30 to 35 minutes. A T4 GPU takes longer. For stronger story quality, it is worth experimenting with 30,000 to 60,000 iterations. Early in training the output is broken fragments. Later, the same prompt starts to produce a beginning, a middle, and an ending.

## Part 6: Inference — writing a new story

After training, the weights stay frozen. Generation is autoregressive:

1. Start from a prompt, such as "Once upon a time"
2. Predict the next-token logits
3. Sample or choose a token and decode it back to text
4. Append that token to the prompt
5. Repeat until the story ends or the length limit is reached

This is how a trained SLM becomes a story generator. Give it a first line, and it continues in the TinyStories style it learned.

## Part 7: The same recipe beyond children's stories

The method is not limited to TinyStories. A small model can be adapted to a narrow domain, such as healthcare Q&A, an automotive assistant, or a specialized conversational tool, if the dataset is curated and scoped to that task.

The story stays the same: pick a focused world, tokenize it cleanly, train a compact GPT to predict the next token, then generate inside that world.
