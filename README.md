# TinyStories Small Language Model
 
A 2.8M-parameter GPT-style language model built from scratch in PyTorch and trained on the [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) dataset. It comes with a Streamlit app that continues a story from your prompt.
 
This is a learning project: the goal was to understand every part of a language model, from tokenizer to text generation.
 
## What is inside
 
- A Byte Pair Encoding (BPE) tokenizer with an 8,000-token vocabulary, trained on the TinyStories training set
- Multi-head causal self-attention, feed-forward layers and transformer blocks written in PyTorch
- A training loop with AdamW and train/validation loss checks
- A Streamlit app with temperature and length controls
 
## Model
 
| Setting | Value |
|---|---|
| Parameters | 2,865,728 |
| Layers | 4 |
| Attention heads | 4 |
| Embedding size | 128 |
| Context length | 128 tokens |
| Vocabulary size | 8,000 |
 
## Training
 
| Setting | Value |
|---|---|
| Training stories | 2,119,489 (after removing 230 empty ones) |
| Training tokens | about 467M |
| Batch size | 32 |
| Optimizer | AdamW (learning rate 3e-4, weight decay 0.01) |
| Training steps | about 600 |
| Hardware | Tesla T4 GPU |
 
## Results
 
| Metric | Value |
|---|---|
| Initial loss | 9.16 |
| Final train loss | 3.81 |
| Final validation loss | 3.78 |
 
Losses are estimated on 20 random batches.
 
### Sample output
 
Prompt: `Once upon a time` (temperature 0.8)
 
> Once upon a time there was a time and listened. One day, there was a little girl named Bob went to play. The end.
 
The model has learned common story phrases and basic sentence shapes, but the stories are not yet coherent.
 
## Limitations and next steps
 
The model has seen only about 0.5% of the training tokens. Planned improvements:
 
- Train for many more steps, with learning-rate warmup and cosine decay
- Use mixed precision for faster training
- Share the token embedding and output weights
- Store tokens in a memory-mapped file to save RAM
 
## Run it locally
 
```bash
git clone https://github.com/Pratham4644/TinyStories-_SLM.git
cd TinyStories-_SLM
pip install torch streamlit tokenizers==0.23.3
streamlit run app.py
```
 
## Files
 
| File | Purpose |
|---|---|
| `slm-new.ipynb` | Data preparation, tokenizer, model and training |
| `app.py` | Streamlit story generator |
| `tinystories_bpe.json` | Trained tokenizer |
| `tinystories_checkpoint.pt` | Trained model weights |
 
## Credits
 
Based on the "build a small language model from scratch" walkthrough by Dr. Raj Dandekar (Vizuara AI Labs), which is inspired by Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT).
 
