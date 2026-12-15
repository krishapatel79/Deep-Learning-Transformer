# Deep Learning Practical Report 6 (PR 6): Opening the Transformer

**Attention, Encoder, Decoder, and Inference with Pretrained Hugging Face Models**

This repository contains the complete implementation, from-scratch NumPy derivations, real-model inspections, visualizations, and empirical limitation benchmarks for **Practical Report 6 (PR 6)**. No model training or fine-tuning is performed — the goal is to open pretrained Transformer models from the Hugging Face Hub, verify their internal matrix equations against NumPy implementations, and measure their real-world strengths and limitations.

---

## Models & Dataset Used

| Component | Exact Hugging Face Hub ID | Architecture Family | Specs | Role in Project |
|---|---|---|---|---|
| **Encoder (Sentiment)** | `distilbert-base-uncased-finetuned-sst-2-english` | Encoder-only | 6 layers, 12 heads, `dim=768`, 66.96M params | Sentiment pipeline, tokenization, Q/K/V verification, head inspection, learned positions, LayerNorm, IMDB evaluation, forward-pass timing |
| **Encoder (MLM)** | `distilbert-base-uncased` | Encoder-only | 6 layers, 12 heads, `dim=768` | Bidirectional `fill-mask` demonstration (Task 4.4) |
| **Decoder** | `gpt2` | Decoder-only | 12 layers, 12 heads, `dim=768` | Causal self-attention mask check, manual autoregressive greedy loop, 5 decoding strategies, KV-cache timing, factual hallucination check |
| **Encoder-Decoder** | `t5-small` | Encoder-decoder | 6+6 layers, 8 heads, relative position biases | English-to-French translation, paragraph summarization, cross-attention alignment heatmap, `text_toolkit()` |
| **Dataset** | `stanfordnlp/imdb` (`test` split, `seed=42`, first 200) | Binary Movie Reviews | 104 Negative (0), 96 Positive (1) | Zero-shot sentiment evaluation & truncation study (`datasets 5.2.0` + `huggingface_hub 2.4.0` requires the `namespace/name` form `stanfordnlp/imdb`) |

---

## Core Transformer Concepts Explained

### 1. Self-Attention
Self-attention computes contextual token representations by projecting every input token into three vectors: a **Query ($Q$)** representing what information a token is seeking, a **Key ($K$)** representing what attributes a token exposes, and a **Value ($V$)** carrying its content. Each token takes a weighted sum of all Value vectors across the sequence, where weights come from scaled dot-product compatibility $\text{softmax}(Q K^\top / \sqrt{d_k})$. Unlike recurrent networks that read one token at a time, self-attention processes all tokens simultaneously in parallel, and dividing by $\sqrt{d_k}$ prevents large-dimension dot products from saturating softmax into vanishing-gradient regimes. Recomputing DistilBERT Layer 0 Head 0 from its raw `q_lin` and `k_lin` projections matched Hugging Face's internal `attentions[0][0, 0]` to **`2.867e-08`** (`np.allclose(..., atol=1e-4)` = `True`).

### 2. Multi-Head Attention
A single attention map forces syntactic, positional, and semantic dependencies to compete inside one probability distribution per query token. Multi-head attention splits the residual stream width ($d_{\text{model}} = 768$ in DistilBERT) across $h = 12$ parallel heads of width $d_k = 64$, giving each head independent $W_Q, W_K, W_V$ projections before concatenating and mixing their outputs through `out_lin`. Inspecting `"The animal did not cross the street because it was too tired."` revealed distinct head roles across layers, including previous-token diagonals (`L0 H2`), `[CLS]`/`[SEP]` anchors (`L0 H9`, `L4 H9`), self-attention diagonals (`L1 H6`), and pronoun coreference linking `'it'` to `'animal'` (`L4 H0`).

### 3. Positional Encoding
Because self-attention is permutation-equivariant (shuffling input rows simply yields the exact same output rows in the shuffled order), Transformers require explicit positional signals. The original Transformer assigns deterministic multi-frequency sine and cosine coordinates so each position receives a unique vector and relative offsets remain linear rotations — adding sinusoidal `PE` to identical word vectors at positions `3` and `20` dropped cosine similarity from `1.0000` to `0.8261`. By contrast, DistilBERT and GPT-2 **learn** fixed-length position embedding lookup tables (`512` and `1024` positions respectively, creating hard context limits), whereas T5 uses **relative position biases** added directly to attention logits.

### 4. Layer Normalization
Layer Normalization normalizes every token vector independently across its **feature dimension** (`axis=-1`), computing zero-mean, unit-variance activations followed by learned per-feature scale ($\gamma$) and shift ($\beta$) parameters. Unlike Batch Normalization (which normalizes each feature across the batch dimension and breaks down at small batch sizes or when sequences contain `[PAD]` filler), LayerNorm has zero batch-size dependence and ensures padding tokens never corrupt real-token statistics. Our NumPy `layer_norm_np()` matched `torch.nn.LayerNorm(8)` within **`2.38e-07`**.

### 5. Masked Attention
Transformers use two distinct masking mechanisms inside attention logits *before* softmax (adding $-\infty$ so $\exp(-\infty) = 0$ removes masked keys from the softmax denominator while preserving row normalization to `1.0`). **Padding masks** zero out `[PAD]` columns in batched inputs (`0.000e+00` attention weight on padding positions in DistilBERT), whereas **causal masks** zero out the strictly upper triangle so an autoregressive decoder cannot peek at future tokens. Comparing DistilBERT's bidirectional attention (`0.3991` max above diagonal) against GPT-2 Layer 11 Head 8 (`0.000e+00` max above diagonal) visually and numerically confirms strict left-to-right causality.

### 6. Cross-Attention
Encoder-decoder architectures such as T5 link source understanding to target generation through **cross-attention**, where **Queries ($Q$)** originate from the decoder's hidden states while **Keys ($K$)** and **Values ($V$)** come from the encoder's final contextual representations. This generalizes classic Luong RNN attention into parallel multi-head dot-product attention, letting each generated French word dynamically attend to relevant English source words — as seen in `t5-small` where `'petite'` aligned strongest with `'small'` (`0.27`) and `'maison'` attended strongly to `'house'` (`0.26`).

### 7. Inference
Autoregressive decoder inference generates **one token per step**, reading the prefix, picking a next token from `logits[:, -1, :]`, appending it to `input_ids`, and repeating — verified by matching a 20-step manual greedy loop in GPT-2 token-for-token against `model.generate(do_sample=False)`. Decoding choices (`greedy`, `beam search`, `temperature`, `top-k`, and `top-p`) trade determinism for diversity, while **KV-caching** (`use_cache=True`) reuses immutable past Key/Value tensors instead of recomputing them at every step, yielding a **`2.76x` speedup** on CPU (`3.759 s` vs `10.374 s` for 100 new tokens).

---

## Visual Highlights

| Scratch Attention & Real Heads | Positional Encoding & Causal Mask |
|---|---|
| ![Attention Heads](plots/attention_heads.png)<br>*Figure 1: Six DistilBERT attention heads showing previous-token, `[CLS]`/`[SEP]`, self-diagonal, and `'it' -> 'animal'` coreference patterns.* | ![Bidirectional vs Causal](plots/causal_mask.png)<br>*Figure 2: DistilBERT bidirectional attention (left) contrasted with GPT-2's strictly lower-triangular causal attention mask (right).* |

| Cross-Attention Alignment | Empirical Disadvantages |
|---|---|
| ![T5 Cross-Attention](plots/cross_attention.png)<br>*Figure 3: `t5-small` last-layer averaged cross-attention aligning French target tokens (`maison`, `petite`) with English source tokens (`house`, `small`).* | ![Truncation Accuracy](plots/truncation_accuracy.png)<br>*Figure 4: Zero-shot IMDB accuracy rises from `75.0%` (`64` tokens) to `87.0%` (`512` tokens) as evaluation time increases from `5.99 s` to `43.00 s`.* |

![Forward-Pass Scaling](plots/time_vs_length.png)
*Figure 5: DistilBERT single forward-pass CPU latency (`31.48 ms` at 32 tokens to `267.22 ms` at 512 tokens), tracking linear growth at short lengths before curving above the small-size linear trend as $O(N^2)$ attention grows toward 512 tokens.*

---

## Evaluation Results & Measured Disadvantages

### Zero-Shot IMDB Sentiment Evaluation (200 Test Reviews, `max_length=512`)
Evaluated `distilbert-base-uncased-finetuned-sst-2-english` with **no IMDB fine-tuning**:
- **Accuracy:** `87.00%` | **Precision:** `88.89%` | **Recall:** `83.33%` | **F1 Score:** `0.8602`
- **Confusion Matrix** (`[Neg, Pos]`): `[[94, 10], [16, 80]]`

### Measured Disadvantage 1 — Context Window Truncation Loss
- **18 / 200 reviews (9.0%)** exceeded `512` WordPiece tokens (up to `1,453` tokens) and lost trailing text even at DistilBERT's maximum length.

| `max_length` | Accuracy | Precision | Recall | F1 | Eval Time (s) |
|---|---|---|---|---|---|
| `64` | `75.00%` | `0.7674` | `0.6875` | `0.7253` | `5.99` |
| `128` | `77.50%` | `0.7576` | `0.7812` | `0.7692` | `10.37` |
| `256` | `84.00%` | `0.8636` | `0.7917` | `0.8261` | `21.22` |
| `512` | `87.00%` | `0.8889` | `0.8333` | `0.8602` | `43.00` |

### Measured Disadvantage 2 — Sequence-Length Cost & Generative Hallucination
- **Single-pass CPU latency (`batch_size=1`, 10-run mean):** `31.48 ms` (`32`), `44.76 ms` (`64`), `75.99 ms` (`128`), `125.84 ms` (`256`), `267.22 ms` (`512`). While small lengths (`32–128`) look roughly linear due to fixed overhead and linear projection FLOPs, latency bends above the small-size linear trend by `512` tokens (`267.22 ms`).
- **Hallucination check (GPT-2 greedy, 30 new tokens):** **0 / 3 factual prompts correct** (`Wrong` on Australia's capital, *Pride and Prejudice*'s author, and the telephone's inventor), confirming that ungrounded generative language models produce fluent text without factual reliability.

### Mini Application (`text_toolkit`)
`text_toolkit(text)` combines DistilBERT sentiment classification, `t5-small` summarization (`max_length=60`), and `t5-small` English-to-French summary translation, tested cleanly across 3 real passages (`Movie Review`: `POSITIVE 0.9996`, `Tech News Paragraph`: `POSITIVE 0.9895`, `Student Passage`: `POSITIVE 0.9654`) plus graceful handling of empty/whitespace inputs (`status="empty_input"`) and `>512`-token passages (`status="truncated"`).

---

## Repository Structure & Reproduction

```text
DL_PR6/
├── DL_PR6.ipynb          # Complete executed notebook (Tasks 1-6, 83 cells, 0 errors)
├── DL_PR6.html           # Clean HTML export of the executed notebook
├── requirements.txt      # Exact package versions used
├── README.md             # Project documentation & results
├── .gitignore            # Cache/checkpoint exclusions
└── plots/                # All 14 generated figures (including the 7 required named plots)
```

### How to Run Locally
```bash
pip install -r requirements.txt
jupyter notebook DL_PR6.ipynb
```
*(In `transformers 5.27.1`, legacy `pipeline('translation_en_to_fr')` and `pipeline('summarization')` strings were removed from the registry, so Task 5.3 and Task 6.5 automatically fall back to `T5ForConditionalGeneration.generate()` with T5 prefixes for full compatibility across `transformers` v4 and v5.)*

---

## Project Explanation Video
Project explanation video intentionally excluded as instructed.
