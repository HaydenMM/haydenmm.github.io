---
layout: post
title: "Memory Layers, Simplified"
date: 2026-12-08
author: Hayden Moore
excerpt: "A memory layer gives a language model a huge trainable lookup table that it reads only a few rows at a time — lots of storage for very little extra compute per token."
---

<script>
  window.MathJax = { tex: { inlineMath: [['\\(', '\\)']], displayMath: [['\\[', '\\]']] } };
</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>

## Why care about memory layers

*A memory layer gives a language model a huge trainable lookup table that it reads only a few rows at a time. The model gains a lot of storage without paying much more compute per token.*

Why explore this? As models scale, we run into hard limits on compute, memory and cost. In a normal (dense) model, every token pays for every parameter, so a bigger model means more work for every word it reads. We need ways to learn useful information whose cost does not keep growing with the model.

A memory layer is a trainable key-value table. For each token, the model looks up only the few rows whose keys match it best, and it learns those rows during training. This sparse access pattern gives us:

- **Extra capacity without extra FLOPs:** the table can grow very large while the work per token stays almost the same.
- **Knowledge that can be isolated:** a fact can live in a handful of specific rows instead of being spread across the whole network.
- **Dedicated room for facts:** part of the model is set aside purely for storing and retrieving knowledge.

## The lookup in plain math

*A memory layer finds the few rows that best match the current token, blends them, and adds the blend to what the model already knows.*

Picture a table with \\(N\\) rows. Row \\(i\\) has a key \\(k_i\\) (what the row is about) and a value \\(v_i\\) (what the row adds).

For each token, starting from its hidden state \\(h\\) (the vector the model carries for that token):

1. **Make a query.** A small learned layer turns \\(h\\) into a query vector, then normalizes it.

   $$q = \mathrm{BatchNorm}(W_q \, h)$$

2. **Score the keys.** Each key gets a score: its dot product with the query. A high score means a good match.

   $$s_i = q \cdot k_i$$

3. **Keep the top k.** Only the \\(k\\) best-scoring rows survive (\\(k\\) is small, for example 8 or 32). Call that set \\(I\\).

4. **Turn scores into weights.** A softmax over the \\(k\\) survivors gives weights that add up to 1.

   $$w_i = \frac{e^{s_i}}{\sum_{j \in I} e^{s_j}} \quad \text{for } i \in I$$

5. **Blend and add.** The output is the weighted sum of the chosen value rows. It is added to the token's hidden state, exactly where a feed-forward layer's output would go.

   $$m(h) = \sum_{i \in I} w_i \, v_i \qquad h \leftarrow h + m(h)$$

Real memory layers run several of these lookups side by side, called **heads**, each with its own query, and add their results. Our toy model uses 2 heads that each keep 8 rows, so every token reads 16 rows.

There is one catch. Step 2 compares the query with all \\(N\\) keys. With a million rows, that is a million dot products for every token, which defeats the purpose. The next section fixes this.

## The product-key trick

*Splitting every key into two halves lets the model find the best rows of an \\(n \times n\\) table by scoring only \\(2n + k^2\\) candidates instead of all \\(n^2\\) rows. This is what makes very large tables affordable.*

Here is how it works:

1. **Split the query** into a first half and a second half: \\(q = [q_1 ; q_2]\\).
2. **Store half-keys, not full keys.** Keep \\(n\\) first-half keys \\(a_0 \dots a_{n-1}\\) and \\(n\\) second-half keys \\(b_0 \dots b_{n-1}\\).
3. **Every pair is a row.** Gluing \\(a_i\\) to \\(b_j\\) makes one full key, so \\(2n\\) stored half-keys describe \\(n^2\\) rows. Row \\((i, j)\\) sits at position \\(i \times n + j\\) in the value table.
4. **The score splits too.** A row's score is the first half's score plus the second half's score:

   $$s_{ij} = q \cdot [a_i ; b_j] = q_1 \cdot a_i + q_2 \cdot b_j$$

The key fact: a row can only make the overall top \\(k\\) if its first half is in the top \\(k\\) of the first-half scores, *and* its second half is in the top \\(k\\) of the second-half scores. Why: if \\(a_i\\) is not in its top \\(k\\), then \\(k\\) other first halves beat it, and pairing each of them with the same \\(b_j\\) gives \\(k\\) rows that beat row \\((i, j)\\).

So the model scores the \\(n\\) first-half keys and keeps the best \\(k\\), does the same for the second half, adds up the \\(k \times k\\) pairs, and keeps the best \\(k\\) of those. Nothing better was skipped.

$$\underbrace{n}_{\text{first half}} + \underbrace{n}_{\text{second half}} + \underbrace{k^2}_{\text{pairs}} \quad \text{scores, instead of} \quad n^2$$

### A tiny worked example

Take \\(n = 4\\) half-keys per side (so 16 rows) and keep \\(k = 2\\). The query's halves score the half-keys like this:

| Half | Scores for keys 0, 1, 2, 3 | Best 2 |
|---|---|---|
| First half | 0.9, 0.1, 0.7, −0.2 | key 0 (0.9), key 2 (0.7) |
| Second half | −0.3, 0.8, 0.2, 0.5 | key 1 (0.8), key 3 (0.5) |

That leaves 2 × 2 = 4 candidate rows:

| Pair (i, j) | Row = 4i + j | Score |
|---|---|---|
| (0, 1) | 1 | 0.9 + 0.8 = 1.7 |
| (2, 1) | 9 | 0.7 + 0.8 = 1.5 |
| (0, 3) | 3 | 0.9 + 0.5 = 1.4 |
| (2, 3) | 11 | 0.7 + 0.5 = 1.2 |

Rows 1 and 9 win. The softmax of 1.7 and 1.5 gives weights of about 0.55 and 0.45, so the output is \\(0.55\,v_1 + 0.45\,v_9\\). The other 14 rows are never touched.

### What it saves at real sizes

| Table | Rows (n²) | Rows kept per head (k) | Scores with the trick (2n + k²) | Scores without it (n²) |
|---|---:|---:|---:|---:|
| Our toy model (n = 32) | 1,024 | 8 | 128 | 1,024 |
| A million-row table (n = 1,000) | 1,000,000 | 32 | 3,024 | 1,000,000 |

The saving grows with the table: 8× fewer scores for the toy, about 330× fewer for a million rows.

## What the model looks like

A memory model is an ordinary transformer in which some feed-forward layers are swapped for a memory layer. Here is the tiny model we use throughout, as PyTorch prints it:

```text
TinyLM(
  (tok): Embedding(485, 32)
  (pos): Embedding(16, 32)
  (blocks): ModuleList(
    (0): Block(
      (n1): RMSNorm()
      (attn): Attention(
        (wq): Linear(in_features=32, out_features=32, bias=False)
        (wk): Linear(in_features=32, out_features=32, bias=False)
        (wv): Linear(in_features=32, out_features=32, bias=False)
        (wo): Linear(in_features=32, out_features=32, bias=False)
      )
      (n2): RMSNorm()
      (ff): SwiGLU(
        (w1): Linear(in_features=32, out_features=32, bias=False)
        (w3): Linear(in_features=32, out_features=32, bias=False)
        (w2): Linear(in_features=32, out_features=32, bias=False)
      )
    )
    (1): Block(
      (n1): RMSNorm()
      (attn): Attention(
        (wq): Linear(in_features=32, out_features=32, bias=False)
        (wk): Linear(in_features=32, out_features=32, bias=False)
        (wv): Linear(in_features=32, out_features=32, bias=False)
        (wo): Linear(in_features=32, out_features=32, bias=False)
      )
      (n2): RMSNorm()
      (ff): HashingMemory(
        (values): EmbeddingBag(1024, 32, mode='sum')
        (query_proj): Sequential(
          (0): Linear(in_features=32, out_features=64, bias=True)
          (1): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
        )
      )
    )
  )
  (norm): RMSNorm()
  (out): Linear(in_features=32, out_features=485, bias=False)
)
```

The two blocks are identical except for their last part: block 0 ends in a normal feed-forward layer (`SwiGLU`), block 1 in a memory layer (`HashingMemory`).

### Reading it line by line

| Line | What it is | Learned numbers |
|---|---|---:|
| `tok: Embedding(485, 32)` | Turns each of the 485 words in the vocabulary into a vector of 32 numbers | 15,520 |
| `pos: Embedding(16, 32)` | Adds a vector for each position, for sentences up to 16 tokens long | 512 |
| `n1, n2: RMSNorm` | Rescales the vector before each sub-layer so numbers stay well behaved | 32 each |
| `attn: wq, wk, wv, wo` | Attention: lets each token pull in information from earlier tokens in the sentence | 4,096 per block |
| `ff: SwiGLU (w1, w3, w2)` | Block 0's feed-forward layer: every token goes through all of it | 3,072 |
| `values: EmbeddingBag(1024, 32, mode='sum')` | The memory table: 1,024 rows of 32 numbers; `mode='sum'` means it returns the weighted sum of the chosen rows | 32,768 |
| `query_proj: Linear(32 → 64) + BatchNorm1d(64)` | Builds the query; 64 = 2 heads × a 32-number query per head | 2,240 |
| half-keys (not printed) | 2 heads × 2 halves × 32 half-keys of 16 numbers each; PyTorch does not print plain parameters | 2,048 |
| `norm, out: Linear(32 → 485)` | Final rescale, then one score per vocabulary word; the highest score is the prediction | 15,520 |

The table has 32 × 32 = 1,024 rows because each head has 32 half-keys per side, which is the product trick from the previous section.

### The memory layer is big but cheap

| | SwiGLU feed-forward (block 0) | Memory layer (block 1) | A feed-forward layer as big as the memory |
|---|---:|---:|---:|
| Learned numbers | 3,072 | about 37,000 | about 33,000 |
| Work per token (multiply-adds) | 3,072 | about 4,800 | about 33,000 |
| How much of it each token uses | All of it | 16 of the 1,024 table rows | All of it |

The memory layer holds 12× more learned numbers than the feed-forward layer it replaced, for about 1.5× the work. A dense feed-forward layer of the same size would cost about 7× more work per token than the memory layer. The memory's work is the query (2,048), the half-key scores (2,048) and blending 16 rows of 32 numbers (512).

## Following one sentence through the model

Given *"The capital of France is"*, our trained toy model puts a probability of **0.88** on "paris", and that answer comes from the memory table. Here is the path the sentence takes:

1. **Split into tokens:** the · capital · of · france · is. The model predicts the next word at the last token, "is".
2. **Turn tokens into vectors.** Each token gets its 32 numbers from `tok`, plus 32 numbers for its position from `pos`. This running vector is the **residual stream**: every later layer reads it and adds its own contribution on top.
3. **Block 0, attention.** The vector for "is" pulls in information from the earlier tokens, including "capital" and "france".
4. **Block 0, feed-forward.** SwiGLU transforms that mixture. Every token goes through the same small layer.
5. **Block 1, attention.** A second round of gathering from earlier tokens.
6. **Block 1, memory.** The vector for "is" now carries "capital of France", and it becomes the query. Each head scores its 32 + 32 half-keys, keeps the best 8 on each side, checks the 8 × 8 = 64 pairs and keeps 8 rows. With 2 heads, 16 of the 1,024 rows are blended and added to the stream.
7. **Predict.** `norm` and `out` turn the final vector into one score per word. "paris" scores highest, with probability 0.88.

Now switch the memory off at step 6, so it adds nothing, and leave everything else the same. The probability of "paris" drops to **0.00**, and the top guess becomes an unrelated word. The rest of the network sets up the question; the table supplies the answer.

## How the table learns

*Training changes only the rows a token actually read. Every other row gets exactly zero update from that token, which is what "sparse learning" means here.*

The layer's output is \\(m = \sum w_i v_i\\) over the chosen rows. By ordinary backpropagation, the gradient for each row is:

$$\frac{\partial L}{\partial v_i} = w_i \, \frac{\partial L}{\partial m} \;\; \text{for chosen rows } i \in I, \qquad \frac{\partial L}{\partial v_j} = 0 \;\; \text{for every other row } j$$

In words: each chosen row is nudged toward whatever would have made the right next word more likely, in proportion to how much weight it got. A row that was not read had no effect on the answer, so it does not change.

The keys and the query learn too. The gradient flows through the softmax weights into the chosen rows' scores, then into their half-keys and the query layer. If a row helped, the model learns to score it higher for that kind of context. Over training, different questions spread out over the table, and each settles on a few rows of its own.

Our toy model shows this clearly, measured at the "is" token across all 1,000 fact prompts:

| Training step | Distinct rows read | Average weight on each head's top row | Facts answered correctly |
|---|---:|---:|---:|
| 0 (random start) | about 20 | 0.16 | 1 of 1,000 |
| 500 | 29 | 0.33 | 2 of 1,000 |
| 2,000 | 536 | 0.69 | 79 of 1,000 |
| 8,000 (trained) | 848 | 0.69 | 840 of 1,000 |

At the start, every question reads nearly the same ~20 rows, because the untrained query only sees the sentence template. By the end, the questions use 848 of the 1,024 rows, and each head puts most of its weight on one row (0.69, against 0.125 if the weight were spread evenly over 8).

> **Practical caveat:** with the AdamW optimizer, a row that stops being read can keep drifting for a few steps, because the optimizer's momentum (and weight decay, when it is switched on) keeps acting on it without a new gradient.

## What we saw in a toy experiment

*On 1,000 "the capital of X is Y" facts, adding the memory layer raised the toy model from 400 to 840 correct answers, and switching the memory off afterwards dropped it to 44.*

**Setup.** The facts are 20 real countries plus 980 made-up pairs such as `land007 → city007`. Each fact appears in two sentences ("the capital of france is paris ." and "paris is the capital of france ."), for 2,000 training sentences and a 2,005-word vocabulary. The word embeddings are frozen at random values, so the facts have to be stored inside the layers. All models share the same seed, data order and 8,000 training steps; only the last part of block 1 changes.

| Block 1 ends in | Facts correct (of 1,000) | P("paris" \| France) | P("tokyo" \| Japan) |
|---|---:|---:|---:|
| Small feed-forward layer (no memory) | 400 | 0.14 | 0.01 |
| Memory layer | 840 | 0.88 | 0.85 |
| Memory layer, switched off after training | 44 | 0.00 | 0.00 |
| Feed-forward layer as big as the memory | 1,000 | 0.99 | 0.99 |

Three things stand out:

- **The memory holds the facts.** The trained memory model falls from 840 to 44 when its table is removed. The rest of the network sets up the question but cannot answer it alone.
- **The memory adds capacity cheaply.** It doubles what the small model gets right, for about 1.5× the work per token.
- **At toy size, brute force still wins.** A feed-forward layer as big as the memory gets all 1,000 right, but it does about 7× more work per token. At this scale that is affordable; at the scale of real language models it is not, and that gap is where memory layers earn their place.

## Why this matters at scale

*A memory layer's capacity grows with its table, while the work per token barely moves, because every token still reads the same small number of rows.*

- **Growing the table is cheap.** Making the table 10× bigger multiplies \\(n\\) by only about 3.2 (since rows = \\(n^2\\)). The half-key scoring grows by that 3.2×, while the pair check (\\(k^2\\)) and the blend stay the same. A feed-forward layer made 10× bigger does 10× the work for every token.
- **The per-token read stays small.** A common real setting is 4 heads that each keep 32 rows, so each token reads 128 rows, whether the table has a hundred thousand rows or millions.
- **The cost moves to storage.** The table and its training state still have to live somewhere. In our own runs, a table of 2 billion numbers plus its optimizer state no longer fits on a single 40 GB GPU, so it has to be split across GPUs.

## In short

1. A memory layer is a large learned table that each token reads only a few rows of.
2. The product-key trick finds the best rows by scoring \\(2n + k^2\\) candidates instead of \\(n^2\\).
3. Only the rows that were read get updated, so facts can settle into rows of their own.
4. Capacity scales with the table; the work per token stays nearly fixed.

## Further reading

- Lample et al., [Large Memory Layers with Product Keys](https://arxiv.org/abs/1907.05242), NeurIPS 2019 — the paper that introduced product-key memory.
- [XLM `memory.py`](https://github.com/facebookresearch/XLM/blob/main/xlm/model/memory/memory.py) — the reference implementation our toy `HashingMemory` follows.
- Berges et al., [Memory Layers at Scale](https://arxiv.org/abs/2412.09764) (Meta, 2024) — memory layers trained in much larger language models.
- Stefaniak et al., *Scaling Laws for LLM Memory Sparsity*, 2026 — how loss scales with model size, data and memory size.
