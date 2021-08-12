# RNNs, LSTMs, and BiLSTMs: Understanding Sequences

## The Problem CNNs Can't Solve

In the previous section, we saw that CNNs are great at spotting local patterns like "not good" or "highly recommend." But language has **long-range dependencies** — meaning that words far apart in a sentence can affect each other's meaning:

> "I do **not** think that this movie, despite all the hype and positive reviews, is actually **good**."

A CNN with kernel size 3 will never see "not" and "good" in the same window — they're 14 words apart. We need a model that can **remember** information across the entire sequence.

## Recurrent Neural Networks (RNNs): Reading One Word at a Time

An RNN processes text **sequentially**, one word at a time, maintaining a **hidden state** that acts as its "memory" of everything it has seen so far:

```
Input:    "I"  →  "love"  →  "this"  →  "movie"

          ┌───┐    ┌───┐    ┌───┐    ┌───┐
Input →   │RNN│ →  │RNN│ →  │RNN│ →  │RNN│ → Output
          └───┘    └───┘    └───┘    └───┘
            ↓        ↓        ↓        ↓
           h₁  →   h₂   →  h₃   →  h₄

h₁ = memory after seeing "I"
h₂ = memory after seeing "I love"
h₃ = memory after seeing "I love this"
h₄ = memory after seeing "I love this movie"  ← final hidden state
```

At each step, the RNN takes two inputs: the current word's embedding and the previous hidden state. It combines them to produce a new hidden state. The final hidden state (`h₄`) is a summary of the entire sentence.

**The idea:** By the time the RNN reaches "good", its hidden state still carries some memory of "not" from earlier — so it can potentially understand "not ... good."

### The Vanishing Gradient Problem

In theory, RNNs can remember long sequences. In practice, they **forget**. During training, the gradients (signals that tell the network how to improve) get multiplied at each time step. Over many steps, these gradients either:

- **Vanish** (shrink to nearly zero) — the network can't learn long-range dependencies
- **Explode** (grow to infinity) — the training becomes unstable

For a sequence of 16 words, a basic RNN might struggle to connect word 1 with word 16. This is where LSTMs come in.

## LSTM: Long Short-Term Memory

LSTMs (Hochreiter & Schmidhuber, 1997) are a special type of RNN designed to **solve the vanishing gradient problem** by using a system of **gates** that control information flow.

### The Key Idea: A Cell State

Think of the LSTM as a conveyor belt. Information can flow along it unchanged, and the LSTM can **add** or **remove** information via gates:

```
         ┌──────────────────────────────────────────┐
         │              Cell State (conveyor belt)   │
         │  ──────────────────────────────────────►  │
         │     ↑ forget    ↑ add new      ↓ read    │
         │   ┌─┴──┐    ┌──┴───┐      ┌───┴──┐      │
         │   │ Fg  │    │ Ig   │      │ Og   │      │
         │   └─┬──┘    └──┬───┘      └───┬──┘      │
         │     │          │              │          │
         └─────┼──────────┼──────────────┼──────────┘
               ↑          ↑              ↓
        Previous h + Current word → New hidden state
```

### The Three Gates

Each gate is a small neural network that outputs values between 0 (block everything) and 1 (let everything through):

**1. Forget Gate** — "What should I throw away from memory?"

When reading "I loved the first movie but this sequel is terrible", by the time we reach "terrible", the forget gate learns to discard the positive sentiment from "loved" since the sentence has shifted.

**2. Input Gate** — "What new information should I store?"

When we encounter an important sentiment word like "terrible", the input gate opens wide to write this strongly into the cell state.

**3. Output Gate** — "What part of memory should I output right now?"

Not everything in memory is relevant at every step. The output gate selects which parts of the cell state to expose as the hidden state for this time step.

### Why This Solves Vanishing Gradients

The cell state acts as a **highway** for gradients. During backpropagation (training), gradients can flow along the cell state with minimal degradation because the forget gate allows **additive** updates rather than multiplicative ones. This means the LSTM can maintain a gradient signal across many time steps — it can learn that "not" at position 2 should negate "good" at position 14.

## Bidirectional LSTM (BiLSTM): Reading Forward and Backward

A standard LSTM reads left-to-right. But sometimes context from **future** words helps understand **earlier** words:

> "The movie was not as **bad** as I expected, it was actually **great**."

When a forward LSTM reaches "bad", it doesn't yet know that "great" comes later. A **Bidirectional LSTM** solves this by running **two LSTMs in parallel**:

```
Forward LSTM:   "The" → "movie" → "was" → "not" → "bad" → ... → "great"
                  →       →        →       →       →              →

Backward LSTM:  "great" → ... → "bad" → "not" → "was" → "movie" → "The"
                  ←              ←       ←       ←        ←         ←

At each position, concatenate both directions:
Position "bad": [forward_hidden_state | backward_hidden_state]
```

The forward LSTM knows "not" came before "bad." The backward LSTM knows "great" comes after "bad." Together, the BiLSTM has **full context** from both directions at every position.

### Output Shape

For a BiLSTM with `units=32`:
- Forward LSTM produces 32-dimensional hidden states
- Backward LSTM produces 32-dimensional hidden states
- Combined output at each position: **64-dimensional** (32 + 32)

## The BiLSTM Branch in Our Project

Here's the BiLSTM branch from the notebook:

```python
model2 = Sequential([
    Embedding(vocab_size+1, embedding_dim, input_length=max_length,
              weights=[embeddings_matrix2], trainable=False),  # Word2Vec embeddings
    Bidirectional(LSTM(units=32, return_sequences=True)),      # first BiLSTM layer
    Bidirectional(LSTM(units=16)),                             # second BiLSTM layer
    BatchNormalization()                                        # stabilize output
])
```

Let's trace the data flow:

### Layer-by-Layer Walkthrough

**1. Embedding** — Converts word indices to 100d Word2Vec vectors. Output: `(16, 100)`

**2. First BiLSTM (32 units, `return_sequences=True`)**

- `units=32` means 32 hidden units in each direction
- `return_sequences=True` means output the hidden state at **every** time step, not just the last one
- The next LSTM layer needs the full sequence as input
- Output: `(16, 64)` — 16 time steps, 64 values each (32 forward + 32 backward)

**3. Second BiLSTM (16 units)**

- Takes the full sequence from the first BiLSTM and processes it again
- `return_sequences` defaults to `False`, so it only outputs the **final** hidden state
- This is the compressed summary of the entire sequence
- Output: `(32,)` — a single 32-dimensional vector (16 forward + 16 backward)

**4. BatchNormalization** — Normalizes the 32-dimensional output for stable training.

### Why Stack Two BiLSTMs?

Similar to stacking CNN layers, stacking BiLSTMs lets the model learn at **different levels of abstraction**:

- **First BiLSTM** — Learns basic sequential patterns: "not good", "really love", word-by-word context
- **Second BiLSTM** — Operates on the first layer's richer representations, learning **higher-level patterns**: sentence-level sentiment shifts, overall tone, clause relationships

## Comparing CNN vs. BiLSTM

| Aspect | CNN Branch | BiLSTM Branch |
|---|---|---|
| **What it sees** | Fixed-size windows (3 words) | Entire sequence, both directions |
| **Strength** | Fast local pattern detection | Long-range dependencies, word order |
| **Weakness** | Can't connect distant words | Slower, more parameters |
| **Embeddings** | GloVe (general English) | Word2Vec (Twitter-specific) |
| **Output** | 64-dim vector | 32-dim vector |

Neither branch alone captures everything. The CNN catches "not good" efficiently but misses "not ... good." The BiLSTM catches long-range negation but might not focus on the specific local phrase. That's why we **combine them** — which is the topic of the next section.

---

**Previous:** [← CNNs for Text](02-cnns-for-text.md) | **Next:** [The Hybrid Architecture →](04-hybrid-architecture.md)
