# CNNs for Text: Spotting Patterns in Word Sequences

## What Is a Convolutional Neural Network?

Convolutional Neural Networks (CNNs) were originally designed for **image recognition** — detecting edges, textures, and shapes by sliding small filters across pixels. But the same idea works remarkably well for text: instead of scanning pixels, we scan **sequences of words** to detect meaningful local patterns.

## From Images to Text: The Intuition

In images, a filter might detect a vertical edge by looking at a small 3×3 patch of pixels. In text, a filter slides across a window of consecutive words to detect **n-gram patterns** — phrases or word combinations that carry meaning:

```
"I really love this movie"

Window size 3 (trigrams):
  [I, really, love]        → filter detects positive intensifier pattern
  [really, love, this]     → filter detects another pattern
  [love, this, movie]      → filter detects positive sentiment about object
```

The filter doesn't look at fixed phrases — it **learns** which patterns matter for the task (in our case, sentiment classification).

## 1D Convolutions: How Conv1D Works

For text, we use **1D convolutions** (`Conv1D`) because our input is a one-dimensional sequence of word vectors, not a two-dimensional image.

Here's what happens step by step:

### Input Shape

After the embedding layer, each tweet becomes a matrix of shape `(16, 100)` — 16 words, each represented by a 100-dimensional embedding vector.

```
Word 1:  [0.21, -0.45, 0.73, ..., 0.12]   ← 100 numbers
Word 2:  [0.05,  0.33, -0.18, ..., 0.44]
Word 3:  [-0.67, 0.12, 0.55, ..., -0.31]
  ...
Word 16: [0.00,  0.00, 0.00, ..., 0.00]    ← padding
```

### The Convolution Operation

A `Conv1D(128, 3)` layer creates **128 filters**, each of size 3. Each filter slides across the sequence, looking at 3 consecutive word vectors at a time:

```
Step 1: Filter looks at [Word 1, Word 2, Word 3] → produces 1 number
Step 2: Filter looks at [Word 2, Word 3, Word 4] → produces 1 number
Step 3: Filter looks at [Word 3, Word 4, Word 5] → produces 1 number
...
```

Each filter produces a sequence of values (called a **feature map**). With an input of length 16 and kernel size 3, each filter produces 14 values (16 − 3 + 1 = 14). With 128 filters, the output shape is `(14, 128)`.

Different filters learn to detect different patterns — one might activate on negation phrases, another on intensifiers, another on positive adjectives.

### Activation Function: ReLU

After each convolution, we apply the **ReLU** (Rectified Linear Unit) activation:

```
ReLU(x) = max(0, x)
```

It simply zeroes out any negative values. This introduces **non-linearity**, allowing the network to learn complex patterns rather than just linear combinations.

## Batch Normalization

After convolution, we apply **Batch Normalization** (`BatchNormalization()`). This normalizes the outputs of the layer to have zero mean and unit variance across the current batch of data:

```
                Raw Conv Output          After BatchNorm
Filter 1:    [12.5, -3.2, 8.7, ...]  →  [1.2, -0.8, 0.7, ...]
Filter 2:    [0.1, 45.3, -2.1, ...]   →  [-0.5, 1.5, -0.3, ...]
```

**Why it helps:**
- **Stabilizes training** — prevents values from exploding or vanishing as they pass through layers
- **Speeds up convergence** — the optimizer doesn't have to chase shifting distributions
- **Acts as mild regularization** — reduces overfitting slightly

## Stacking Convolutions

Our model stacks **two** Conv1D layers:

```
Input (16, 100)
    ↓
Conv1D(128, 3, relu)  →  output: (14, 128)    # 128 filters, kernel size 3
    ↓
BatchNormalization     →  output: (14, 128)
    ↓
Conv1D(64, 3, relu)   →  output: (12, 64)     # 64 filters, kernel size 3
    ↓
GlobalMaxPooling1D     →  output: (64,)
    ↓
BatchNormalization     →  output: (64,)
```

The first layer detects **low-level patterns** (e.g., "not good", "very bad"). The second layer detects **higher-level patterns** by combining the first layer's outputs (e.g., recognizing that "not good" followed by "at all" is strongly negative).

This is similar to how in image CNNs, early layers detect edges while deeper layers detect objects.

## Global Max Pooling: Extracting the Strongest Signals

After the convolutions, we have a `(12, 64)` output — 12 positions along the sequence, 64 feature maps. **Global Max Pooling** (`GlobalMaxPooling1D`) takes the **maximum value** from each of the 64 feature maps:

```
Feature map 1: [0.2, 0.8, 0.1, 0.5, 0.3, 0.9, 0.4, 0.1, 0.6, 0.2, 0.3, 0.1]
                                                  ↑ max = 0.9

Feature map 2: [0.1, 0.3, 0.7, 0.2, 0.4, 0.1, 0.2, 0.8, 0.3, 0.1, 0.5, 0.2]
                                                       ↑ max = 0.8

→ Output: [0.9, 0.8, ...]   (64 values)
```

**Why this works for sentiment:** If a filter learned to detect "not good", and that phrase appears **anywhere** in the tweet, the max pooling will capture it regardless of position. It answers: "Did this pattern appear?" rather than "Where did it appear?"

The result is a fixed-size vector of 64 numbers that summarizes the most important local features found anywhere in the tweet.

## The Complete CNN Branch in Our Project

Here's the CNN branch from the notebook, putting it all together:

```python
model1 = Sequential([
    Embedding(vocab_size+1, embedding_dim, input_length=max_length,
              weights=[embeddings_matrix1], trainable=False),  # GloVe embeddings
    Conv1D(128, 3, activation='relu'),   # detect trigram patterns
    BatchNormalization(),                 # stabilize
    Conv1D(64, 3, activation='relu'),    # detect higher-level patterns
    GlobalMaxPooling1D(),                # keep strongest signals
    BatchNormalization()                 # stabilize final output
])
```

**What each layer does in plain English:**

1. **Embedding** — Converts each word index into its 100d GloVe vector
2. **Conv1D(128, 3)** — Slides 128 different pattern detectors across every 3 consecutive words
3. **BatchNorm** — Normalizes the outputs for stable training
4. **Conv1D(64, 3)** — Combines the detected patterns into 64 higher-level features
5. **GlobalMaxPool** — Keeps only the strongest activation from each feature, regardless of position
6. **BatchNorm** — Final normalization before merging with the BiLSTM branch

The output is a **64-dimensional vector** — a compact summary of the most important local word patterns in the tweet, as seen through GloVe's general-English lens.

## Why CNNs Are Good at Sentiment Analysis

CNNs excel at catching **local patterns** — short phrases that carry strong sentiment:

- "not good" (negation)
- "absolutely love" (intensified positive)
- "waste of time" (negative phrase)
- "highly recommend" (positive phrase)

They're fast and efficient, but they have a limitation: they only see fixed-size windows of words. A CNN with kernel size 3 can't directly connect the "not" in "I do not think this is good" with the "good" — they're too far apart. That's where LSTMs come in, which we cover next.

---

**Previous:** [← Word Embeddings](01-word-embeddings.md) | **Next:** [RNNs and LSTMs →](03-rnns-and-lstms.md)
