# The Hybrid Architecture: Combining CNN and BiLSTM

## Why Not Just Use One Model?

We've seen that CNNs and BiLSTMs have complementary strengths:

- **CNN** — Fast at detecting important local phrases ("not good", "love it", "waste of time")
- **BiLSTM** — Good at understanding word order and long-range context ("I do not think this is good")

A single CNN misses distant relationships. A single BiLSTM might not focus sharply on key phrases. By **combining both**, the model gets the best of both worlds. This is the core idea behind the hybrid architecture from Salur & Aydın (2021).

## The Full Architecture at a Glance

```
              Tweet: "this movie is not good at all"
              Tokenized: [49, 325, 4, 87, 159, 32, 71, 0, 0, ...]
                         ↓                              ↓
              ┌──────────┴──────────┐      ┌────────────┴───────────┐
              │    CNN Branch        │      │    BiLSTM Branch        │
              │                      │      │                         │
              │  GloVe Embedding     │      │  Word2Vec Embedding     │
              │  (16, 100)           │      │  (16, 100)              │
              │       ↓              │      │       ↓                 │
              │  Conv1D(128, 3)      │      │  BiLSTM(32, seq=True)  │
              │  BatchNorm           │      │       ↓                 │
              │  Conv1D(64, 3)       │      │  BiLSTM(16)            │
              │  GlobalMaxPool       │      │  BatchNorm              │
              │  BatchNorm           │      │       ↓                 │
              │       ↓              │      │   output: (32,)         │
              │  output: (64,)       │      │                         │
              └──────────┬──────────┘      └────────────┬───────────┘
                         │                              │
                         └──────────┬───────────────────┘
                                    ↓
                             Concatenate
                             output: (96,)
                                    ↓
                            Dense(64, ReLU)
                            Dense(32, ReLU)
                            Dense(1, Sigmoid)
                                    ↓
                           Prediction: 0.08
                           → "Negative"
```

## Step-by-Step: How a Tweet Flows Through the Model

Let's trace `"this movie is not good at all"` through every layer.

### Step 1: Input Preparation

The text is preprocessed, tokenized, and padded to length 16:

```
[49, 325, 4, 87, 159, 32, 71, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

The **same** padded sequence is fed to **both** branches (the model has two inputs, but they receive identical data — the difference is in how each branch's embedding interprets them).

### Step 2: CNN Branch Processes the Input

1. **GloVe Embedding** looks up each index in the GloVe matrix → `(16, 100)` — 16 words as 100d vectors trained on Wikipedia/news
2. **Conv1D(128, 3)** slides 128 filters across trigrams → `(14, 128)` — catches phrases like "not good"
3. **BatchNorm** normalizes → `(14, 128)`
4. **Conv1D(64, 3)** learns higher patterns → `(12, 64)`
5. **GlobalMaxPool** keeps strongest signal per filter → `(64,)` — "what are the most important patterns, regardless of where they occurred?"
6. **BatchNorm** normalizes → `(64,)` ✓

### Step 3: BiLSTM Branch Processes the Input

1. **Word2Vec Embedding** looks up each index in the Twitter-trained matrix → `(16, 100)` — 16 words as 100d vectors that know Twitter language
2. **BiLSTM(32, return_sequences=True)** reads forward and backward → `(16, 64)` — at each position, the model knows what came before AND after
3. **BiLSTM(16)** compresses the full sequence into a single vector → `(32,)` — a summary incorporating the entire tweet's sequential structure
4. **BatchNorm** normalizes → `(32,)` ✓

### Step 4: Concatenation

The `Concatenate` layer simply joins the two output vectors end-to-end:

```
CNN output:    [0.82, 0.15, 0.93, ..., 0.41]     (64 values)
BiLSTM output: [0.55, -0.23, 0.67, ..., 0.12]    (32 values)
                            ↓
Concatenated:  [0.82, 0.15, 0.93, ..., 0.41, 0.55, -0.23, 0.67, ..., 0.12]   (96 values)
```

This 96-dimensional vector contains **both** local pattern information (from CNN) and sequential context (from BiLSTM), seen through **two different embedding lenses** (GloVe and Word2Vec).

### Step 5: Dense (Fully Connected) Layers

The concatenated vector passes through dense layers that learn to combine and interpret the features from both branches:

```python
Dense(64, activation='relu')   # (96,) → (64,)  Compress and combine features
Dense(32, activation='relu')   # (64,) → (32,)  Further compress
Dense(1, activation='sigmoid') # (32,) → (1,)   Final prediction
```

**Dense(64, ReLU)** — Takes the 96 combined features and learns which combinations matter most for sentiment. Maybe "CNN detected 'not good' AND BiLSTM confirmed negation context" → strongly negative.

**Dense(32, ReLU)** — Further compresses the representation, forcing the model to distill only the most essential sentiment signals.

**Dense(1, Sigmoid)** — The final layer outputs a single number between 0 and 1:
- Close to 0 → **Negative** sentiment
- Close to 1 → **Positive** sentiment

### Step 6: Classification

In the notebook, a threshold of 0.4 is used:

```python
def pred(text, threshold):
    value = model.predict([text, text])[0]
    if value < threshold:
        return "Negative"
    else:
        return "Positive"
```

The threshold is set at 0.4 (instead of the typical 0.5), which makes the model slightly more inclined to predict "Positive" — this can be tuned based on the application's needs.

## The Code That Builds This

Here's the complete model definition from the notebook:

```python
# CNN Branch (GloVe embeddings)
model1 = Sequential([
    Embedding(vocab_size+1, embedding_dim, input_length=max_length,
              weights=[embeddings_matrix1], trainable=False),
    Conv1D(128, 3, activation='relu'),
    BatchNormalization(),
    Conv1D(64, 3, activation='relu'),
    GlobalMaxPooling1D(),
    BatchNormalization()
])

# BiLSTM Branch (Word2Vec embeddings)
model2 = Sequential([
    Embedding(vocab_size+1, embedding_dim, input_length=max_length,
              weights=[embeddings_matrix2], trainable=False),
    Bidirectional(LSTM(units=32, return_sequences=True)),
    Bidirectional(LSTM(units=16)),
    BatchNormalization()
])

# Merge and classify
modelOut = Concatenate()([model1.output, model2.output])
modelOut = Dense(64, activation='relu')(modelOut)
modelOut = Dense(32, activation='relu')(modelOut)
modelOut = Dense(1, activation='sigmoid')(modelOut)

model = Model([model1.input, model2.input], modelOut)
```

Notice that `Model([model1.input, model2.input], modelOut)` creates a **multi-input model** — it accepts two separate inputs (one for each branch). During training, we pass the same padded sequences to both:

```python
model.fit([train_padded, train_padded], train_labels, ...)
```

## Why This Architecture Works Well

### 1. Complementary Feature Extraction
The CNN catches **what** patterns exist (local features). The BiLSTM understands **how** those patterns relate across the sequence (global context). Together, they provide a more complete picture.

### 2. Diverse Embeddings
GloVe brings knowledge from general English, while Word2Vec brings Twitter-specific understanding. A word like "sick" might mean "ill" in GloVe's worldview but "amazing" in Twitter Word2Vec — giving the model both perspectives.

### 3. Robustness
If one branch fails to capture something, the other might succeed. Short, direct tweets like "love it!" are handled well by the CNN. Complex tweets with negation and sarcasm benefit from the BiLSTM.

## Parameter Count

From the model summary in the notebook:

| Component | Parameters | Trainable? |
|---|---|---|
| GloVe Embedding | 33,702,900 | No (frozen) |
| Word2Vec Embedding | 33,702,900 | No (frozen) |
| CNN layers | ~63,000 | Yes |
| BiLSTM layers | ~47,000 | Yes |
| Dense layers | ~4,200 | Yes |
| **Total trainable** | **~114,000** | |

The vast majority of parameters are in the frozen embeddings. The model itself only trains ~114K parameters, making it relatively lightweight despite the large vocabulary.

---

**Previous:** [← RNNs and LSTMs](03-rnns-and-lstms.md) | **Next:** [Training and Evaluation →](05-training-and-evaluation.md)
