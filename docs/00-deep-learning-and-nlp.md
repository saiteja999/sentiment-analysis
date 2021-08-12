# Deep Learning and NLP: The Foundations

## What Is Machine Learning?

Machine learning (ML) is the idea of teaching computers to **learn patterns from data** instead of programming explicit rules. Rather than writing `if` statements for every possible scenario, you give the algorithm examples and let it figure out the rules on its own.

**Traditional programming:**

```
Rules + Data  →  Program  →  Output

Example:
  IF text contains "love" → Positive
  IF text contains "hate" → Negative
  IF text contains "not good" → Negative
  ...hundreds more rules...
```

This breaks down fast. What about "I don't not love it"? Or "sick beat" (positive in slang)? Or sarcasm? You can't write rules for every edge case in human language.

**Machine learning:**

```
Data + Expected Outputs  →  Algorithm  →  Learned Model

Example:
  "I love this!" (Positive)
  "Terrible movie" (Negative)       →  Algorithm learns  →  Model
  "Not bad at all" (Positive)                               that can
  "Waste of time" (Negative)                                predict
  ... 1.6 million more examples ...                         sentiment
```

The algorithm examines millions of examples and discovers patterns on its own — patterns a human might never think to code explicitly.

### Common Machine Learning Approaches for Text

Before deep learning, text classification typically used models like:

- **Naive Bayes** — Counts word frequencies and uses probability. Simple and fast, but treats every word independently ("not" and "good" have no special relationship).
- **Support Vector Machines (SVMs)** — Finds a boundary that separates positive from negative examples in a high-dimensional space. Effective, but requires hand-crafted features.
- **Logistic Regression** — Learns a weight for each word. "Love" gets a positive weight, "terrible" gets a negative weight. The sum of weights determines the prediction.

These methods work, but they share a key limitation: they rely on **hand-engineered features**. A human has to decide what the model should look at — word counts, specific phrases, punctuation, etc. The model can't discover features on its own.

## What Is Deep Learning?

Deep learning is a **subset of machine learning** that uses **neural networks with multiple layers** (hence "deep") to automatically learn features from raw data, without human feature engineering.

```
Machine Learning
  └── Deep Learning (neural networks with many layers)
        ├── CNNs (Convolutional Neural Networks)
        ├── RNNs (Recurrent Neural Networks)
        │     ├── LSTMs
        │     └── GRUs
        └── Transformers (BERT, GPT, etc.)
```

### The Key Difference: Feature Learning

| | Traditional ML | Deep Learning |
|---|---|---|
| **Features** | Hand-crafted by humans (word counts, TF-IDF, n-grams) | Learned automatically from data |
| **Representation** | Shallow — one level of features | Deep — hierarchical features at multiple levels |
| **Data needs** | Works with less data | Needs more data to shine |
| **Compute needs** | CPU is fine | Benefits from GPU/TPU |
| **Interpretability** | Easier to understand why | Harder to interpret ("black box") |

### How Neural Networks Work (Simplified)

A neural network is a stack of **layers**, each containing **neurons**. Each neuron takes inputs, multiplies them by **weights**, adds them up, and passes the result through an **activation function**:

```
Inputs        Weights        Sum         Activation      Output
  x₁ ──── w₁ ──┐
                 ├──→  Σ  ──→  f(Σ)  ──→  output
  x₂ ──── w₂ ──┘

Where:
  Σ   = (x₁ × w₁) + (x₂ × w₂) + bias
  f() = activation function (e.g., ReLU: keep if positive, zero if negative)
```

A single neuron can learn simple patterns. Stack many neurons in a layer, and it can learn complex patterns. Stack many layers, and each layer builds on what the previous one learned:

```
Raw text → Layer 1: learns word-level features
         → Layer 2: learns phrase-level features
         → Layer 3: learns sentence-level features
         → Output: Positive or Negative
```

This **hierarchical feature learning** is what makes deep learning powerful. No one tells the network to look for negation or intensifiers — it discovers these patterns on its own from the data.

### Why "Deep"?

The "deep" in deep learning refers to the **number of layers**. A shallow network might have 1-2 layers. A deep network has many more. Our hybrid model has:

- Embedding layer (word representations)
- Two Conv1D layers (CNN branch) / Two BiLSTM layers (BiLSTM branch)
- Concatenation layer
- Three Dense layers

Each layer transforms the data into a progressively more useful representation for the final sentiment prediction.

## What Is NLP?

**Natural Language Processing** (NLP) is the field of AI that deals with the interaction between computers and human language. It covers any task where a computer needs to understand, interpret, or generate text.

### NLP Tasks

NLP spans a wide range of tasks:

| Task | What It Does | Example |
|---|---|---|
| **Sentiment Analysis** | Determine emotion/opinion in text | "Great product!" → Positive |
| **Text Classification** | Categorize text into predefined classes | Email → Spam / Not Spam |
| **Named Entity Recognition** | Identify names, places, organizations | "**Apple** launched in **Cupertino**" |
| **Machine Translation** | Translate between languages | English → French |
| **Text Summarization** | Condense long text | Article → 3-sentence summary |
| **Question Answering** | Answer questions from a context | "What is the capital of France?" → "Paris" |
| **Text Generation** | Produce new text | ChatGPT, code completion |

Our project focuses on **sentiment analysis** — specifically, binary classification of tweets as Positive or Negative.

### Why Is NLP Hard?

Human language is messy and ambiguous. Consider these challenges:

**Negation:**
> "This is **not** a good movie." → Negative (the word "good" is positive, but "not" flips it)

**Sarcasm:**
> "Oh **great**, another Monday." → Negative (but every individual word seems neutral or positive)

**Context dependence:**
> "The food was **sick**." → Could be positive (slang for amazing) or negative (literally made someone ill)

**Long-range dependencies:**
> "I would **not** say that, despite what others may think, this movie is particularly **good**." → Negative, but "not" and "good" are 13 words apart

These are exactly the challenges that motivated our hybrid approach — using CNNs to catch local patterns like "not good" and BiLSTMs to handle long-range dependencies like "not ... good."

## Why Deep Learning for NLP?

Before deep learning, NLP relied heavily on **rule-based systems** and **statistical methods** with hand-crafted features. Deep learning changed the game by:

### 1. Word Embeddings — Meaningful Representations

Instead of treating words as arbitrary symbols, deep learning represents them as **dense vectors** where similar words are close together. "Happy" and "joyful" have similar vectors; "happy" and "refrigerator" don't. (We cover this in detail in [Word Embeddings](01-word-embeddings.md).)

### 2. Automatic Feature Extraction

Traditional ML for sentiment analysis might use features like:
- Count of positive words
- Count of negative words
- Presence of negation words
- Punctuation (exclamation marks = strong sentiment?)

A deep learning model figures out **what matters on its own**. A CNN filter might learn to detect "not good" without anyone telling it that negation is important. A BiLSTM might learn to carry the effect of "not" across multiple words.

### 3. Handling Sequences

Language is sequential — word order matters. "Dog bites man" and "man bites dog" have the same words but very different meanings. RNNs and LSTMs are specifically designed to process sequences, maintaining a "memory" of what came before.

### 4. Transfer Learning

Pre-trained embeddings like GloVe capture general language knowledge from billions of words. We can **transfer** this knowledge to our specific task (tweet sentiment) even though GloVe was trained on Wikipedia and news articles. This means our model starts with a solid understanding of English rather than learning from scratch.

## How This Connects to Our Project

Our sentiment analysis project combines several deep learning concepts for NLP:

```
Deep Learning + NLP Concepts          Where In Our Project
─────────────────────────────         ─────────────────────
Word embeddings                   →   GloVe + Word2Vec (two embedding layers)
CNNs for local pattern detection  →   CNN branch (Conv1D layers)
RNNs for sequential understanding →   BiLSTM branch (Bidirectional LSTMs)
Transfer learning                 →   Pre-trained GloVe embeddings
Hybrid architectures              →   Combining CNN + BiLSTM outputs
Binary classification             →   Sigmoid output → Positive/Negative
```

The rest of the documentation dives into each of these concepts in detail:

1. **[Word Embeddings](01-word-embeddings.md)** — How GloVe and Word2Vec turn words into vectors
2. **[CNNs for Text](02-cnns-for-text.md)** — How convolutions detect local patterns in text
3. **[RNNs and LSTMs](03-rnns-and-lstms.md)** — How recurrent networks understand sequences
4. **[The Hybrid Architecture](04-hybrid-architecture.md)** — How we combine both approaches
5. **[Training and Evaluation](05-training-and-evaluation.md)** — How the model learns and how we measure performance

---

**Next:** [Word Embeddings →](01-word-embeddings.md)
