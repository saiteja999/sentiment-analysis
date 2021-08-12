# Word Embeddings: Teaching Machines What Words Mean

## The Problem: Computers Don't Understand Words

Computers work with numbers, not words. If you feed the word "happy" into a neural network, it has no idea what to do with it. We need a way to convert words into numbers — but not just any numbers. We want the numbers to capture the **meaning** of words.

## One-Hot Encoding: The Naive Approach

The simplest idea is to assign each word a unique index. If our vocabulary has 300,000 words, each word becomes a vector of 300,000 zeros with a single 1 at its position:

```
"happy" → [0, 0, 0, ..., 1, ..., 0, 0]   (1 at position 5432)
"joyful" → [0, 0, 0, ..., 1, ..., 0, 0]   (1 at position 12087)
```

The problem? These vectors are **enormous** and tell us nothing about relationships. "happy" and "joyful" look just as different as "happy" and "refrigerator" — they're all equally far apart.

## Word Embeddings: A Smarter Representation

Word embeddings solve this by mapping each word to a **small, dense vector** (e.g., 100 numbers) where **similar words end up close together** in that space:

```
"happy"  → [0.21, -0.45, 0.73, ..., 0.12]    (100 numbers)
"joyful" → [0.19, -0.42, 0.71, ..., 0.15]    (100 numbers, very similar!)
"sad"    → [-0.18, 0.39, -0.65, ..., -0.11]   (100 numbers, opposite direction)
```

The key insight: words that appear in similar contexts end up with similar vectors. "happy" and "joyful" both tend to appear near words like "feeling", "very", and "so" — so their embeddings converge.

## GloVe: Global Vectors for Word Representation

[GloVe](https://nlp.stanford.edu/projects/glove/) (Global Vectors) is a word embedding method developed at Stanford. It works by analyzing **how often pairs of words co-occur** across a massive text corpus.

**How GloVe is trained:**

1. Build a giant co-occurrence matrix: count how frequently each word appears near every other word across billions of words of text (Wikipedia, news articles, web crawls, etc.)
2. Factorize that matrix into smaller vectors such that the dot product of two word vectors approximates the log of their co-occurrence probability

**Key properties:**
- Trained on massive general-purpose text (e.g., 6 billion tokens from Wikipedia + Gigaword)
- Captures broad semantic relationships ("king" − "man" + "woman" ≈ "queen")
- Available in different dimensions: 50d, 100d, 200d, 300d

### How We Use GloVe in This Project

In the notebook, we load the pre-trained `glove.6B.100d.txt` file — meaning 6 billion tokens, 100-dimensional vectors:

```python
embeddings_index = {}
with open('/content/gdrive/My Drive/glove.6B.100d.txt') as f:
    for line in f:
        values = line.split()
        word = values[0]
        coefs = np.asarray(values[1:], dtype='float32')
        embeddings_index[word] = coefs
```

This gives us a dictionary mapping words like `"happy"` to their 100-number vectors. We then build an **embedding matrix** for our vocabulary — each row corresponds to a word in our dataset, filled with its GloVe vector:

```python
embeddings_matrix1 = np.zeros((vocab_size+1, embedding_dim))
for word, i in word_index.items():
    embedding_vector = embeddings_index.get(word)
    if embedding_vector is not None:
        embeddings_matrix1[i] = embedding_vector
```

This matrix becomes the weights of an `Embedding` layer in the CNN branch of our model, with `trainable=False` so the pre-trained knowledge is preserved.

## Word2Vec: Learning Embeddings from Our Data

[Word2Vec](https://arxiv.org/abs/1301.3781) is another embedding method (by Mikolov et al. at Google). Unlike downloading pre-trained GloVe, we **train Word2Vec on our own tweet dataset** so it learns the specific language patterns of Twitter.

**How Word2Vec works (Skip-gram):**

Given a target word, predict the surrounding context words. The network learns embeddings as a byproduct of this prediction task:

```
Sentence: "I love this amazing movie"

Target: "amazing"  →  Predict: "this", "movie"
Target: "love"     →  Predict: "I", "this"
```

Through millions of such predictions, the model learns that "amazing" and "great" appear in similar contexts, so they get similar vectors.

### How We Train Word2Vec in This Project

We tokenize all 1.6 million tweets and train a Word2Vec model using Gensim:

```python
model = gensim.models.Word2Vec(
    sentences=tweets_list,  # our tokenized tweets
    size=100,               # same 100d as GloVe
    window=5,               # look at 5 words around each target
    workers=4,              # parallel training threads
    min_count=1             # include all words, even rare ones
)
```

After training, we can verify it learned meaningful relationships:

```python
model.wv.most_similar('man')
# Returns: [('boy', 0.679), ('dude', 0.658), ('girl', 0.606), ...]
```

The Word2Vec embeddings are then saved and loaded into a second embedding matrix (`embeddings_matrix2`), which feeds the BiLSTM branch.

## Why Two Different Embeddings?

This is a deliberate design choice in our hybrid model:

| | GloVe | Word2Vec |
|---|---|---|
| **Trained on** | General text (Wikipedia, news) | Our tweet dataset |
| **Captures** | Broad English semantics | Twitter-specific language, slang, abbreviations |
| **Used in** | CNN branch | BiLSTM branch |

By giving each branch a different "lens" to view the text, the model gets a richer understanding. GloVe knows that "excellent" is positive in general English, while our custom Word2Vec knows that "fire 🔥" is positive in tweet-speak.

## The Embedding Layer in Keras

In TensorFlow/Keras, the `Embedding` layer is how we plug these vectors into a neural network:

```python
Embedding(vocab_size+1, embedding_dim, input_length=max_length,
          weights=[embeddings_matrix], trainable=False)
```

- **`vocab_size+1`** — number of rows (one per word, +1 because indexing starts at 1)
- **`embedding_dim`** — 100 (the vector size)
- **`input_length`** — 16 (our padded sequence length)
- **`weights`** — the pre-trained matrix we built
- **`trainable=False`** — freeze the embeddings so they don't change during training

When the model receives an input sequence like `[423, 87, 2516, 0, 0, ...]`, the Embedding layer looks up each index in the matrix and returns the corresponding 100d vector, producing a `(16, 100)` matrix for each input — 16 words, each represented by 100 numbers.

---

**Previous:** [← Deep Learning and NLP](00-deep-learning-and-nlp.md) | **Next:** [CNNs for Text Classification →](02-cnns-for-text.md)
