# Hybrid CNN + BiLSTM Sentiment Classification

Inspired by *"A Novel Hybrid Deep Learning Model for Sentiment Classification"* (Salur & Aydın, 2021), explored hybrid CNN + RNN architectures integrating diverse embeddings to improve sentiment classification.

Addressed gaps in capturing temporal context versus local feature extraction, enhancing model performance and robustness in NLP tasks.

## Architecture

The model uses a **dual-branch hybrid architecture** that combines the strengths of CNNs for local feature extraction with BiLSTMs for sequential context modeling, each operating on a different embedding space:

```
                    Input Text
                   /          \
          [GloVe Embeddings]  [Word2Vec Embeddings]
                |                      |
           Conv1D(128)          BiLSTM(32, seq)
           BatchNorm              BiLSTM(16)
           Conv1D(64)            BatchNorm
         GlobalMaxPool                |
           BatchNorm                  |
                \                    /
                 --- Concatenate ---
                         |
                     Dense(64, ReLU)
                     Dense(32, ReLU)
                     Dense(1, Sigmoid)
```

**CNN Branch** — Uses pre-trained GloVe (6B, 100d) embeddings with two 1D convolutional layers and global max pooling to capture local n-gram patterns.

**BiLSTM Branch** — Uses a custom-trained Word2Vec (100d) embedding with two stacked Bidirectional LSTM layers to capture long-range sequential dependencies.

The outputs of both branches are concatenated and passed through fully connected layers for binary sentiment prediction.

## Dataset

[Sentiment140](http://help.sentiment140.com/for-students/) — 1.6 million tweets automatically labeled using emoticons as distant supervision (0 = Negative, 4 = Positive).

## Preprocessing

1. Remove Twitter handles (`@user`), URLs, and non-alphanumeric characters
2. Lowercase normalization
3. Tokenization and stopword removal (retaining *"not"* to preserve negation semantics)
4. POS-tagged lemmatization using WordNet

## Training Details

| Parameter | Value |
|---|---|
| Embedding Dimension | 100 |
| Max Sequence Length | 16 |
| Train / Test Split | 67% / 33% |
| Optimizer | Adam |
| Loss Function | Binary Cross-Entropy |
| Epochs | 10 (with early stopping) |
| Hardware | TPU (Google Colab) |

**Callbacks:** ReduceLROnPlateau (patience=5), EarlyStopping on val_accuracy (patience=5), ModelCheckpoint (best val_accuracy)

## Results

| Metric | Score |
|---|---|
| Test Accuracy | **81.03%** |
| Test Loss | 0.4145 |

## Prerequisites

Before running the notebook, you need to download two external files and place them in your **Google Drive root** (`My Drive/`):

### 1. Sentiment140 Dataset (`sentiment.csv`)

Download from [Kaggle — Sentiment140 dataset](https://www.kaggle.com/datasets/kazanova/sentiment140). The download will give you `training.1600000.processed.noemoticon.csv` — **rename it to `sentiment.csv`** and upload it to your Google Drive root.

### 2. GloVe Pre-trained Embeddings (`glove.6B.100d.txt`)

Download from [Stanford NLP — GloVe](https://nlp.stanford.edu/projects/glove/). Grab the **glove.6B.zip** file (~822 MB), extract it, and upload `glove.6B.100d.txt` to your Google Drive root.

Your Google Drive should look like:

```
My Drive/
├── sentiment.csv
└── glove.6B.100d.txt
```

## Usage

The notebook is designed to run on **Google Colab with TPU**.

1. Place both files in your Google Drive root as described above
2. Open `sentimental_analysis.ipynb` in Google Colab
3. Enable TPU runtime (*Runtime → Change runtime type → TPU*)
4. Run all cells — the notebook will mount your Drive, load the data, train the model, and evaluate

The notebook will automatically:
- Mount Google Drive and read both files from `My Drive/`
- Train a custom Word2Vec model on the dataset and save it as `tweet_embedding_word2vec.txt`
- Save the best model weights as `weights_best.hdf5` via ModelCheckpoint

To predict sentiment on custom text, use the final cell which accepts user input and returns a **Negative** or **Positive** classification.

## Docs

New to deep learning or NLP? These guides explain every concept used in this project from the ground up, with direct references to the notebook code:

| # | Guide | What You'll Learn |
|---|---|---|
| 0 | [Deep Learning and NLP](docs/00-deep-learning-and-nlp.md) | What machine learning, deep learning, and NLP are — and why deep learning works well for text |
| 1 | [Word Embeddings](docs/01-word-embeddings.md) | How words become numbers — GloVe, Word2Vec, and why we use two different embeddings |
| 2 | [CNNs for Text](docs/02-cnns-for-text.md) | 1D convolutions, filters, pooling, batch normalization — how the CNN branch works |
| 3 | [RNNs and LSTMs](docs/03-rnns-and-lstms.md) | Recurrent networks, the vanishing gradient problem, LSTM gates, and bidirectional LSTMs |
| 4 | [The Hybrid Architecture](docs/04-hybrid-architecture.md) | Why we combine CNN + BiLSTM, concatenation, dense layers, and a full data-flow walkthrough |
| 5 | [Training and Evaluation](docs/05-training-and-evaluation.md) | Loss functions, optimizers, callbacks, overfitting, and how the model reaches 81% accuracy |

## Reference

> Salur, M. U., & Aydın, İ. (2021). A Novel Hybrid Deep Learning Model for Sentiment Classification. *IEEE Access*, 9, 22–30. [ResearchGate](https://www.researchgate.net/publication/340120989_A_Novel_Hybrid_Deep_Learning_Model_for_Sentiment_Classification)
