# Training and Evaluation: Making the Model Learn

## Overview

Building the model architecture is only half the job. The model starts with **random** weights (except the frozen embeddings) and knows nothing about sentiment. **Training** is the process of adjusting those weights so the model's predictions match the actual labels. **Evaluation** tells us how well it learned.

## Compilation: Choosing the Learning Recipe

Before training, we compile the model with three key choices:

```python
model.compile(loss="binary_crossentropy", optimizer='adam', metrics=['accuracy'])
```

### Loss Function: Binary Cross-Entropy

The loss function measures **how wrong** the model's predictions are. Since we're doing binary classification (Negative vs. Positive), we use **binary cross-entropy**:

```
Loss = -[y · log(p) + (1-y) · log(1-p)]

Where:
  y = actual label (0 or 1)
  p = model's predicted probability (between 0 and 1)
```

**Intuition:** If the actual label is Positive (y=1) and the model predicts 0.95, the loss is very small (good). If it predicts 0.05, the loss is very large (bad). The further off the prediction, the harsher the penalty.

```
Actual: Positive (1)
  Model predicts 0.95 → Loss = 0.05  (confident and correct → tiny loss)
  Model predicts 0.50 → Loss = 0.69  (uncertain → moderate loss)
  Model predicts 0.05 → Loss = 3.00  (confident and wrong → huge loss)
```

The goal of training is to **minimize** this loss across all training examples.

### Optimizer: Adam

The optimizer decides **how** to update the model's weights based on the loss. **Adam** (Adaptive Moment Estimation) is the most popular choice because it combines two powerful ideas:

1. **Momentum** — Keeps a running average of past gradients to smooth out updates (like a ball rolling downhill — it doesn't stop at every small bump)
2. **Adaptive learning rates** — Each parameter gets its own learning rate based on how much it has been changing. Parameters that update frequently get smaller steps; rarely-updated parameters get larger steps.

You don't need to manually tune learning rates with Adam — it adapts automatically, which is why it's the default choice for most deep learning tasks.

### Metric: Accuracy

While the model optimizes for loss (binary cross-entropy), we **monitor** accuracy because it's more interpretable to humans:

```
Accuracy = (correct predictions) / (total predictions)
```

An accuracy of 81% means 81 out of every 100 tweets are classified correctly.

## Training: The Learning Loop

### What Happens During Training

```python
history = model.fit(
    [train_padded, train_padded],   # inputs (same data to both branches)
    train_labels,                    # target labels
    batch_size=16*strategy.num_replicas_in_sync,  # samples per update
    epochs=num_epochs,               # full passes through data
    validation_data=([test_padded, test_padded], test_labels),
    callbacks=callbacks
)
```

Training is an iterative process:

```
For each epoch (full pass through training data):
    For each batch (subset of training data):
        1. Forward pass: Feed the batch through the model → get predictions
        2. Compute loss: Compare predictions to actual labels
        3. Backward pass: Calculate gradients (which direction to adjust each weight)
        4. Update weights: Use Adam optimizer to nudge weights toward better predictions
    
    After all batches: Evaluate on validation data (test set)
```

### Epochs

An **epoch** is one complete pass through the entire training dataset. Our model trains for up to 10 epochs, meaning it sees every tweet up to 10 times. With each epoch, the model gets better at recognizing sentiment patterns.

```
Epoch 1:  Accuracy ~78%  (model is learning basic patterns)
Epoch 2:  Accuracy ~80%  (patterns getting refined)
...
Epoch 10: Accuracy ~83%  (diminishing returns, risk of overfitting)
```

### Batch Size

Instead of updating weights after every single tweet (slow) or after all 1.07M training tweets (uses too much memory), we process tweets in **batches**:

```python
batch_size = 16 * strategy.num_replicas_in_sync
```

With TPU training, `strategy.num_replicas_in_sync` is the number of TPU cores (typically 8), so the effective batch size is 128. Each weight update is based on the average loss across 128 tweets — this provides a stable gradient estimate while keeping training efficient.

### Validation Data

During training, the model is evaluated on the **test set** after each epoch (without updating weights). This tells us how well the model generalizes to data it hasn't trained on:

```
Epoch 3: loss: 0.42 - accuracy: 0.81 - val_loss: 0.43 - val_accuracy: 0.80
         ↑ training performance              ↑ performance on unseen data
```

If training accuracy keeps improving but validation accuracy stagnates or drops, the model is **overfitting** — memorizing the training data instead of learning general patterns.

## Callbacks: Automated Training Management

Callbacks are functions that run automatically at certain points during training. Our model uses three:

### 1. ReduceLROnPlateau

```python
ReduceLROnPlateau(monitor='val_loss', patience=5, cooldown=0)
```

**What it does:** Watches the validation loss. If it hasn't improved for 5 consecutive epochs, it **reduces the learning rate** (typically by a factor of 10).

**Why:** When the model reaches a "plateau" where loss stops decreasing, it might be taking steps that are too large and overshooting the optimal weights. A smaller learning rate allows finer, more precise adjustments:

```
Epoch 1-5:  learning rate = 0.001  (big steps, fast progress)
Epoch 6-10: learning rate = 0.001  (loss stops improving for 5 epochs)
Epoch 11:   learning rate = 0.0001 (smaller steps, fine-tuning)
```

### 2. EarlyStopping

```python
EarlyStopping(monitor='val_accuracy', min_delta=1e-4, patience=5)
```

**What it does:** Stops training early if validation accuracy hasn't improved by at least 0.0001 (`min_delta`) for 5 consecutive epochs.

**Why:** More epochs don't always mean better results. After a certain point, the model starts overfitting:

```
Epoch 1:  val_accuracy = 0.78  ← improving
Epoch 2:  val_accuracy = 0.80  ← improving
Epoch 3:  val_accuracy = 0.81  ← improving (best so far)
Epoch 4:  val_accuracy = 0.809 ← barely changed (patience: 1/5)
Epoch 5:  val_accuracy = 0.808 ← still no improvement (patience: 2/5)
...
Epoch 8:  val_accuracy = 0.805 ← patience exhausted → STOP training
```

Without early stopping, the model might train for all 10 epochs and end up with worse generalization than at epoch 3.

### 3. ModelCheckpoint

```python
ModelCheckpoint(
    filepath='weights_best.hdf5',
    save_weights_only=True,
    monitor='val_accuracy',
    mode='max',
    save_best_only=True
)
```

**What it does:** Saves the model weights to a file whenever validation accuracy reaches a **new best**. Only the best weights are kept.

**Why:** Combined with early stopping, this ensures we always have the **best-performing** version of the model. Even if later epochs cause overfitting, we've saved the peak performance:

```
Epoch 3: val_accuracy = 0.810 ← new best! Saving weights...
Epoch 4: val_accuracy = 0.808 ← not best, skip
Epoch 5: val_accuracy = 0.812 ← new best! Saving weights... (overwrites previous)
Epoch 6: val_accuracy = 0.805 ← not best, skip
```

After training, you can load the best weights:

```python
model.load_weights("weights_best.hdf5")
```

## Evaluation: Measuring Performance

After training, we evaluate on the test set:

```python
score = model.evaluate([test_padded, test_padded], test_labels,
                       batch_size=16*strategy.num_replicas_in_sync)
print("ACCURACY:", score[1])
print("LOSS:", score[0])
```

### Results

| Metric | Score |
|---|---|
| **Test Accuracy** | **81.03%** |
| **Test Loss** | 0.4145 |

**81% accuracy** means the model correctly classifies 81 out of 100 tweets. For a dataset of 1.6 million tweets with noisy, automatically-generated labels (assigned by emoticons, not human reviewers), this is a solid result.

### Why Not 95%+ Accuracy?

Several factors make this a challenging task:

1. **Noisy labels** — Sentiment140 uses emoticons as proxies for sentiment. A tweet with `:)` is labeled positive, but it might contain sarcasm or mixed feelings.
2. **Short text** — Tweets are limited to 140 characters (at the time the dataset was created), giving the model very little context to work with.
3. **Sarcasm and nuance** — "Oh great, another Monday" is labeled positive (no sad emoticon) but is clearly sarcastic.
4. **Sequence length** — We truncate to 16 tokens, which may lose information from longer tweets.

## Prediction Pipeline

For new, unseen text, the prediction goes through the same pipeline:

```python
def testPreprocess(text, tokenizer):
    # 1. Clean: remove handles, URLs, special characters
    review = re.sub('@\S+|https?:\S+|http?:\S|[^A-Za-z0-9]+', ' ', text)
    # 2. Lowercase
    review = review.lower()
    # 3. Tokenize and POS-tag
    review = review.split()
    # 4. Remove stopwords (keep "not") and lemmatize
    processed_review = []
    for word, tag in pos_tag(review):
        ...
        if word not in stop_words:
            processed_review.append(lemmatizer.lemmatize(word, pos))
    # 5. Convert to sequences and pad
    sequences = tokenizer.texts_to_sequences([' '.join(processed_review)])
    padded = pad_sequences(sequences, maxlen=16, padding='post', truncating='post')
    return np.array(padded)
```

This is critical — the preprocessing for prediction must **exactly match** the preprocessing used during training. If you trained with lemmatization and stopword removal, you must do the same at prediction time. Otherwise, the tokenizer will encounter words it's never seen and map them to unknown tokens.

## Summary: The Full Training Pipeline

```
Raw tweets (1.6M)
    ↓
Preprocessing (clean, lowercase, lemmatize)
    ↓
Tokenize → Pad to length 16
    ↓
Split: 67% train / 33% test
    ↓
Build model (CNN + BiLSTM, two embeddings)
    ↓
Compile (binary cross-entropy, Adam, accuracy)
    ↓
Train with callbacks (reduce LR, early stop, checkpoint)
    ↓
Evaluate on test set → 81.03% accuracy
    ↓
Predict on new text
```

---

**Previous:** [← The Hybrid Architecture](04-hybrid-architecture.md)
