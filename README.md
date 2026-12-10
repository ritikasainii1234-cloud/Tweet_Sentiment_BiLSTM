# Tweet Sentiment Classification using Bidirectional LSTM (PyTorch)

Sentiment classification of tweets using recurrent neural networks in PyTorch, developed as an implementation of the Twitter sentiment classification work associated with my AI/ML internship at the Open Source Intelligence Lab, IIT Guwahati.

## Notebook

- `Tweet_Sentiment_BiLSTM.ipynb`: Bidirectional LSTM for 3-class tweet sentiment classification using TweetEval, including model evaluation and error analysis.

## Dataset

TweetEval (sentiment), loaded using Hugging Face `datasets`.

- Test set: 12,284 tweets
- Classes: Negative, Neutral, Positive

## Model Architecture

- Text cleaning and vocabulary construction (minimum frequency: 2)
- Sequence padding to 40 tokens
- Embedding layer (128 dimensions)
- Bidirectional LSTM (128 hidden units)
- Dropout (0.3)
- Linear classification layer (3 classes)

## Training Configuration

- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 8
- Batch size: 64
- Best checkpoint selected using validation accuracy.

## Results (Test Set)

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Negative | 0.581 | 0.474 | 0.522 |
| Neutral | 0.601 | 0.628 | 0.614 |
| Positive | 0.515 | 0.616 | 0.561 |

**Accuracy: 57.6% | Macro F1: 0.566**

## Error Analysis

Out of 12,284 test tweets, 5,211 were misclassified.

Approximately 90% of the errors involved the neutral class. The largest confusion pattern was negative tweets predicted as neutral (1,733 tweets).

Sampled errors revealed common challenges such as:

- Sarcasm
- Implicit negativity in headline-style tweets
- Mixed sentiment
- Opinion-less tweets, including stock tickers and name lists

## Possible Improvements

- Pretrained word embeddings such as GloVe
- Retaining emojis during preprocessing
- Class weighting to address class imbalance
- Fine-tuning transformer-based models

## How to Run

Open the notebook in Google Colab, select a T4 GPU runtime if available, and execute all cells.
