# Tweet Sentiment Classification using Bidirectional LSTM (PyTorch)

Sentiment classification of tweets using recurrent neural networks in PyTorch, developed as an implementation of the Twitter sentiment classification work associated with my AI/ML internship at the Open Source Intelligence Lab, IIT Guwahati.

## Notebook

- `Tweet_Sentiment_BiLSTM.ipynb`: Bidirectional LSTM for 3-class tweet sentiment classification using TweetEval, including model evaluation and error analysis.

## Dataset

TweetEval (sentiment), loaded using Hugging Face `datasets`.

- Training set: 45,615 tweets
- Validation set: 2,000 tweets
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
- Loss function: Cross Entropy Loss
- Best checkpoint selected using validation accuracy.

## Results (Test Set)

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Negative | 0.596 | 0.466 | 0.523 |
| Neutral | 0.599 | 0.679 | 0.637 |
| Positive | 0.556 | 0.575 | 0.565 |

**Accuracy: 59.0% | Macro F1: 0.575**

## Error Analysis

Out of 12,284 test tweets, 5,038 were misclassified.

Approximately 91.3% of the misclassification errors involved the neutral class.

The largest confusion pattern was negative tweets predicted as neutral (1,844 tweets).

Sampled errors revealed common challenges such as:

- Sarcasm
- Implicit negativity in headline-style tweets
- Mixed sentiment
- Opinion-less tweets, including stock tickers and name lists

## Possible Improvements

- Pretrained word embeddings such as GloVe
- Retaining emojis during preprocessing
- Class weighting to address class imbalance
- Hyperparameter tuning
- Fine-tuning transformer-based models such as BERTweet

## How to Run

Open the notebook in Google Colab, select a T4 GPU runtime if available, and execute all cells.
