# Assignment 2: Sentiment Classification with Neural Language Models

CYSE 499-004, Fall 2026 — Stage 1

## Approach

I use a frozen `bert-base-uncased` encoder and a linear classification head (768 to 2). Long reviews are split into chunks of at most 510 content tokens, plus the two special tokens. I average the non-padding token vectors in each chunk and then average the chunk vectors. The final head uses feature scaling and weighted cross-entropy loss with weights [3.0, 1.0]. I selected the settings using stratified 5-fold cross-validation on the training data only.

## Results

| Metric | Result |
|---|---:|
| Cross-validation balanced accuracy | 82.78% |
| Public test accuracy | 79.25% (317/400) |
| Public test negative recall | 83.50% |
| Public test positive recall | 75.00% |

Public test confusion matrix (rows are true labels and columns are predicted labels, in order 0, 1): `[[167, 33], [50, 150]]`.

## Files

- `stage1_notebook.ipynb`: code, experiments, results and explanations.
- `requirements.txt`: Python package versions.
- `model_checkpoint/`: saved encoder, tokenizer, classifier head, scaler and settings.
- `public_test_predictions.csv`: predictions with columns `id,predicted_label`.
- `train.csv`, `public_test.csv`: course datasets needed to run the notebook.

## How to run

1. Use Python and Jupyter Notebook.
2. Install the libraries with `python -m pip install -r requirements.txt`.
3. Put `train.csv` and `public_test.csv` in the same folder as the notebook.
4. Open `stage1_notebook.ipynb` and run all cells in order to reproduce Stage 1. The encoder runs on CPU. Internet access is needed if the pretrained BERT files are not already cached locally.
5. The notebook creates the checkpoint, prediction CSV, requirements file and temporary embedding caches.

## Inference without retraining

Run only the code cells in Sections 1.1 (Setup) and 3.3 (Inference functions) in a fresh kernel, then use:

```python
model = load_checkpoint("model_checkpoint")
predictions = predict_reviews(["Example review text"], model)
print(predictions)
```

The labels are 0 for negative and 1 for positive. The saved checkpoint is loaded locally without downloading BERT. Stage 2 uses the submitted Stage 1 checkpoint without retraining.
