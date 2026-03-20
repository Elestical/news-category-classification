# News Category Classification with DistilBERT

This repository contains a PyTorch and Hugging Face Transformers pipeline for multi-class text classification. The model categorizes news articles into one of 42 distinct categories (e.g., POLITICS, ENTERTAINMENT, WELLNESS) based on their concatenated headlines and short descriptions.

## Overview

*Note: This project was originally completed in September 2025.*

The project is split into two main Jupyter Notebooks:
1. **`TASK.ipynb`**: Handles data preprocessing, custom model creation, and the training loop.
2. **`TASK_predictions.ipynb`**: Handles loading the saved model, running inference on unseen test data, and evaluating performance.

### Key Features
* **Custom Architecture**: Uses `distilbert-base-uncased` to extract the `[CLS]` token's hidden state, followed by Layer Normalization, Dropout (30%), and a Linear classification head.
* **Data Processing**: Dynamically combines headlines and short descriptions, cleans whitespace, and tokenizes using `AutoTokenizer` with a max sequence length of 256. 
* **Data Splitting**: The primary source dataset (`data.json`) was subsequently converted and split into the required `train_data.json` and `test_data_modified.json` files used by the notebooks. During training, the data utilizes an **80/20 ratio** for training and validation, using stratified sampling to maintain class distribution.
* **Training Strategy**: Utilizes the `AdamW` optimizer, a linear learning rate scheduler with warmup, and dynamic gradient clipping.

## Project Structure

* `TASK.ipynb`: The training pipeline.
* `TASK_predictions.ipynb`: The evaluation and inference pipeline.
* `data.json`: The original source dataset.
* `train_data.json` & `test_data_modified.json`: The required split files generated from `data.json` and used directly by the notebooks (not tracked in Git due to size).
* `final_model.bin`: The saved model weights generated after running the training notebook (not tracked in Git due to file size).
* `.gitignore`: Specifies intentionally untracked files to ignore (like the model binaries, cache, and split datasets).

## Prerequisites

Ensure you have Python 3.8+ installed. You will need the following libraries to run the notebooks:

```bash
pip install torch transformers numpy pandas scikit-learn tqdm
