# Disaster Tweet Classification

Classifies tweets as being about a real disaster (1) or not (0), using the
Kaggle competition [Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started).
The main notebook fine-tunes BERT in PyTorch with class-weighted loss and
then picks a decision threshold from a precision-recall trade-off.

## Contents

| Notebook | What it does |
|---|---|
| [01_bert_finetuning_pytorch.ipynb](notebooks/01_bert_finetuning_pytorch.ipynb) | Cleans tweets, fine-tunes `bert-base-uncased` with Hugging Face transformers and a PyTorch training loop, weights the loss by class frequency, searches decision thresholds from 0.50 to 0.90, and writes a Kaggle submission file. |
| [02_keras_distilbert_and_tfidf_smote.ipynb](notebooks/02_keras_distilbert_and_tfidf_smote.ipynb) | Earlier exploration built on the Keras NLP starter notebook: data exploration and cleaning, a DistilBERT classifier from Keras NLP, and TF-IDF features balanced with SMOTE. |

## Data

The training set has 7,613 labelled tweets and the test set 3,263 unlabelled
tweets. Each row has an id, an optional keyword, an optional location, the
tweet text and, for training rows, the target label. About 43% of training
tweets are labelled as disasters, which is why notebook 01 weights the loss
(class weights 0.878 for non-disaster and 1.161 for disaster).

The data is not stored in this repository, because Kaggle's rules do not
allow it to be redistributed. Download it with the script below.

## Method (notebook 01)

1. **Cleaning.** Remove links, HTML tags and non-letter characters, then
   lowercase.
2. **Split.** 80% training, 20% validation, fixed random seed (42).
3. **Tokenisation.** `bert-base-uncased` tokenizer, maximum 128 tokens.
4. **Model.** `BertForSequenceClassification` with two labels.
5. **Training.** 3 epochs, batch size 16, AdamW at a learning rate of 5e-5
   with a linear schedule, cross-entropy loss with class weights.
6. **Threshold search.** Instead of the default 0.5 cut-off on the
   predicted probability, test thresholds from 0.50 to 0.90 and keep the one
   with the best F1.

## Results (notebook 01, validation set of 1,523 tweets)

Validation accuracy by epoch: 0.790, 0.806, 0.804.

| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| 0.50 | 0.754 | 0.803 | 0.778 |
| 0.60 | 0.781 | 0.792 | 0.787 |
| 0.70 | 0.807 | 0.772 | 0.789 |
| **0.75** | **0.828** | **0.764** | **0.795** |
| 0.80 | 0.836 | 0.747 | 0.789 |
| 0.90 | 0.870 | 0.720 | 0.788 |

Raising the threshold from 0.50 to 0.75 trades about 4 points of recall for
7 points of precision and gives the best F1 (0.795). The predictions in the
submission file use 0.75.

**Caveat.** The threshold was chosen on the same validation set it is
reported on, so 0.795 is slightly optimistic. A cleaner setup would pick the
threshold on a separate slice of the training data, or by cross-validation.

## Setup

### Requirements

- Python 3.10 or newer
- About 2 GB of free disk space for the model weights
- A GPU is optional. On a CPU, one epoch of BERT training takes about 50
  minutes (measured in the original run). On a free Colab GPU it takes a few
  minutes.
- A Kaggle account, to download the data

### 1. Get the code

```bash
git clone https://github.com/ugochi-okafor/nlp-disaster-tweet-classification.git
cd nlp-disaster-tweet-classification
```

### 2. Create a virtual environment

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For notebook 02, also run `pip install -r requirements-keras.txt`. TensorFlow
and PyTorch in one environment can be large, so a second environment for
notebook 02 is a reasonable choice.

### 3. Download the data

1. Sign in to Kaggle, open the [competition page](https://www.kaggle.com/competitions/nlp-getting-started)
   and accept the rules.
2. Go to Kaggle > Settings > API > Create New Token. This downloads
   `kaggle.json`.
3. Move it into place:
   - macOS or Linux: `mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json`
   - Windows: move it to `C:\Users\<your name>\.kaggle\kaggle.json`
4. Run:

```bash
bash scripts/download_data.sh
```

This puts `train.csv`, `test.csv` and `sample_submission.csv` in `data/`.
Without the Kaggle tool, download the zip from the competition's Data tab and
unzip it into `data/`.

### 4. Run the notebooks

```bash
jupyter notebook notebooks/
```

Open `01_bert_finetuning_pytorch.ipynb` and run the cells in order. Each
notebook reads its data from `DATA_DIR = 'data'`, set in the cell near the
top. Run the notebooks from the repository root, or change `DATA_DIR` to the
full path of your data folder.

### Running on Google Colab

1. Open the notebook in Colab (File > Upload notebook).
2. Turn on a GPU: Runtime > Change runtime type > T4 GPU.
3. Upload the three CSV files into a folder called `data` in the Colab file
   panel, or mount Google Drive and set `DATA_DIR` to the Drive folder that
   holds them.

### Outputs

- `bert_disaster_tweet_model_1/`: the fine-tuned model, saved by notebook 01
- `submission1.csv`: Kaggle submission file with `id` and `target`

Both are ignored by git (see `.gitignore`), so trained weights are never
pushed by accident.

## Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: data/train.csv` | Run the download script, or set `DATA_DIR` to where the files are. |
| `401 Unauthorized` from the Kaggle tool | Accept the competition rules on Kaggle, and check `kaggle.json` is in `~/.kaggle/`. |
| Training is very slow | Use a GPU (Colab works), or lower `num_epochs` to 1 to test the pipeline. |
| `CUDA out of memory` | Lower the batch size from 16 to 8 in the training cell. |
| Warning about `HF_TOKEN` | Safe to ignore. The model downloads without a token. |

## Repository layout

```
notebooks/
  01_bert_finetuning_pytorch.ipynb
  02_keras_distilbert_and_tfidf_smote.ipynb
scripts/
  download_data.sh
data/                  CSV files go here (not tracked)
requirements.txt       notebook 01
requirements-keras.txt notebook 02
```

## License

MIT
