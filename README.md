# News Categorization

A news article classifier built as the final project of the Route AI & ML course. The app predicts the category of a news article: **World, Sports, Business, or Sci/Tech**.

## Demo
Demo link: (https://news-categorization-ceh2azqnvnvud2kfrn2bkh.streamlit.app/)

## Dataset
[AG News](https://huggingface.co/datasets/fancyzhx/ag_news): 120,000 training articles and 7,600 test articles across 4 balanced categories.

## Models and Results
| Model | Test Accuracy |
|---|---|
| TF-IDF + Linear SVM (tuned) | 0.917 |
| DistilBERT (fine-tuned) | 0.9439 |

DistilBERT is the final model used in the app.

## Project Structure
```plaintext
news_classifier/
├── app.py
├── model/
│   ├── __init__.py
│   ├── predict.py
│   └── preprocess.py
├── requirements.txt
├── README.md
└── .gitignore
```

The full experiments (EDA, preprocessing, baseline, tuning, fine-tuning, evaluation, export) are in the Jupyter notebook in this repository.

## How to Run Locally
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```
The fine-tuned model is hosted on Hugging Face (`mahmoudyousery/news-distilbert-agnews`) and is downloaded automatically on the first run.

## Contributions
This project was done individually by Mahmoud: all data analysis, modeling, evaluation, and the Streamlit application.