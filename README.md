# Fake News Detection using NLP

An end-to-end Natural Language Processing (NLP) project that classifies news articles as **REAL** or **FAKE** using **TF-IDF feature extraction** and a **Logistic Regression classifier**.  
The project includes model training, evaluation metrics, and an interactive **Streamlit web application** for real-time prediction.

---

## Features

- Text preprocessing and cleaning
- TF-IDF feature extraction
- Logistic Regression classification model
- Model evaluation (confusion matrix, ROC curve, PR curve)
- Interactive Streamlit web app for testing news text

---

## Project Structure

fake-news-detector
│
├── data
│   ├── True.csv
│   └── Fake.csv
│
├── outputs
│   ├── model.joblib
│   ├── vectorizer.joblib
│   ├── pipeline.joblib
│   ├── metrics.json
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── pr_curve.png
│
├── src
│   ├── text_clean.py
│   ├── utils.py
│   ├── train_model.py
│   ├── detect_fake_news.py
│   └── streamlit_app.py
│
└── requirements.txt


---

## Dataset

This project uses the **Fake and Real News Dataset** from Kaggle.

https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

The dataset was cleaned and balanced to create a simplified dataset for training and experimentation.

---

## Installation

Clone the repository

```bash
git clone https://github.com/shubh-angi01/fake_news_detection.git
cd fake_news_detection
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Train the Model

Run the training script:

```bash
python src/train_model.py --real data/True.csv --fake data/Fake.csv --text-col text --outdir outputs
```

This will train the model and generate evaluation metrics and charts.

---

## Run the Web App

Launch the Streamlit interface:

```bash
streamlit run src/streamlit_app.py
```

Open in browser:

```
http://localhost:8501
```

Enter a news headline or paragraph to analyze whether it is **REAL** or **FAKE**.

---

## Technologies Used

- Python  
- scikit-learn  
- pandas  
- numpy  
- matplotlib  
- Streamlit  

---

## Future Improvements

- Use transformer models such as **BERT** for better language understanding  
- Expand dataset for improved generalization  
- Deploy the application online