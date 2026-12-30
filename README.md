
# 🛡️ SMS Spam Detector

An intelligent SMS Spam Detection application built using Python and Machine Learning. This project classifies SMS messages as **Spam** or **Ham (Not Spam)** using a trained Multinomial Naive Bayes model.

The application provides an interactive web interface built with Streamlit, allowing users to analyze SMS messages and view prediction confidence and probability scores.

## 🚀 Features

- SMS classification (Spam / Ham)
- Machine Learning using Multinomial Naive Bayes
- Text preprocessing and feature extraction
- CountVectorizer for text-to-numerical conversion
- Prediction confidence score
- Spam and Ham probability breakdown
- Prediction history
- Interactive Streamlit web interface
- Saved model and vectorizer for reuse

## 🧰 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- Seaborn
- Joblib

## 📂 Project Structure

```text
Spam_Detector/
│
├── dataset/
│   └── SMSSpamCollection
│
├── models/
│   ├── spam_model.pkl
│   └── vectorizer.pkl
│
├── notebooks/
│
├── app.py
├── main.py
├── test_saved_model.py
├── README.md
└── .gitignore
```

## 📊 Dataset

This project uses the SMS Spam Collection Dataset.

- Total Messages: 5,572
- Ham Messages: 4,825
- Spam Messages: 747

## 🧠 Machine Learning Workflow

1. Load the SMS dataset.
2. Explore and analyze the data.
3. Clean and preprocess SMS messages.
4. Convert text into numerical features using CountVectorizer.
5. Split the dataset into training and testing sets.
6. Train a Multinomial Naive Bayes classifier.
7. Evaluate model performance.
8. Save the trained model and vectorizer using Joblib.
9. Build an interactive web application using Streamlit.

## 📈 Model Performance

The model was evaluated on a test dataset containing 1,115 SMS messages.

| Metric | Score |
|---|---:|
| Accuracy | 98.30% |
| Spam Precision | 98.51% |
| Spam Recall | 88.59% |
| Spam F1-Score | 93.29% |

### Confusion Matrix

| | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 964 | 2 |
| Actual Spam | 17 | 132 |

## 💻 Installation

### 1. Clone the repository

```bash
git clone https://github.com/buildwithzaib/Spam-Detector.git
```

### 2. Open the project directory

```bash
cd Spam-Detector
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit joblib
```

## ▶️ Run the Application

Start the Streamlit application:

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## 🔍 How to Use

1. Open the Spam Detector application.
2. Enter an SMS message.
3. Click the Analyze Message button.
4. View the classification result.
5. Check the model confidence and probability breakdown.
6. Review your prediction history.

## 👨‍💻 Author

**Build With Zaib**

GitHub: [@buildwithzaib](https://github.com/buildwithzaib)

---

⭐ If you find this project useful, consider giving it a star!
