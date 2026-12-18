# 🥇 GoldVision – Gold Price Prediction

## Project Overview
GoldVision is a Machine Learning-based web application designed to predict gold prices using historical market data and Python.

The project retrieves updated gold market data, trains a Machine Learning model, and displays prediction results through a user-friendly website.

## Features
- Live gold market data collection using Yahoo Finance.
- Historical gold price analysis.
- Machine Learning model training.
- Automated daily dataset and model updates using Windows Task Scheduler.
- Interactive web application.
- Gold price prediction results.

## Technologies Used
- Python
- Machine Learning
- Pandas
- NumPy
- Scikit-learn
- Flask
- HTML
- CSS
- JavaScript
- Yahoo Finance API

## Project Structure
```text
GoldVision/
├── app.py
├── train_model.py
├── templates/
├── static/
├── dataset/
├── model/
└── requirements.txt
```

## How to Run

1. Clone the repository:
```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Train the model:
```bash
python train_model.py
```

4. Start the website:
```bash
python app.py
```

5. Open the local website in your browser.

## Automation
Windows Task Scheduler is configured to execute the model update script automatically according to its scheduled trigger.

## Project Objective
To explore historical gold price trends and build a machine learning application for gold price prediction.

## Author
Shyam Sundar

**Project:** GoldVision – Gold Price Prediction using Machine Learning
## Website Preview

![GoldVision Home Page](home-page.png)
