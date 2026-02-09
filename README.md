# Rice Yield Prediction System

This is an interactive **Streamlit-based web application** for predicting rice yield favorability using machine learning models trained on weather, temporal, and regional features. The app is built as part of a **research project**, integrating data preprocessing, model training, ensemble learning, real-time data support, and optional Telegram notifications.

**Note:** The dataset used in this research is **confidential** and is **not included** in this repository. If you need the dataset, please **contact the author** of the research work.

## Features

* Upload CSV and train multiple ML models:

  * Optimized Random Forest
  * Optimized Extra Trees
  * Stacked Ensemble (RF + ET + Ridge)
* Automatic model comparison and **best model selection** (based on RMSE)
* Full preprocessing pipeline:

  * Missing value handling
  * Scaling for numeric features
  * One-hot encoding for categorical features
* Manual input **or** real-time API data support
* Shows prediction score with yield potential status:

  * High / Moderate / Low
* Keeps a **recent prediction history**
* Optional **Telegram bot notifications** for predictions
* Modular and extensible ML pipeline using `scikit-learn`

## Tech Stack

* **Frontend / App:** Streamlit
* **Backend / ML:** Python, scikit-learn, NumPy, Pandas
* **Models:** RandomForest, ExtraTrees, Ridge (Stacked Ensemble)
* **API Integration:** Requests
* **Notifications:** Telegram Bot API

## Project Structure

```
.
├── app.py          # Main Streamlit application
├── README.md       # Project documentation
└── (dataset not included - confidential)
```

## How to Run

1. Clone the repository:

```bash
git clone <your-repo-link>
cd <your-repo-folder>
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run app.py
```

4. Open the app in your browser (Streamlit will show the local URL).

## Dataset Access (Important)

The dataset used in this project is part of a **research work and is confidential**.
It is **not publicly shared** in this repository.

To obtain the dataset, **please contact the author** of the research and request access with proper justification.

## Model Training Workflow

1. Upload the CSV file from the sidebar
2. Click **Train Models**
3. The app will:

   * Preprocess data
   * Split into train/test
   * Train all models
   * Evaluate them using RMSE, R², and MAE
   * Automatically select the **best model**
4. The trained models are stored in session memory for prediction

## Making Predictions

You can choose between:

* **Manual Input** (enter weather and related features)
* **Real-time API** (fetch live data from a configured endpoint)

Then:

* Select a model (or use the best one automatically)
* Click **Predict Yield**
* View:

  * Predicted yield score
  * Model used
  * Yield potential category
  * Prediction history

## Telegram Notifications

You can enable Telegram alerts from the sidebar by providing:

* Your **Bot Token**
* Your **Chat ID**

When enabled, every prediction will be sent to your Telegram chat with:

* Score
* Model used
* Status
* Location and season
* Timestamp
* Data source

## Research and Ethical Note

This application is developed as part of an **academic research project**.
Please **do not attempt to use or redistribute the dataset** without the author’s permission.
