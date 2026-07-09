# Machine Failure Detection

A Streamlit web app that predicts whether a machine is likely to fail based on sensor input values such as air temperature, process temperature, rotational speed, torque, and tool wear.

## Project Overview

This project uses a trained machine learning model to classify machine health into two categories:

- No Failure
- Failure

The app provides a simple and interactive interface where users can enter machine parameters and get a prediction instantly.

## Features

- Interactive Streamlit web interface
- Sidebar input controls for machine parameters
- Prediction result with confidence score
- Probability breakdown for both classes
- Easy to run locally and deploy online

## Project Structure

```text
Machine Failure Detection/
│
├── app.py                  # Streamlit application
├── requirements.txt       # Python dependencies
├── data/
│   └── ai4i2020.csv        # Dataset used for model training
├── models/
│   ├── machine_failure_model.pkl
│   ├── label_encoder.pkl
│   └── scaler.pkl
├── notebook/
│   └── Machine_Failure.ipynb
└── README.md
```

## Technologies Used

- Python
- Streamlit
- pandas
- scikit-learn
- pickle
- Jupyter Notebook

## Installation

1. Open PowerShell in the project folder.
2. Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

3. Install the required packages:

```powershell
pip install -r requirements.txt
```

## Running the App

Start the Streamlit app with:

```powershell
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## How to Use

1. Open the app in your browser.
2. Enter the machine details in the sidebar:
   - Machine Type
   - Air Temperature
   - Process Temperature
   - Rotational Speed
   - Torque
   - Tool Wear
3. Click the Predict Machine Failure button.
4. View the result:
   - Whether the machine is healthy or likely to fail
   - Confidence score
   - Probability for both classes

## Model Information

The app loads a pre-trained machine learning model from the models folder. The model is used to classify input values and return a prediction along with probability scores.

## Deployment

This app can be deployed to platforms such as:

- Streamlit Cloud
- Render
- Railway
- Hugging Face Spaces

For deployment, make sure:

- The app file is named app.py
- All dependencies are listed in requirements.txt
- The models folder is included in the repository
- The app uses paths relative to the project directory

## GitHub Upload Commands

If you want to upload the project to GitHub, run:

```powershell
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git push -u origin main
```

## Notes

- If the app does not load correctly, verify that the model files exist in the models folder.
- If you face dependency issues, make sure your Python environment matches the packages listed in requirements.txt.

## License

This project is for educational and demonstration purposes.
