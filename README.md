# Road Accident Severity Prediction – Streamlit Dashboard

## Folder layout (keep all files together)
```
road_accident_app/
├── app.py
├── requirements.txt
├── xgb_model.pkl
├── preprocessor.pkl
├── label_encoder.pkl
├── input_columns.pkl
└── .streamlit/config.toml
```

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a GitHub repo (the .pkl files are ~1.3 MB, fine for GitHub).
2. Go to https://share.streamlit.io -> New app -> pick the repo, branch, and `app.py`.
3. Deploy.

## Important
`scikit-learn` is pinned to **1.6.1** because that is the version the pickles were created with.
Do not upgrade it, or the preprocessor will fail to load.
