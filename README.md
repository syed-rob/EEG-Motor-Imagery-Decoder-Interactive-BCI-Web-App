# 02-120-Project-EEG-

EEG motor-imagery analysis (PhysioNet eegmmidb, subjects S001–S003). The EDF
recordings are in `data/`, so the app needs no downloads.

## Run the app locally

```
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Repository: `syed-rob/02-120-Project-EEG-`, branch: `main`, main file: `app.py`.
4. Under **Advanced settings**, pick the newest Python version offered.
5. Click **Deploy**.
