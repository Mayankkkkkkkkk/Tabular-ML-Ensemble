# Advanced Tabular ML Ensemble

This is an **advanced** tabular machine learning project showcasing a realistic workflow for regression tasks:
- Synthetic but realistic dataset (stored in `data/`)
- Hyperparameter tuning with **Optuna** for LightGBM and XGBoost
- **Stacking ensemble** (LightGBM + XGBoost + RidgeCV final estimator)
- Model saving and evaluation
- **Streamlit demo app** to interactively predict prices
- Notebook for quick reproducibility

## Files
- `data/housing_tabular_synthetic.csv` — synthetic dataset
- `train.py` — runs Optuna tuning, trains models, builds stacking ensemble, saves `models/stacking_model.pkl`
- `models/stacking_model.pkl` — saved stacking model (created after running `train.py`)
- `main.py` — quick demo script to run a sample prediction
- `app/app.py` — Streamlit app for live demo
- `notebooks/` — notebook with EDA and training steps
- `requirements.txt` — required Python packages

## Quick start
1. Create venv & install:
```bash
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate    # Windows
pip install -r requirements.txt
```

2. Train (this runs Optuna tuning — may take time depending on trials):
```bash
python train.py
```

3. Run demo script:
```bash
python main.py
```

4. Run Streamlit app:
```bash
streamlit run app/app.py
```

## Notes
- The repository uses a synthetic dataset so it's self-contained. Replace `data/` with a real dataset for production usage.
- Optuna trials are intentionally small (15) for quick runs; increase `n_trials` in `train.py` for better tuning.
- SHAP and model explainability steps can be added to the notebook after training.