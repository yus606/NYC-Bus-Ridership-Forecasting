# NYC Bus Ridership Forecasting

End-to-end machine learning pipeline and interactive Streamlit dashboard for forecasting hourly MTA bus boardings on high-volume New York City routes (`M15` and `BX12`).

**Live Dashboard:** *(Paste your `https://....streamlit.app` link here after Step 5)*

---

## Key Results

Evaluated on held-out test data (`2023-01-01` to `2024-12-31` MTA open dataset):

| Model | MAE (Mean Absolute Error) | RMSE (Root Mean Squared Error) | Improvement vs. Baseline |
| :--- | :---: | :---: | :---: |
| **Weekly Seasonal Baseline** | 51.90 | 82.92 | — |
| **Gradient Boosting Regressor** | **33.06** | **53.07** | **-36.3% MAE / -36.0% RMSE** |

---

## Dashboard Preview

*(Optional: Add a screenshot to a `docs/` or `assets/` folder in this repo and link it here: `![Dashboard Preview](assets/dashboard.png)`)*

The Streamlit app allows users to:
- Filter hourly actual vs. predicted boardings by bus route (`M15`, `BX12`).
- Compare Gradient Boosting predictions directly against the weekly seasonal baseline.
- Inspect average and peak hourly boardings along with top predicted peak travel hours.

---

## Project Structure

```text
Bus-Ridership-Forecasting/
├── dashboard/
│   └── app.py                  # Interactive Streamlit dashboard
├── data/
│   ├── raw/                    # Downloaded MTA open data (ignored in git)
│   └── processed/
│       ├── gradient_boosting_model.joblib
│       └── test_predictions.csv
├── src/
│   ├── download_data.py        # Fetches MTA bus ridership data via Socrata API
│   └── train_model.py          # Feature engineering, baseline & Gradient Boosting training
└── README.md