# ☕ Gaussian Process Regression for Coffee Prices

![Coffee Forecast](static/Image1.png)
![Forecast Accuracy](static/Image2.png)

This project demonstrates **Gaussian Process Regression (GPR)** applied to historical coffee price data.  
It uses different **kernel functions** (e.g., Squared Exponential, Rational Quadratic, Sum kernels) to model both short-term fluctuations and long-term trends.  

The interactive dashboard is built with **Streamlit** and **Plotly**, allowing you to:
- Explore different kernels and hyperparameters (`σ_f`, `ℓ`, `α`, noise).
- Visualize the fitted mean, uncertainty bounds (±1σ, ±2σ, ±3σ).
- Compare the GPR forecast with the observed coffee price data.
- Inspect forecast accuracy via metrics and residual analysis.

---

## 📊 Features

- **Interactive Kernels**  
  Switch between different covariance functions:
  - Squared Exponential (RBF)
  - Rational Quadratic
  - Sum of Kernels

- **Forecast Visualization**  
  Plot GPR mean function with uncertainty bands.

- **Accuracy Metrics**  
  Display MSE, RMSE, MAE, and R² for model evaluation.

- **Residual Plot**  
  Check how predictions deviate from actual observations.

---

## 🛠️ Installation

Clone this repository:

```bash
git clone https://github.com/charshinbyte/GPR.git
cd GPR
streamlit run main.py
