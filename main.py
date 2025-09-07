import numpy as np
import plotly.graph_objects as go
import streamlit as st
from data import COFFEE_X, COFFEE_Y, COFFEE_HIGH, COFFEE_LOW
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

st.set_page_config(layout="wide")

class SquaredExponentialKernel:
    def __init__(self, sigma_f: float = 1, length: float = 1):
        self.sigma_f = sigma_f
        self.length = length
    
    def __call__(self, argument_1: np.array, argument_2: np.array) -> float:
        return float(self.sigma_f**2 *
                     np.exp(-(np.linalg.norm(argument_1 - argument_2) ** 2) /
                            (2 * self.length ** 2)))

class RationalQuadraticKernel:
    def __init__(self, sigma_f: float=1, length: float = 1, alpha : float = 0.3):
        self.sigma_f = sigma_f
        self.length = length
        self.alpha = alpha
    
    def __call__(self, argument_1: np.array, argument_2: np.array) -> float:
        return float(self.sigma_f ** 2 *
                     (1 + (np.linalg.norm(argument_1 - argument_2) ** 2) /
                            (2 * self.alpha * self.length ** 2)) ** -self.alpha)

class SumKernel:
    def __init__(self, kernels):
        self.kernels = kernels
    
    def __call__(self, x1, x2):
        return sum(k(x1, x2) for k in self.kernels)
    
def cov_matrix(x1: np.array, x2: np.array, covariance_function) -> np.array:
    return np.array([[covariance_function(a, b) for a in x1] for b in x2])

class GPR:
    def __init__(self, data_x: np.array, data_y: np.array,
                 covariance_function=RationalQuadraticKernel(),
                 white_noise_sigma: float = 0.0):
        self.noise = white_noise_sigma
        self.data_x = data_x
        self.data_y = data_y
        self.covariance_function = covariance_function

        # Precision matrix
        self.K = np.linalg.inv(
            cov_matrix(data_x, data_x, covariance_function) + 
            (self.noise ** 2 + 3e-7) * np.identity(len(data_x))
        )
        # Note to self, implement cholesky decomposition for improved efficiency

        self._memory = None
    
    def predict(self, at_values: np.array) -> np.array:
        k_lower_left = cov_matrix(self.data_x, at_values, self.covariance_function)
        k_lower_right = cov_matrix(at_values, at_values, self.covariance_function)
        
        # Mean
        mean_at_values = np.dot(
            k_lower_left,
            np.dot(self.data_y, self.K.T).T
        ).flatten()
        
        # Covariance
        cov_at_values = k_lower_right - np.dot(k_lower_left, np.dot(self.K, k_lower_left.T))
        cov_at_values += 3e-7 * np.ones(cov_at_values.shape[0])
        var_at_values = np.diag(cov_at_values) + self.noise**2
        
        self._memory = {
            'mean': mean_at_values,
            'covariance_matrix': cov_at_values,
            'variance': var_at_values
        }
        return mean_at_values

# --- Plot helpers ---
def line_scatter(x_lines, y_lines, visible=True, name='GPR Mean'):
    return go.Scatter(x=x_lines, y=y_lines, line=dict(color='blue', width=2),
                      name=name, visible=visible)

def dot_scatter(x_dots, y_dots, visible=True, name='Data'):
    return go.Scatter(x=x_dots, y=y_dots, mode='markers',
                      marker=dict(color='red', size=3),
                      name=name, visible=visible)

def uncertainty_area_scatter(x_lines, y_lower, y_upper, name='', visible=True):
    return go.Scatter(
        x=np.concatenate([x_lines, x_lines[::-1]]),
        y=np.concatenate([y_upper, y_lower[::-1]]),
        fill='toself',
        fillcolor='rgba(0,100,80,0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        name=name,
        showlegend=True,
        visible=visible
    )

def update_layout_of_graph(fig, title='Plot'):
    fig.update_layout(
        title=title,
        xaxis_title='Days',
        yaxis_title='Price',
        autosize=True,
        margin=dict(l=10, r=10, t=50, b=50)
    )
    return fig

def plot_GPR(data_x, data_y, model, x, visible=True) -> list:
    mean = model.predict(x)
    std = np.sqrt(model._memory['variance'])
    data = []
    for i in range(1, 4):
        data.append(
            uncertainty_area_scatter(
                x_lines=x,
                y_lower=mean - i * std,
                y_upper=mean + i * std,
                name=f"GPR mean ± {i}σ",
                visible=visible
            )
        )
    data.append(line_scatter(x_lines=x, y_lines=mean, visible=visible))
    data.append(dot_scatter(x_dots=COFFEE_X, y_dots=COFFEE_Y, visible=visible))
    return data

st.title("Gaussian Process Regression for Coffee Prices")


# Create two columns: left for sliders, right for plot
col1, col2 = st.columns([1, 4])  # Adjust widths: sliders column narrower
with col1:
    # Kernel selector
    kernel_choice = st.selectbox(
        "Select Kernel",
        ["SquaredExponential", "RationalQuadratic", "Sum of SE Kernels"]
    )

    if kernel_choice == "SquaredExponential":
        sigma_f = st.slider("Signal Variance (σ_f)", 0.1, 100.0, 10.0, 0.5)
        length = st.slider("Length Scale (ℓ)", 1.0, 50.0, 10.0, 1.0)

    elif kernel_choice == "RationalQuadratic":
        sigma_f = st.slider("Signal Variance (σ_f)", 0.1, 100.0, 10.0, 0.5)
        length = st.slider("Length Scale (ℓ)", 1.0, 50.0, 10.0, 1.0)
        alpha = st.slider("Alpha", 0.1, 100.0, 1.0, 0.1)

    elif kernel_choice == "Sum of SE Kernels":
        short_sigma_f = st.slider("Short-term σ_f", 0.1, 100.0, 10.0, 0.5)
        short_length = st.slider("Short-term ℓ", 1.0, 50.0, 5.0, 1.0)
        long_sigma_f = st.slider("Long-term σ_f", 0.1, 100.0, 80.0, 0.5)
        long_length = st.slider("Long-term ℓ", 1.0, 50.0, 25.0, 1.0)

    white_noise_sigma = st.slider("Observation Noise (σ_n)", 0.0, 5.0, 4.5, 0.1)
    x_max = st.slider("Interested Range", 420, 450, 440, 1)

with col2:
    x_values = COFFEE_X[::1]
    y_values = COFFEE_Y[::1]
    x = np.arange(0, x_max)

    # Build kernel depending on choice
    if kernel_choice == "SquaredExponential":
        kernel = SquaredExponentialKernel(sigma_f=sigma_f, length=length)

    elif kernel_choice == "RationalQuadratic":
        kernel = RationalQuadraticKernel(sigma_f=sigma_f, length=length, alpha=alpha)

    elif kernel_choice == "Sum of SE Kernels":
        k_short = SquaredExponentialKernel(sigma_f=short_sigma_f, length=short_length)
        k_long = SquaredExponentialKernel(sigma_f=long_sigma_f, length=long_length)
        kernel = SumKernel([k_short, k_long])

    # Model
    model = GPR(x_values, y_values, covariance_function=kernel, white_noise_sigma=white_noise_sigma)
    data = plot_GPR(data_x=x_values, data_y=y_values, x=x, model=model)

    # Plot
    fig = go.Figure(data=data)
    fig = update_layout_of_graph(fig, title=f"GPR with {kernel_choice} kernel, σ_n={white_noise_sigma}")
    st.plotly_chart(fig, use_container_width=True)
    
    # --- Accuracy metrics ---
    y_pred_train = model.predict(x_values)

    mse = mean_squared_error(y_values, y_pred_train)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_values, y_pred_train)
    r2 = r2_score(y_values, y_pred_train)

    with col1:
        st.markdown("### Forecast Accuracy (Train)")
        st.write(f"**MSE**: {mse:.4f}")
        st.write(f"**RMSE**: {rmse:.4f}")
        st.write(f"**MAE**: {mae:.4f}")
        st.write(f"**R²**: {r2:.4f}")

    # --- Residual plot ---
    residuals = y_values - y_pred_train
    res_fig = go.Figure()
    res_fig.add_trace(go.Scatter(
        x=x_values, y=residuals, mode="markers", name="Residuals", marker=dict(color="purple", size=6)
    ))
    res_fig.add_hline(y=0, line_dash="dash", line_color="black")  # reference line
    res_fig.update_layout(title="Residuals (Observed - Predicted)", xaxis_title="X", yaxis_title="Residual")
    st.plotly_chart(res_fig, use_container_width=True)

