import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
import os

# Create plots directory if it doesn't exist
output_dir = 'plots'
os.makedirs(output_dir, exist_ok=True)

# --- 1. Graphical Representation of the ReLU Function ---
# Generate x values
x = np.linspace(-5, 5, 100)

# Calculate ReLU function
y_relu = np.maximum(0, x)

# Plotting
plt.figure(figsize=(8, 6))
plt.plot(x, y_relu, label='ReLU Function', color='blue')
plt.title('Graphical Representation of ReLU Function')
plt.xlabel('Input (x)')
plt.ylabel('Output (f(x))')
plt.grid(True)
plt.axvline(0, color='gray', linestyle='--', linewidth=0.8)
plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
plt.legend()
plt.savefig(os.path.join(output_dir, 'relu_function.png'))
plt.close() # Close the plot to free memory

# --- 2. Graphical Representation of the Sigmoid Function ---
# Generate x values
x = np.linspace(-5, 5, 100)

# Calculate Sigmoid function
y_sigmoid = 1 / (1 + np.exp(-x))

# Plotting
plt.figure(figsize=(8, 6))
plt.plot(x, y_sigmoid, label='Sigmoid Function', color='red')
plt.title('Graphical Representation of Sigmoid Function')
plt.xlabel('Input (x)')
plt.ylabel('Output (f(x))')
plt.grid(True)
plt.axvline(0, color='gray', linestyle='--', linewidth=0.8)
plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
plt.axhline(0.5, color='green', linestyle=':', linewidth=0.8, label='y=0.5')
plt.legend()
plt.savefig(os.path.join(output_dir, 'sigmoid_function.png'))
plt.close() # Close the plot to free memory

# --- 3. Graphical Representation of Underfitting and Overfitting ---
# 1. Generate synthetic data
np.random.seed(42)
X_synth = np.linspace(-3, 3, 100).reshape(-1, 1)
y_synth = 0.5 * X_synth**2 + X_synth + 2 + np.random.normal(0, 1.5, X_synth.shape)

# Split data into training and testing sets
X_train_synth, X_test_synth, y_train_synth, y_test_synth = train_test_split(X_synth, y_synth, test_size=0.3, random_state=42)

plt.figure(figsize=(12, 8))
plt.scatter(X_train_synth, y_train_synth, s=20, label='Training data', alpha=0.7)
plt.scatter(X_test_synth, y_test_synth, s=20, label='Test data', alpha=0.7, color='orange')

# 2. Underfitting Model (Linear Regression, degree=1)
poly_under = PolynomialFeatures(degree=1)
X_poly_under_train = poly_under.fit_transform(X_train_synth)
X_poly_under_test = poly_under.transform(X_test_synth)

model_under = LinearRegression()
model_under.fit(X_poly_under_train, y_train_synth)

y_pred_under_train = model_under.predict(X_poly_under_train)
y_pred_under_test = model_under.predict(X_poly_under_test)

mse_under_train = mean_squared_error(y_train_synth, y_pred_under_train)
mse_under_test = mean_squared_error(y_test_synth, y_pred_under_test)

plt.plot(X_synth, model_under.predict(poly_under.transform(X_synth)), color='red', linestyle='--', 
         label=f'Underfitting (Degree 1) - Train MSE: {mse_under_train:.2f}, Test MSE: {mse_under_test:.2f}')

# 3. Good Fit Model (Polynomial Regression, degree=2)
poly_good = PolynomialFeatures(degree=2)
X_poly_good_train = poly_good.fit_transform(X_train_synth)
X_poly_good_test = poly_good.transform(X_test_synth)

model_good = LinearRegression()
model_good.fit(X_poly_good_train, y_train_synth)

y_pred_good_train = model_good.predict(X_poly_good_train)
y_pred_good_test = model_good.predict(X_poly_good_test)

mse_good_train = mean_squared_error(y_train_synth, y_pred_good_train)
mse_good_test = mean_squared_error(y_test_synth, y_pred_good_test)

plt.plot(X_synth, model_good.predict(poly_good.transform(X_synth)), color='green', linestyle='-', 
         label=f'Good Fit (Degree 2) - Train MSE: {mse_good_train:.2f}, Test MSE: {mse_good_test:.2f}')

# 4. Overfitting Model (Polynomial Regression, degree=15)
poly_over = PolynomialFeatures(degree=15)
X_poly_over_train = poly_over.fit_transform(X_train_synth)
X_poly_over_test = poly_over.transform(X_test_synth)

model_over = LinearRegression()
model_over.fit(X_poly_over_train, y_train_synth)

y_pred_over_train = model_over.predict(X_poly_over_train)
y_pred_over_test = model_over.predict(X_poly_over_test)

mse_over_train = mean_squared_error(y_train_synth, y_pred_over_train)
mse_over_test = mean_squared_error(y_test_synth, y_pred_over_test)

plt.plot(X_synth, model_over.predict(poly_over.transform(X_synth)), color='purple', linestyle=':', 
         label=f'Overfitting (Degree 15) - Train MSE: {mse_over_train:.2f}, Test MSE: {mse_over_test:.2f}')

plt.title('Underfitting vs. Overfitting in Polynomial Regression')
plt.xlabel('Feature X')
plt.ylabel('Target y')
plt.ylim(y_synth.min() - 5, y_synth.max() + 5) # Adjust y-limits for better visualization
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(output_dir, 'underfitting_overfitting.png'))
plt.close() # Close the plot to free memory

# --- 4. Graphical Representation of Neural Networks using Dropout Stochastic Regularization ---

# Function to draw a neuron
def draw_neuron(ax, x, y, radius=0.15, text=None, color='lightblue', edgecolor='blue'):
    circle = plt.Circle((x, y), radius, color=color, edgecolor=edgecolor, linewidth=2, zorder=4)
    ax.add_artist(circle)
    if text:
        ax.text(x, y, text, ha='center', va='center', fontsize=9, weight='bold', color='black')

# Function to draw a connection
def draw_connection(ax, x1, y1, x2, y2, color='gray', linestyle='-', linewidth=1, alpha=0.7):
    ax.plot([x1, x2], [y1, y2], color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, zorder=1)

# Set up the plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), sharey=True)

# --- Panel 1: Neural Network without Dropout --- #
ax1.set_title('Neural Network (Training without Dropout)')
ax1.set_xlim(-0.5, 3.5)
ax1.set_ylim(-0.5, 3.5)
ax1.axis('off')

# Input Layer
input_neurons = [(0, 0), (0, 1), (0, 2), (0, 3)]
for i, (x, y) in enumerate(input_neurons):
    draw_neuron(ax1, x, y, text=f'X{i+1}')
ax1.text(0, 3.7, 'Input Layer', ha='center', va='bottom', fontsize=12, weight='bold')

# Hidden Layer 1
hidden1_neurons = [(1, 0.5), (1, 1.5), (1, 2.5)]
for i, (x, y) in enumerate(hidden1_neurons):
    draw_neuron(ax1, x, y, text=f'H1_{i+1}')
ax1.text(1, 3.7, 'Hidden Layer 1', ha='center', va='bottom', fontsize=12, weight='bold')

# Hidden Layer 2
hidden2_neurons = [(2, 1), (2, 2)]
for i, (x, y) in enumerate(hidden2_neurons):
    draw_neuron(ax1, x, y, text=f'H2_{i+1}')
ax1.text(2, 3.7, 'Hidden Layer 2', ha='center', va='bottom', fontsize=12, weight='bold')

# Output Layer
output_neuron = (3, 1.5)
draw_neuron(ax1, output_neuron[0], output_neuron[1], text='Y')
ax1.text(3, 3.7, 'Output Layer', ha='center', va='bottom', fontsize=12, weight='bold')

# Connections for Panel 1
for ix, iy in input_neurons:
    for hx, hy in hidden1_neurons:
        draw_connection(ax1, ix, iy, hx, hy)

for h1x, h1y in hidden1_neurons:
    for h2x, h2y in hidden2_neurons:
        draw_connection(ax1, h1x, h1y, h2x, h2y)

for h2x, h2y in hidden2_neurons:
    draw_connection(ax1, h2x, h2y, output_neuron[0], output_neuron[1])


# --- Panel 2: Neural Network with Dropout --- #
ax2.set_title('Neural Network (Training with Dropout)')
ax2.set_xlim(-0.5, 3.5)
ax2.set_ylim(-0.5, 3.5)
ax2.axis('off')

# Input Layer (all active)
for i, (x, y) in enumerate(input_neurons):
    draw_neuron(ax2, x, y, text=f'X{i+1}')
ax2.text(0, 3.7, 'Input Layer', ha='center', va='bottom', fontsize=12, weight='bold')

# Hidden Layer 1 (with some dropped out)
dropped_out_h1_indices = [1] # Example: H1_2 is dropped
for i, (x, y) in enumerate(hidden1_neurons):
    if i in dropped_out_h1_indices:
        draw_neuron(ax2, x, y, text=f'H1_{i+1}', color='lightgray', edgecolor='darkgray')
    else:
        draw_neuron(ax2, x, y, text=f'H1_{i+1}')
ax2.text(1, 3.7, 'Hidden Layer 1', ha='center', va='bottom', fontsize=12, weight='bold')

# Hidden Layer 2 (with some dropped out)
dropped_out_h2_indices = [0] # Example: H2_1 is dropped
for i, (x, y) in enumerate(hidden2_neurons):
    if i in dropped_out_h2_indices:
        draw_neuron(ax2, x, y, text=f'H2_{i+1}', color='lightgray', edgecolor='darkgray')
    else:
        draw_neuron(ax2, x, y, text=f'H2_{i+1}')
ax2.text(2, 3.7, 'Hidden Layer 2', ha='center', va='bottom', fontsize=12, weight='bold')

# Output Layer (all active)
draw_neuron(ax2, output_neuron[0], output_neuron[1], text='Y')
ax2.text(3, 3.7, 'Output Layer', ha='center', va='bottom', fontsize=12, weight='bold')

# Connections for Panel 2 (with dropout)
for i_idx, (ix, iy) in enumerate(input_neurons):
    for h1_idx, (h1x, h1y) in enumerate(hidden1_neurons):
        if h1_idx not in dropped_out_h1_indices:
            draw_connection(ax2, ix, iy, h1x, h1y)
        else:
            # Show dropped connections as dashed and lighter
            draw_connection(ax2, ix, iy, h1x, h1y, color='lightgray', linestyle=':', linewidth=0.5)

for h1_idx, (h1x, h1y) in enumerate(hidden1_neurons):
    for h2_idx, (h2x, h2y) in enumerate(hidden2_neurons):
        if h1_idx not in dropped_out_h1_indices and h2_idx not in dropped_out_h2_indices:
            draw_connection(ax2, h1x, h1y, h2x, h2y)
        else:
            draw_connection(ax2, h1x, h1y, h2x, h2y, color='lightgray', linestyle=':', linewidth=0.5)

for h2_idx, (h2x, h2y) in enumerate(hidden2_neurons):
    if h2_idx not in dropped_out_h2_indices:
        draw_connection(ax2, h2x, h2y, output_neuron[0], output_neuron[1])
    else:
        draw_connection(ax2, h2x, h2y, output_neuron[0], output_neuron[1], color='lightgray', linestyle=':', linewidth=0.5)

# Add a legend for dropout
ax2.text(2.5, 0.2, 'Light gray neurons/connections are temporarily dropped out.', fontsize=9, color='darkgray', ha='center', va='center', bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="lightgray", lw=1, alpha=0.8))

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'dropout_neural_network.png'))
plt.close() # Close the plot to free memory

#Precision-Recall Curves for All Models

from sklearn.metrics import precision_recall_curve, PrecisionRecallDisplay

plt.figure(figsize=(10, 8))

# Neural Network
precision_nn, recall_nn, _ = precision_recall_curve(y_test, y_pred_proba_nn)
disp_nn_pr = PrecisionRecallDisplay(precision=precision_nn, recall=recall_nn)
disp_nn_pr.plot(ax=plt.gca(), name=f'Neural Network (AUC = {roc_auc_score(y_test, y_pred_proba_nn):.2f})', color='blue')

# Logistic Regression
precision_lr, recall_lr, _ = precision_recall_curve(y_test, y_pred_proba_lr)
disp_lr_pr = PrecisionRecallDisplay(precision=precision_lr, recall=recall_lr)
disp_lr_pr.plot(ax=plt.gca(), name=f'Logistic Regression (AUC = {roc_auc_score(y_test, y_pred_proba_lr):.2f})', color='green')

# XGBoost
precision_xgb, recall_xgb, _ = precision_recall_curve(y_test, y_pred_proba_xgb)
disp_xgb_pr = PrecisionRecallDisplay(precision=precision_xgb, recall=recall_xgb)
disp_xgb_pr.plot(ax=plt.gca(), name=f'XGBoost (AUC = {roc_auc_score(y_test, y_pred_proba_xgb):.2f})', color='purple')

# Linear SVM
precision_lsvc, recall_lsvc, _ = precision_recall_curve(y_test, y_score_lsvc)
disp_lsvc_pr = PrecisionRecallDisplay(precision=precision_lsvc, recall=recall_lsvc)
disp_lsvc_pr.plot(ax=plt.gca(), name=f'LinearSVC (AUC = {roc_auc_score(y_test, y_score_lsvc):.2f})', color='orange')


plt.title('Precision-Recall Curves for All Models')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.grid(True)
plt.legend()
plt.savefig(os.path.join(PLOTS_DIR, 'all_models_precision_recall_curves.png'))
plt.show()
print(f"Precision-Recall curves for all models saved to {os.path.join(PLOTS_DIR, 'all_models_precision_recall_curves.png')}")