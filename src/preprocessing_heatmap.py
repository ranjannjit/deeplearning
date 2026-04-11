import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Define the base path for the data (ensure this matches where your file is located)
data_path = os.path.join('data', 'date_frauda_full_151k.csv')

# Create plots directory if it doesn't exist
output_dir = 'plots'
os.makedirs(output_dir, exist_ok=True)

# Load the dataset
try:
    df = pd.read_csv(data_path)
    print(f"Successfully loaded data from {data_path}. Shape: {df.shape}")
except FileNotFoundError:
    print(f"Error: Data file not found at {data_path}. Please ensure the file is present and the path is correct.")
    df = pd.DataFrame() # Create an empty DataFrame to avoid errors if file not found

# Identify numeric columns
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns

if not numeric_cols.empty:
    # Calculate the correlation matrix
    corr_matrix = df[numeric_cols].corr()

    # Plot the correlation heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
    plt.title('Correlation Heatmap of Numeric Variables')
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'))
    plt.close() # Close the plot to free memory
    print(f"Correlation heatmap saved to {os.path.join(output_dir, 'correlation_heatmap.png')}")
else:
    print("No numeric columns found to plot correlation.")
