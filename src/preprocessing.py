import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
import os
import seaborn as sns
import matplotlib.pyplot as plt

def load_data(path):
    return pd.read_csv(path)

def preprocess(df, test_size_ratio=0.3, random_state=42):
    X = df.drop("class", axis=1)
    y = df["class"]

    # Explicitly convert 'ip_address' to object type if it exists and is not already
    if 'ip_address' in X.columns and X['ip_address'].dtype != 'object':
        X['ip_address'] = X['ip_address'].astype(str)

    categorical_cols = X.select_dtypes(include=['object']).columns
    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns

    if not categorical_cols.empty:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

    if not numeric_cols.empty:
        scaler = StandardScaler()
        X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

    return train_test_split(X, y, test_size=test_size_ratio, random_state=random_state)

if __name__ == "__main__":
    # Define the base path for the data
    data_path = os.path.join('data', 'date_frauda_full_151k.csv')

    if os.path.exists(data_path):
        print(f"Loading data from {data_path}...")
        df = load_data(data_path)
        print("Data loaded successfully. First 5 rows:")
        print(df.head())

        # Initial dataset statistics
        print(f"\nInitial dataset shape: {df.shape[0]} rows, {df.shape[1]} columns")

        # Prepare X and y as they would be at the start of the preprocess function
        X_for_stats = df.drop("class", axis=1)
        y_for_stats = df["class"]

        # Explicitly convert 'ip_address' to object type for reporting
        if 'ip_address' in X_for_stats.columns and X_for_stats['ip_address'].dtype != 'object':
            X_for_stats['ip_address'] = X_for_stats['ip_address'].astype(str)

        # Identify categorical and numeric columns from X_for_stats
        categorical_cols_initial = X_for_stats.select_dtypes(include=['object']).columns
        numeric_cols_initial = X_for_stats.select_dtypes(include=['int64', 'float64']).columns

        print(f"\nCategorical variables (before encoding): {list(categorical_cols_initial)}")
        print(f"Numeric variables: {list(numeric_cols_initial)}")

        # Explicit print for number of columns before one-hot encoding
        print(f"\nNumber of feature columns before one-hot encoding: {X_for_stats.shape[1]}")

        # Display value counts for categorical variables
        if not categorical_cols_initial.empty:
            print("\nValue counts for categorical variables:")
            for col in categorical_cols_initial:
                print(f"--- {col} ---")
                print(df[col].value_counts())

        # Display descriptive statistics for numeric variables
        if not numeric_cols_initial.empty:
            print("\nDescriptive statistics for numeric variables:")
            print(df[numeric_cols_initial].describe())

        # Add correlation heatmap for numeric variables
        if not numeric_cols_initial.empty:
            print("\nGenerating correlation heatmap for numeric variables...")
            corr_matrix = X_for_stats[numeric_cols_initial].corr()
            plt.figure(figsize=(10, 8))
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=.5)
            plt.title('Correlation Heatmap of Numeric Variables (Before Preprocessing)')
            plt.show()
        else:
            print("No numeric columns found in the initial features to plot correlation heatmap.")


        print("\nPreprocessing data...")

        # Perform train-test split on the full dataset
        X_train, X_test, y_train, y_test = preprocess(df)


        # To get the column count after one-hot encoding on the full dataset before splitting,
        # we replicate the encoding part here for reporting purposes.
        temp_X_encoded = X_for_stats.copy()
        if not categorical_cols_initial.empty:
            temp_X_encoded = pd.get_dummies(temp_X_encoded, columns=categorical_cols_initial, drop_first=True)

        print(f"\nNumber of feature columns after one-hot encoding (based on full dataset): {temp_X_encoded.shape[1]}")

        # Confirm X and y contents and types (these refer to the *full* dataset before actual preprocessing)
        print(f"\nX (features) is of type: {type(X_for_stats)}")
        print(f"y (target) is of type: {type(y_for_stats)}")
        print(f"Does X contain 'class' column? {'class' in X_for_stats.columns}")
        print(f"Does y contain only 'class' data? {y_for_stats.name == 'class'}")

        print("\nPreprocessing complete. Shapes of split data:")
        print(f"X_train shape: {X_train.shape}")
        print(f"X_test shape: {X_test.shape}")
        print(f"y_train shape: {y_train.shape}")
        print(f"y_test shape: {y_test.shape}")
    else:
        print(f"Error: Data file not found at {data_path}. Please ensure the file is present.")
