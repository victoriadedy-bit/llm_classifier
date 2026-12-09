# Imports
import os
import joblib
import pandas as pd
import numpy as np
import shap
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
import gc


# Set seeds for reproducibility
def set_all_seeds(seed):
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


# Load CICIoT2023 parquet dataset from Kaggle with pre-split train/test
# https://www.kaggle.com/datasets/stevemekam/cic-iot-attack-dataset-2023-clean-parquet-version
# Returns: train_df, test_df, expected_categorical, expected_quantitative

def load_ciciot23_parquet(attack_type, data_dir, sample_fraction=1.0):
    """
    Load CICIoT2023 parquet dataset with 8-class labels
    
    Parameters:
    -----------
    attack_type : str or list
        If str: one of 'BRUTE FORCE', 'DDOS', 'DOS', 'MIRAI', 'RECON', 'SPOOFING', 'WEB ATTACK'
        If list: list of attack category names
    data_dir : Path
        Directory containing train.parquet and test.parquet
    sample_fraction : float
        Fraction of data to sample (0-1)
    """
    
    # The labels are already categorised into 8 classes in the dataset
    # Define the 8 categories for easy reference
    ATTACK_CATEGORIES = ['BRUTE FORCE', 'DDOS', 'DOS', 'MIRAI', 'RECON', 'SPOOFING', 'WEB ATTACK']
    
    # Handle attack_type parameter
    if isinstance(attack_type, str):
        # Check if it's a single category
        if attack_type.upper() in [cat.upper() for cat in ATTACK_CATEGORIES]:
            # Find the correct case-sensitive version
            for cat in ATTACK_CATEGORIES:
                if cat.upper() == attack_type.upper():
                    target_attacks = [cat]
                    break
        else:
            # If not found, assume it's a specific attack type
            target_attacks = [attack_type]
            print(f"Warning: '{attack_type}' not in known categories. Using as-is.")
    elif isinstance(attack_type, list):
        target_attacks = attack_type
    else:
        raise ValueError(f"attack_type must be str or list, got {type(attack_type)}")
    
    print(f"Target attack categories: {target_attacks}")
    
    # Check if data_dir exists
    if not data_dir.exists():
        raise ValueError(f"Data directory not found: {data_dir}")
    
    dir_path = Path(__file__).parent.resolve()
    # Load train.parquet
    train_file = dir_path / data_dir / "train.parquet"
    if not train_file.exists():
        raise ValueError(f"Train file not found: {train_file}")
    
    print(f"\nLoading train.parquet...")
    train_df = pd.read_parquet(train_file)
    print(f"Train data loaded: {len(train_df):,} rows")
    
    # Load test.parquet
    test_file = dir_path / data_dir / "test.parquet"
    if not test_file.exists():
        raise ValueError(f"Test file not found: {test_file}")
    
    print(f"Loading test.parquet...")
    test_df = pd.read_parquet(test_file)
    print(f"Test data loaded: {len(test_df):,} rows")
    
    # Clean column names
    train_df.columns = train_df.columns.str.strip()
    test_df.columns = test_df.columns.str.strip()
    
    # Identify label column
    label_col = None
    for col in train_df.columns:
        if col.lower() == 'label':
            label_col = col
            break
    
    if label_col is None:
        raise ValueError("Label column not found in the dataset")
    
    print(f"\nLabel column: '{label_col}'")
    print(f"Train unique labels: {train_df[label_col].nunique()}")
    print(f"Test unique labels: {test_df[label_col].nunique()}")
    # Check unique labels in train and test
    # print(f"All unique labels in train: {sorted(train_df[label_col].unique())}")
    # print(f"All unique labels in test: {sorted(test_df[label_col].unique())}")
    
    # Filter train data to keep only normal and target attack types
    train_df = filter_and_label_data(train_df, label_col, target_attacks, "Train")   
    
    # Filter test data to keep only normal and target attack types
    test_df = filter_and_label_data(test_df, label_col, target_attacks, "Test")

    '''
    # Sample the data if specified
    if sample_fraction < 1.0:
        print(f"\nSampling {sample_fraction*100:.1f}% of the data...")
        train_df = train_df.sample(frac=sample_fraction, random_state=42)
        test_df = test_df.sample(frac=sample_fraction, random_state=42)
        print(f"Sampled train: {len(train_df):,} rows")
        print(f"Sampled test: {len(test_df):,} rows")
    '''

    # Drop constant columns (from train only, but also remove from test)
    constant_cols_train = [col for col in train_df.columns if col != 'label' and train_df[col].nunique() == 1]
    constant_cols_test = [col for col in test_df.columns if col != 'label' and test_df[col].nunique() == 1]
    
    # Keep only columns that are not constant in either dataset
    constant_cols = set(constant_cols_train) | set(constant_cols_test)
    if constant_cols:
        print(f"\nDropping {len(constant_cols)} constant columns")
        train_df = train_df.drop(columns=[col for col in constant_cols if col in train_df.columns], errors='ignore')
        test_df = test_df.drop(columns=[col for col in constant_cols if col in test_df.columns], errors='ignore')
    
    # Ensure both datasets have the same columns
    # Add missing columns to test with zeros
    for col in train_df.columns:
        if col != 'label' and col not in test_df.columns:
            test_df[col] = 0
            print(f"Added missing column to test: {col}")
    
    # Remove columns from train that are not in test
    for col in test_df.columns:
        if col != 'label' and col not in train_df.columns:
            train_df[col] = 0
            print(f"Added missing column to train: {col}")
    
    # Reorder columns to match
    all_cols = sorted([col for col in set(train_df.columns) | set(test_df.columns) if col != 'label'])
    train_df = train_df[all_cols + ['label']]
    test_df = test_df[all_cols + ['label']]
    
    # Define expected categorical and quantitative columns
    expected_categorical = ['Protocol Type']
    
    expected_quantitative = [
        'Header_Length', 'Time_To_Live', 'Rate', 'fin_flag_number', 'syn_flag_number', 'rst_flag_number',
        'psh_flag_number', 'ack_flag_number', 'ece_flag_number', 'cwr_flag_number',
        'ack_count', 'syn_count', 'fin_count', 'rst_count', 'ICMP', 'HTTP', 'HTTPS', 'DNS',
        'Telnet', 'SMTP', 'SSH', 'IRC', 'TCP', 'UDP', 'DHCP', 'ARP',  'IGMP', 'IPv', 'LLC',  
        'Tot sum', 'Min', 'Max', 'AVG', 'Std', 'Tot size', 'IAT', 'Number', 'Variance'
    ]
    
    return train_df, test_df, expected_categorical, expected_quantitative


def filter_and_label_data(df, label_col, target_attacks, dataset_name):
    """
    Filter dataframe to keep only benign and target attack types, 
    and convert to binary labels (0 = BENIGN, 1 = attack)
    
    For CICIOT23 dataset with 8 categories:
    - BENIGN = 0 (normal traffic)
    - All other attack categories = 1 (attack)
    
    Parameters:
    -----------
    df : DataFrame
        Input dataframe
    label_col : str
        Name of the label column
    target_attacks : list
        List of attack category names to keep (e.g., ['DDOS', 'DOS'])
    dataset_name : str
        Name for printing
    """
    
    original_len = len(df)
    
    # Check if labels are strings or numeric
    if df[label_col].dtype == "object":
        # String labels - BENIGN mask (exact match)
        normal_mask = df[label_col].str.upper() == "BENIGN"
        
        # Attack mask - since labels are already categories, use direct match
        attack_mask = df[label_col].str.upper().isin([a.upper() for a in target_attacks])
        
        # Print what was matched
        matched_attacks = df.loc[attack_mask, label_col].unique()
        if len(matched_attacks) > 0:
            print(f"{dataset_name}: Found attack categories: {matched_attacks}")
        else:
            print(f"{dataset_name}: WARNING - No attack categories found in target list: {target_attacks}")
            print(f"{dataset_name}: Available categories: {df[label_col].unique()}")
            
    else:
        # Numeric labels (0 = BENIGN, others = attack)
        normal_mask = df[label_col] == 0
        attack_mask = df[label_col] > 0
    
    # Apply filter (keep BENIGN + specified attack categories)
    df_filtered = df[normal_mask | attack_mask].copy()
    print(f"{dataset_name}: Filtered from {original_len:,} to {len(df_filtered):,} samples")
    
    # Convert to binary labels (0 for BENIGN, 1 for any attack)
    if df[label_col].dtype == 'object':
        df_filtered['label'] = df_filtered[label_col].apply(
            lambda x: 0 if str(x).upper() == 'BENIGN' else 1
        )
    else:
        df_filtered['label'] = (df_filtered[label_col] > 0).astype(int)
    
    # Print conversion statistics
    attack_count = df_filtered['label'].sum()
    benign_count = len(df_filtered) - attack_count
    benign_percentage = (benign_count / len(df_filtered)) * 100 if len(df_filtered) > 0 else 0
    attack_percentage = (attack_count / len(df_filtered)) * 100 if len(df_filtered) > 0 else 0
    
    print(f"{dataset_name}: After binary conversion - Attack: {attack_count:,} ({attack_percentage:.1f}%), BENIGN: {benign_count:,} ({benign_percentage:.1f}%)")
    
    # Print the original class distribution before dropping
    if len(df_filtered) > 0:
        print(f"{dataset_name}: Original class distribution:")
        class_counts = df_filtered[label_col].value_counts()
        for class_name, count in class_counts.items():
            percentage = (count / len(df_filtered)) * 100
            class_type = "BENIGN" if str(class_name).upper() == 'BENIGN' else "Attack"
            print(f"  - {class_name}: {count:,} ({percentage:.1f}%) [{class_type}]")
    else:
        print(f"{dataset_name}: WARNING - No samples after filtering!")
    
    # Drop the original label column
    df_filtered = df_filtered.drop(label_col, axis=1)

    gc.collect()
    
    return df_filtered


# Get indices of attack samples in the test set for evaluation
def get_attack_positions(y_test, n_instances=100):
    attack_positions = np.where(y_test.values == 1)[0]
    if len(attack_positions) == 0:
        print("Warning: No attack samples found in test set")
        return []
    n_instances = min(n_instances, len(attack_positions))
    selected_positions = np.random.choice(attack_positions, n_instances, replace=False)
    return selected_positions.tolist()


# Main method to train Random Forest on train.parquet and evaluate on test.parquet, compute SHAP values, and save data for robustness experiments
def main(seed, attack_type, data_dir, sample_fraction=1.0):
    
    print(f"Running experiment with:")
    print(f"  Seed: {seed}")
    print(f"  Attack Type: {attack_type}")
    print(f"  Data Directory: {data_dir}")
    print(f"  Sample Fraction: {sample_fraction}")

    set_all_seeds(seed)

    # Load data
    train_df, test_df, expected_categorical, expected_quantitative = load_ciciot23_parquet(attack_type, data_dir, sample_fraction)
    
    # Separate features and labels
    X_train = train_df.drop('label', axis=1)
    y_train = train_df['label']
    X_test = test_df.drop('label', axis=1)
    y_test = test_df['label']
    
    print(f"\nTrain feature matrix shape: {X_train.shape}")
    print(f"Test feature matrix shape: {X_test.shape}")

    # Get attack positions for evaluation
    attack_positions = get_attack_positions(y_test, n_instances=100)
    if not attack_positions:
        print("Warning: No attack samples in test set, using random samples")
        attack_positions = np.random.choice(len(y_test), 100, replace=False).tolist()

    # Identify categorical and quantitative columns
    categorical_cols = [col for col in expected_categorical if col in X_train.columns]
    quantitative_cols = [col for col in expected_quantitative if col in X_train.columns]

    # Auto-detect if needed
    if not categorical_cols:
        print("No categorical columns found, auto-detecting...")
        categorical_cols = X_train.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
        for col in X_train.columns:
            if col not in categorical_cols and X_train[col].nunique() <= 15:
                categorical_cols.append(col)
        categorical_cols = [col for col in categorical_cols if not pd.api.types.is_numeric_dtype(X_train[col])]

    if not quantitative_cols:
        print("No quantitative columns found, using numeric columns...")
        quantitative_cols = [col for col in X_train.columns if col not in categorical_cols and pd.api.types.is_numeric_dtype(X_train[col])]

    print(f"\nCategorical columns: {len(categorical_cols)}")
    print(f"Quantitative columns: {len(quantitative_cols)}")

    # Scale quantitative features
    scaler = MinMaxScaler()
    X_train_quant = scaler.fit_transform(X_train[quantitative_cols].fillna(0))
    X_test_quant = scaler.transform(X_test[quantitative_cols].fillna(0))

    # One-hot encode categorical features
    X_train_cat = pd.get_dummies(X_train[categorical_cols].fillna('unknown'), columns=categorical_cols)
    X_test_cat = pd.get_dummies(X_test[categorical_cols].fillna('unknown'), columns=categorical_cols)
    X_test_cat = X_test_cat.reindex(columns=X_train_cat.columns, fill_value=0)

    # Combine
    X_train_processed = np.concatenate([X_train_quant, X_train_cat], axis=1)
    X_test_processed = np.concatenate([X_test_quant, X_test_cat], axis=1)

    feature_names = quantitative_cols + list(X_train_cat.columns)
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names)

    # Train Random Forest on train data
    print("\nTraining Random Forest on train.parquet...")
    # rf_model = RandomForestClassifier(n_estimators=200, max_depth=20, min_samples_split=5, min_samples_leaf=2, random_state=seed, n_jobs=-1)
    rf_model = RandomForestClassifier(random_state=seed, n_jobs=-1)
    rf_model.fit(X_train_df, y_train)

    # Evaluate on test data
    print("\nEvaluating on test.parquet...")
    y_pred = rf_model.predict(X_test_df)

    # Handle both string and list for attack_type
    if isinstance(attack_type, str):
        target_names = ['benign', attack_type]
    else:
        # If it's a list, join them
        target_names = ['benign'] + attack_type

    print("\nClassification Report on Test Set:")
    print(classification_report(y_test, y_pred, target_names=target_names))

    # Build categorical group info
    cat_group_info = {}
    for orig_col in categorical_cols:
        indices = [i for i, name in enumerate(feature_names) if name.startswith(orig_col + '_')]
        if indices:
            cat_group_info[orig_col] = indices

    quant_indices = list(range(len(quantitative_cols)))

    # SHAP values
    print("\nComputing SHAP values...")
    explainer = shap.TreeExplainer(rf_model, feature_perturbation='interventional', data=X_train_df)

    # Save data
    save_dir = Path("robustness_data")
    save_dir.mkdir(exist_ok=True)
    
    data_to_save = {
        'model': rf_model,
        'explainer': explainer,
        'X_test': X_test_df,
        'X_train': X_train_df,
        'y_train': y_train,
        'y_test': y_test,
        'feature_names': feature_names,
        'quant_indices': quant_indices,
        'cat_group_info': cat_group_info,
        'attack_indices': attack_positions,
        'attack_type': attack_type,
        'dataset': 'CICIOT23_PARQUET',
        'scaler': scaler,
        'categorical_cols': categorical_cols,
        'quantitative_cols': quantitative_cols,
        'train_shape': X_train_df.shape,
        'test_shape': X_test_df.shape
    }
    
    save_path = save_dir / f"rf_raw_data_CICIOT23_PARQUET_seed{seed}.joblib"
    joblib.dump(data_to_save, save_path)

    print(f"\nSaved raw data to {save_path}")
    
    return rf_model, X_train_df, X_test_df, y_train, y_test


if __name__ == "__main__":
    # Configuration
    seed = 2
    attack_type = 'DDOS'  # Choose from: 'BRUTE FORCE', 'DDOS', 'DOS', 'MIRAI', 'RECON', 'SPOOFING', 'WEB ATTACK']
    
    # OR multiple attack_type = ['DDOS', 'DOS', 'RECON']

    # Path to your parquet data
    # Update this to your actual path where train.parquet and test.parquet are stored
    data_dir = Path("Data/CICIoT2023_Parquet")
    
    # Sample fraction (use 1.0 for full dataset, 0.1 for 10%, etc.)
    sample_fraction = 1.0  # Use 100% of the data
    
    '''
    # Optional command line arguments
    import sys
    if len(sys.argv) > 1:
        seed = int(sys.argv[1])
    if len(sys.argv) > 2:
        attack_type = sys.argv[2]
    if len(sys.argv) > 3:
        sample_fraction = float(sys.argv[3])
    '''
    
    main(seed, attack_type, data_dir, sample_fraction)

