# Imports
import os
import joblib
import pandas as pd
import numpy as np
import shap
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split # GridSearchCV
from sklearn.metrics import classification_report # make_scorer, f1_score
from sklearn.ensemble import RandomForestClassifier


# Set seeds for reproducibility
def set_all_seeds(seed):
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)


# Load and preprocess data for a specific attack type (binary classification)
def load_data(attack_type, dataset='TON_IoT'):
    dir_path = Path(__file__).parent.resolve()
    
    if dataset == 'TON_IoT':
        return load_ton_iot_data(attack_type, dir_path)
    elif dataset == 'CICIoT2023':
        return load_ciciot2023_data(attack_type, dir_path)
    elif dataset == 'CICIOT23':
        return load_ciciot23_data(attack_type, dir_path)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")


# Load and preprocess TON_IoT dataset
def load_ton_iot_data(attack_type, dir_path):
    """Load and preprocess TON_IoT dataset"""
    df = pd.read_csv(str(dir_path) + "/Data/TON_IoT_train_test_network.csv")
    df.columns = df.columns.str.strip()

    drop_cols = ['src_ip', 'src_port', 'dst_ip', 'label', 'src_ip_bytes', 'dst_ip_bytes']
    df = df.drop([col for col in drop_cols if col in df.columns], axis=1)
    df = df.rename(columns={'type': 'label'})
    df = df[df['label'].isin([attack_type, 'normal'])]

    constant_cols = [col for col in df.columns if df[col].nunique() == 1]
    df = df.drop(constant_cols, axis=1)
    
    # Define expected columns for TON_IoT
    expected_categorical = [
        'dst_port','proto','service','conn_state','dns_query','dns_qclass','dns_qtype', 
        'dns_rcode', 'dns_AA', 'dns_RD','dns_RA','dns_rejected','ssl_version','ssl_cipher', 
        'ssl_resumed', 'ssl_established', 'ssl_subject','ssl_issuer','http_trans_depth', 
        'http_method','http_uri', 'http_version','http_status_code', 'http_user_agent', 
        'http_orig_mime_types','http_resp_mime_types','weird_name','weird_addl','weird_notice'
    ]

    expected_quantitative = [
        'duration','src_bytes','dst_bytes','missed_bytes','src_pkts','dst_pkts',
        'http_request_body_len','http_response_body_len'
    ]
    
    return df, expected_categorical, expected_quantitative


# Load and preprocess CICIoT2023 dataset
# Attacks are classified into 7 categories: DDoS, DoS, Recon, Web-based, Brute Force, Spoofing, and Mirai
def load_ciciot2023_data(attack_type, dir_path):
    """Load and preprocess CICIoT2023 dataset"""
    # Attack type mapping for CICIoT2023
    attack_mapping = {
        # 1 Benign - BENIGN
        'benign': ['BENIGN'],

        # 12 DDoS - DDOS-ACK_FRAGMENTATION, DDOS-UDP_FLOOD, DDOS-SLOWLORIS, DDOS-ICMP_FLOOD, DDOS-RSTFINFLOOD, DDOS-PSHACK_FLOOD, DDOS-HTTP_FLOOD,
        #           DDOS-UDP_FRAGMENTATION, DDOS-ICMP_FRAGMENTATION, DDOS-TCP_FLOOD, DDOS-SYN_FLOOD, DDOS-SYNONYMOUSIP_FLOOD
        'ddos': ['DDOS-ACK_FRAGMENTATION', 'DDOS-UDP_FLOOD', 'DDOS-SLOWLORIS', 'DDOS-ICMP_FLOOD', 'DDOS-RSTFINFLOOD', 'DDOS-PSHACK_FLOOD', 
                 'DDOS-HTTP_FLOOD', 'DDOS-UDP_FRAGMENTATION', 'DDOS-ICMP_FRAGMENTATION', 'DDOS-TCP_FLOOD', 'DDOS-SYN_FLOOD', 'DDOS-SYNONYMOUSIP_FLOOD'],

        # 4 DoS - DOS-TCP_FLOOD, DOS-HTTP_FLOOD, DOS-SYN_FLOOD, DOS-UDP_FLOOD
        'dos': ['DOS-TCP_FLOOD', 'DOS-HTTP_FLOOD', 'DOS-SYN_FLOOD', 'DOS-UDP_FLOOD'],
        
        # 5 Recon - RECON-PINGSWEEP, RECON-OSSCAN, VULNERABILITYSCAN, RECON-PORTSCAN, RECON-HOSTDISCOVERY
        'recon': ['RECON-PINGSWEEP', 'RECON-OSSCAN', 'VULNERABILITYSCAN', 'RECON-PORTSCAN', 'RECON-HOSTDISCOVERY'],

        # 6 Web-based - SQLINJECTION, COMMANDINJECTION, BACKDOOR_MALWARE, UPLOADING_ATTACK, XSS, BROWSERHIJACKING
        'web_based': ['SQLINJECTION', 'COMMANDINJECTION', 'BACKDOOR_MALWARE', 'UPLOADING_ATTACK', 'XSS', 'BROWSERHIJACKING'],

        # 1 Brute Force - DICTIONARYBRUTEFORCE
        'brute_force': ['DICTIONARYBRUTEFORCE'],

        # 2 Spoofing - MITM-ARPSPOOFING, DNS_SPOOFING
        'spoofing': ['MITM-ARPSPOOFING', 'DNS_SPOOFING'],

        # 3 Mirai - MIRAI-GREIP_FLOOD, MIRAI-GREETH_FLOOD, MIRAI-UDPPLAIN
        'mirai': ['MIRAI-GREIP_FLOOD', 'MIRAI-GREETH_FLOOD', 'MIRAI-UDPPLAIN'] 
    }
    
    # Get the list of attack files for the specified attack type
    if attack_type.lower() in attack_mapping:
        attack_files = attack_mapping[attack_type.lower()]
    else:
        # If attack_type is not in mapping, treat it as a specific attack file name
        attack_files = [attack_type]

    # Path to CICIoT2023 data folder
    data_folder = dir_path / "Data" / "CICIoT2023"

    # Load all merged CSV files (Merged01.csv to Merged63.csv)
    merged_files = sorted(data_folder.glob("Merged*.csv"))
    print(f"Found {len(merged_files)} merged CSV files in {data_folder}")

    if not merged_files:
        raise ValueError(f"No merged CSV files found in {data_folder}. Expected files named 'Merged01.csv' to 'Merged63.csv'")
  
    # Load all merged files
    all_dfs = []
    for file_path in merged_files:
        try:
            df = pd.read_csv(file_path)
            all_dfs.append(df)
            print(f"Loaded {file_path.name} with {len(df)} rows")
        except Exception as e:
            print(f"Error loading {file_path.name}: {e}")
            continue
    
    if not all_dfs:
        raise ValueError("No data loaded from merged files")

    # Combine all data
    df = pd.concat(all_dfs, ignore_index=True)
    print(f"Total samples loaded: {len(df)}")
    
    # Clean column names
    df.columns = df.columns.str.strip()

    # The label column is named 'Label' in your dataset
    # Convert label to binary (attack = 1, normal = 0)
    if 'Label' in df.columns:
        # Check if the label column contains attack type names or binary values
        if df['Label'].dtype == 'object':
            # Get the attack types we want to keep based on attack_type parameter
            if attack_type.lower() in attack_mapping:
                target_attacks = attack_mapping[attack_type.lower()]
            else:
                target_attacks = [attack_type]
            
            print(f"Target attack types for '{attack_type}': {target_attacks}")
            
            # Filter to keep only normal and the target attack types
            normal_mask = df['Label'].str.upper() == 'NORMAL'
            attack_mask = df['Label'].isin(target_attacks)
            
            # Also check if any labels might be in different case or format
            if attack_mask.sum() == 0:
                print("No exact matches found, trying case-insensitive matching...")
                attack_mask = df['Label'].str.upper().isin([a.upper() for a in target_attacks])
            
            df = df[normal_mask | attack_mask]
            print(f"Filtered to {len(df)} samples (normal + {attack_type} attacks)")
            
            # Convert to binary labels
            df['label'] = df['Label'].apply(lambda x: 0 if str(x).upper() == 'NORMAL' else 1)
        else:
            # If numeric labels, assume 0 = normal, 1+ = attack
            df['label'] = (df['Label'] != 0).astype(int)
    else:
        raise ValueError("'Label' column not found in the dataset")
    
    print(f"Attack samples: {df['label'].sum()}, Normal samples: {len(df) - df['label'].sum()}")

    # Drop the original Label column as we now have 'label'
    df = df.drop('Label', axis=1)
    
    # Identify categorical and quantitative columns for CICIoT2023
    expected_categorical = [
        'Protocol Type', 'fin_flag_number', 'syn_flag_number', 'rst_flag_number', 'psh_flag_number',
        'ack_flag_number', 'ece_flag_number', 'cwr_flag_number',
        'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC', 
        'TCP', 'UDP', 'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv', 'LLC'
    ]
    
    expected_quantitative = [
        'Header_Length', 'Time_To_Live', 'Rate', 'ack_count', 'syn_count', 
        'fin_count', 'rst_count', 'Tot sum', 'Min', 'Max', 'AVG', 'Std', 
        'Tot size', 'IAT', 'Number', 'Variance'
    ]
    
    # Drop constant columns
    constant_cols = [col for col in df.columns if df[col].nunique() == 1]
    df = df.drop(constant_cols, axis=1)
    
    print(f"Final dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    return df, expected_categorical, expected_quantitative


# Load and preprocess CICIOT23 dataset (Kaggle version with train & test folders)
# Dataset can be found: https://www.kaggle.com/datasets/ahmedshahriarsakib/ciciot23
def load_ciciot23_data(attack_type, dir_path):
    
    # Attack type mapping for CICIOT23
    attack_mapping = {
        # DDoS attacks (12 types)
        'ddos': [
            'DDOS-ACK_FRAGMENTATION', 'DDOS-UDP_FLOOD', 'DDOS-SLOWLORIS', 'DDOS-ICMP_FLOOD', 
            'DDOS-RSTFINFLOOD', 'DDOS-PSHACK_FLOOD', 'DDOS-HTTP_FLOOD', 'DDOS-UDP_FRAGMENTATION', 
            'DDOS-ICMP_FRAGMENTATION', 'DDOS-TCP_FLOOD', 'DDOS-SYN_FLOOD', 'DDOS-SYNONYMOUSIP_FLOOD'
        ],
        # DoS attacks (4 types)
        'dos': ['DOS-TCP_FLOOD', 'DOS-HTTP_FLOOD', 'DOS-SYN_FLOOD', 'DOS-UDP_FLOOD'],
        # Recon attacks (5 types)
        'recon': ['RECON-PINGSWEEP', 'RECON-OSSCAN', 'VULNERABILITYSCAN', 'RECON-PORTSCAN', 'RECON-HOSTDISCOVERY'],
        # Web-based attacks (6 types)
        'web_based': ['SQLINJECTION', 'COMMANDINJECTION', 'BACKDOOR_MALWARE', 'UPLOADING_ATTACK', 'XSS', 'BROWSERHIJACKING'],
        # Brute Force attacks (1 type)
        'brute_force': ['DICTIONARYBRUTEFORCE'],
        # Spoofing attacks (2 types)
        'spoofing': ['MITM-ARPSPOOFING', 'DNS_SPOOFING'],
        # Mirai attacks (3 types)
        'mirai': ['MIRAI-GREIP_FLOOD', 'MIRAI-GREETH_FLOOD', 'MIRAI-UDPPLAIN']
    }

    # Path to CICIOT23 data folder
    data_folder = dir_path / "Data" / "CICIOT23"
    
    # Check if folder exists
    if not data_folder.exists():
        raise ValueError(f"Data folder not found: {data_folder}")
    
    # Define paths to train and test folders
    train_folder = data_folder / "train"
    test_folder = data_folder / "test"

    # Load train data
    train_file = train_folder / "train.csv"
    if not train_file.exists():
        raise ValueError(f"Train file not found: {train_file}")
    
    print(f"Loading train data from: {train_file}")
    train_df = pd.read_csv(train_file)
    print(f"Train data loaded: {len(train_df):,} rows")
    
    # Load test data
    test_file = test_folder / "test.csv"
    if not test_file.exists():
        raise ValueError(f"Test file not found: {test_file}")
    
    print(f"Loading test data from: {test_file}")
    test_df = pd.read_csv(test_file)
    print(f"Test data loaded: {len(test_df):,} rows")
    
    # Clean column names for both datasets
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
    
    print(f"Label column: '{label_col}'")
    print(f"Unique labels in train: {train_df[label_col].unique()[:10]}...")
    print(f"Unique labels in test: {test_df[label_col].unique()[:10]}...")

    # Get target attack labels
    if attack_type.lower() in attack_mapping:
        target_attacks = attack_mapping[attack_type.lower()]
    else:
        target_attacks = [attack_type]
    
    print(f"Target attack types for '{attack_type}': {target_attacks}")

    # Filter train data to keep only normal and target attack types
    train_df, train_label_info = filter_data_by_label(train_df, label_col, target_attacks)
    
    # Filter test data to keep only normal and target attack types
    test_df, test_label_info = filter_data_by_label(test_df, label_col, target_attacks)
    
    # Convert to binary labels for both datasets
    train_df['label'] = train_df[label_col].apply(lambda x: 0 if str(x).upper() == 'NORMAL' else 1)
    test_df['label'] = test_df[label_col].apply(lambda x: 0 if str(x).upper() == 'NORMAL' else 1)
    
    # Drop the original label column
    train_df = train_df.drop(label_col, axis=1)
    test_df = test_df.drop(label_col, axis=1)
    
    # Print label distribution
    print("\n" + "="*60)
    print("TRAIN SET LABEL DISTRIBUTION")
    print("="*60)
    print(f"Attack samples: {train_df['label'].sum():,}")
    print(f"Normal samples: {len(train_df) - train_df['label'].sum():,}")
    print(f"Total train samples: {len(train_df):,}")
    
    print("\n" + "="*60)
    print("TEST SET LABEL DISTRIBUTION")
    print("="*60)
    print(f"Attack samples: {test_df['label'].sum():,}")
    print(f"Normal samples: {len(test_df) - test_df['label'].sum():,}")
    print(f"Total test samples: {len(test_df):,}")
    
    # Drop constant columns from train (and also from test to keep consistency)
    constant_cols_train = [col for col in train_df.columns if train_df[col].nunique() == 1]
    constant_cols_test = [col for col in test_df.columns if test_df[col].nunique() == 1]

    # Keep only columns that are not constant in either dataset
    constant_cols = set(constant_cols_train) | set(constant_cols_test)
    if constant_cols:
        print(f"\nDropping {len(constant_cols)} constant columns: {list(constant_cols)[:5]}...")
        train_df = train_df.drop(columns=[col for col in constant_cols if col in train_df.columns], errors='ignore')
        test_df = test_df.drop(columns=[col for col in constant_cols if col in test_df.columns], errors='ignore')
    
    # Ensure both datasets have the same columns
    common_cols = set(train_df.columns) & set(test_df.columns)
    # Keep only common columns (excluding 'label')
    common_cols = [col for col in common_cols if col != 'label']
    
    # Add missing columns to test with zeros
    for col in train_df.columns:
        if col != 'label' and col not in test_df.columns:
            test_df[col] = 0
    
    # Remove columns from train that are not in test
    for col in test_df.columns:
        if col != 'label' and col not in train_df.columns:
            train_df[col] = 0
    
    # Reorder columns to match
    train_cols = [col for col in train_df.columns if col != 'label']
    test_cols = [col for col in test_df.columns if col != 'label']
    
    # Ensure both have the same columns in the same order
    all_cols = sorted(set(train_cols) | set(test_cols))
    for col in all_cols:
        if col not in train_df.columns:
            train_df[col] = 0
        if col not in test_df.columns:
            test_df[col] = 0
    
    # Keep label separate
    train_label = train_df['label']
    test_label = test_df['label']
    
    # Reorder columns
    train_df = train_df[all_cols + ['label']]
    test_df = test_df[all_cols + ['label']]
    
    # Identify categorical and quantitative columns
    expected_categorical = [
        'Protocol Type', 'fin_flag_number', 'syn_flag_number', 'rst_flag_number', 'psh_flag_number',
        'ack_flag_number', 'ece_flag_number', 'cwr_flag_number',
        'HTTP', 'HTTPS', 'DNS', 'Telnet', 'SMTP', 'SSH', 'IRC', 
        'TCP', 'UDP', 'DHCP', 'ARP', 'ICMP', 'IGMP', 'IPv', 'LLC'
    ]
    
    expected_quantitative = [
        'Header_Length', 'Time_To_Live', 'Rate', 'ack_count', 'syn_count', 
        'fin_count', 'rst_count', 'Tot sum', 'Min', 'Max', 'AVG', 'Std', 
        'Tot size', 'IAT', 'Number', 'Variance'
    ]
    
    print(f"\nFinal train shape: {train_df.shape}")
    print(f"Final test shape: {test_df.shape}")
    
    return train_df, test_df, expected_categorical, expected_quantitative


def filter_data_by_label(df, label_col, target_attacks):
    """Filter dataframe to keep only normal and target attack types"""
    
    # Check if labels are strings or numeric
    if df[label_col].dtype == 'object':
        # String labels
        normal_mask = df[label_col].str.upper() == 'NORMAL'
        
        # Case-insensitive matching for attack types
        attack_mask = df[label_col].str.upper().isin([a.upper() for a in target_attacks])
        
        # If no attacks found, try partial matching
        if attack_mask.sum() == 0:
            print("No exact matches found, trying partial matching...")
            attack_mask = pd.Series(False, index=df.index)
            for attack in target_attacks:
                attack_mask = attack_mask | df[label_col].str.upper().str.contains(attack.upper(), na=False)
    else:
        # Numeric labels (0 = normal, others = attack)
        normal_mask = df[label_col] == 0
        attack_mask = df[label_col] > 0
    
    # Apply filter
    df_filtered = df[normal_mask | attack_mask]
    print(f"Filtered to {len(df_filtered):,} samples (normal + attack types)")
    
    return df_filtered, {'normal': normal_mask.sum(), 'attack': attack_mask.sum()}


# Check the label distribution in the dataset
def inspect_labels(df):
    """Quick inspection of labels in the dataset"""
    print("\n" + "="*60)
    print("QUICK LABEL INSPECTION")
    print("="*60)
    
    # Check which label column exists
    if 'Label' in df.columns:
        labels = df['Label']
        col_name = 'Label'
    elif 'label' in df.columns:
        labels = df['label']
        col_name = 'label'
    else:
        print("No label column found!")
        return
    
    print(f"Label column: '{col_name}'")
    print(f"Data type: {labels.dtype}")
    print(f"Number of samples: {len(labels):,}")
    print(f"Number of unique labels: {labels.nunique()}")
    
    print("\nLabel value counts:")
    print("-"*60)
    value_counts = labels.value_counts()
    
    for label, count in value_counts.items():
        pct = count / len(labels) * 100
        print(f"  {str(label):<30} {count:>10,} ({pct:>6.2f}%)")
    
    # Check for NORMAL/BENIGN labels
    normal_keywords = ['NORMAL', 'BENIGN', 'normal', 'benign', '0']
    attack_count = 0
    normal_count = 0
    
    for label in value_counts.index:
        if any(keyword in str(label).upper() for keyword in ['NORMAL', 'BENIGN']):
            normal_count += value_counts[label]
        else:
            attack_count += value_counts[label]
    
    print("\nSummary:")
    print(f"  Normal samples: {normal_count:,} ({normal_count/len(labels)*100:.2f}%)")
    print(f"  Attack samples: {attack_count:,} ({attack_count/len(labels)*100:.2f}%)")
    print("="*60 + "\n")
    
    return value_counts


# Get indices of attack samples in the test set for evaluation
def get_attack_positions(y_test, n_instances=100):
    attack_positions = np.where(y_test.values == 1)[0]
    if len(attack_positions) == 0:
        print("Warning: No attack samples found in test set")
        return []
    n_instances = min(n_instances, len(attack_positions))
    selected_positions = np.random.choice(attack_positions, n_instances, replace=False)
    return selected_positions.tolist()



# Main method to train Random Forest, compute SHAP values, and save data for robustness experiments
def main(seed, attack_type, dataset='TON_IoT'):
    print(f"Experiment started with seed number {seed}")
    print(f"Dataset: {dataset}, Attack Type: {attack_type}")
    set_all_seeds(seed)

    # Load data
    df, expected_categorical, expected_quantitative = load_data(attack_type, dataset)
    
    # Quick inspection of labels
    inspect_labels(df)  

    # Ensure label is binary
    if 'label' in df.columns:
        if df['label'].dtype == 'object':
            df['label'] = (df['label'] != 'normal').astype(int)

    target = 'label'
    y_df = df[target]
    X_df = df.drop(target, axis=1)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_df, y_df, test_size=0.2, random_state=seed, stratify=y_df)

    attack_positions = get_attack_positions(y_test, n_instances=100)
    if not attack_positions:
        print("Warning: No attack samples in test set, using random samples")
        attack_positions = np.random.choice(len(y_test), 100, replace=False).tolist()


    # Identify categorical and quantitative columns
    categorical_cols = [col for col in expected_categorical if col in X_train.columns]
    quantitative_cols = [col for col in expected_quantitative if col in X_train.columns]

    # If no categorical columns found, try to identify them automatically
    if not categorical_cols:
        print("No categorical columns found in expected list, identifying automatically...")
        # Identify categorical columns based on data type
        categorical_cols = X_train.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
        # Also include columns with few unique values
        for col in X_train.columns:
            if col not in categorical_cols and X_train[col].nunique() <= 15:
                categorical_cols.append(col)
        # Remove any numeric columns from categorical
        categorical_cols = [col for col in categorical_cols if not pd.api.types.is_numeric_dtype(X_train[col])]

    # If no quantitative columns found, use remaining numeric columns
    if not quantitative_cols:
        print("No quantitative columns found in expected list, using numeric columns...")
        quantitative_cols = [col for col in X_train.columns if col not in categorical_cols and pd.api.types.is_numeric_dtype(X_train[col])]

    print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols[:5] if len(categorical_cols) > 5 else categorical_cols}")
    print(f"Quantitative columns ({len(quantitative_cols)}): {quantitative_cols[:5] if len(quantitative_cols) > 5 else quantitative_cols}")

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

    ''' If we want to find the most performant parameters
    # Hyperparameter tuning using grid search on a validation subset, use training data into train and validation (80/20 of original train)
    # X_tr, X_val, y_tr, y_val = train_test_split(X_train_df, y_train, test_size=0.2, random_state=seed, stratify=y_train)

    # Define parameter grid
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    }

    # Use F1-score as the optimization metric
    f1_scorer = make_scorer(f1_score, average='binary')  # binary classification

    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=seed),
        param_grid,
        scoring=f1_scorer,
        cv=3,  # 3-fold cross-validation on (X_tr, y_tr)
        n_jobs=-1,
        verbose=1
    )
    grid_search.fit(X_tr, y_tr)
    best_params = grid_search.best_params_
    print(f"Best hyperparameters found: {best_params}")
    print(f"Best cross-validation F1-score: {grid_search.best_score_:.4f}")

    # Train final model on full training set with best parameters
    rf_model = RandomForestClassifier(**best_params, random_state=seed)
    '''

    # Train Random Forest
    rf_model = RandomForestClassifier(random_state=seed)
    rf_model.fit(X_train_df, y_train)

    y_pred = rf_model.predict(X_test_df)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['normal', attack_type]))

    # Build categorical group info
    cat_group_info = {}
    for orig_col in categorical_cols:
        indices = [i for i, name in enumerate(feature_names) if name.startswith(orig_col + '_')]
        if indices:
            cat_group_info[orig_col] = indices

    # Quantitative indices
    quant_indices = list(range(len(quantitative_cols)))

    # Precompute SHAP values
    print("Computing SHAP values...")
    explainer = shap.TreeExplainer(rf_model, feature_perturbation='interventional', data=X_train_df)

    # Save all data needed for robustness experiments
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
        'dataset': dataset,
        'scaler': scaler,
        'categorical_cols': categorical_cols,
        'quantitative_cols': quantitative_cols
    }
    
    save_path = save_dir / f"rf_raw_data_{dataset}_seed{seed}.joblib"
    joblib.dump(data_to_save, save_path)

    print(f"Saved raw data to {save_path}")
    
    # return rf_model, X_train_df, X_test_df, y_train, y_test


'''
def main(seed, attack_type):
    print(f"Experiment started with seed number {seed}")
    set_all_seeds(seed)

    df = load_data(attack_type)
    df['label'] = (df['label'] != 'normal').astype(int)

    target = 'label'
    y_df = df[target]
    X_df = df.drop(target, axis=1)

    X_train, X_test, y_train, y_test = train_test_split(X_df, y_df, test_size=0.2, random_state=seed)

    attack_positions = get_attack_positions(y_test, n_instances=100)

    # Define expected columns
    expected_categorical = [
        'dst_port','proto','service','conn_state','dns_query','dns_qclass','dns_qtype', 'dns_rcode', 'dns_AA',
        'dns_RD','dns_RA','dns_rejected','ssl_version','ssl_cipher', 'ssl_resumed', 'ssl_established',
        'ssl_subject','ssl_issuer','http_trans_depth', 'http_method','http_uri', 'http_version','http_status_code',
        'http_user_agent', 'http_orig_mime_types','http_resp_mime_types','weird_name','weird_addl','weird_notice'
    ]

    expected_quantitative = [
        'duration','src_bytes','dst_bytes','missed_bytes','src_pkts','dst_pkts',
        'http_request_body_len','http_response_body_len'
    ]

    categorical_cols = [col for col in expected_categorical if col in X_train.columns]
    quantitative_cols = [col for col in expected_quantitative if col in X_train.columns]

    # Scale quantitative features
    scaler = MinMaxScaler()
    X_train_quant = scaler.fit_transform(X_train[quantitative_cols])
    X_test_quant = scaler.transform(X_test[quantitative_cols])

    # One-hot encode categorical features
    X_train_cat = pd.get_dummies(X_train[categorical_cols], columns=categorical_cols)
    X_test_cat = pd.get_dummies(X_test[categorical_cols], columns=categorical_cols)
    X_test_cat = X_test_cat.reindex(columns=X_train_cat.columns, fill_value=0)

    # Combine
    X_train_processed = np.concatenate([X_train_quant, X_train_cat], axis=1)
    X_test_processed = np.concatenate([X_test_quant, X_test_cat], axis=1)

    feature_names = quantitative_cols + list(X_train_cat.columns)
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names)

    # Train Random Forest (default hyperparameters BECAUSE good accuracy)
    rf_model = RandomForestClassifier(random_state=seed)
    rf_model.fit(X_train_df, y_train)

    y_pred = rf_model.predict(X_test_df)
    print(classification_report(y_test, y_pred, target_names=['normal', attack_type]))

    # Build categorical group info
    cat_group_info = {}
    for orig_col in categorical_cols:
        indices = [i for i, name in enumerate(feature_names) if name.startswith(orig_col + '_')]
        if indices:
            cat_group_info[orig_col] = indices

    # Quantitative indices
    quant_indices = list(range(len(quantitative_cols)))

    # Precompute SHAP values for the original attack samples
    explainer = shap.TreeExplainer(rf_model, feature_perturbation='interventional', data=X_train_df)

    # Save all data needed for robustness experiments
    save_dir = Path("robustness_data")
    save_dir.mkdir(exist_ok=True)
    joblib.dump({
        'model': rf_model,
        'explainer': explainer,
        'X_test': X_test_df,
        'X_train': X_train_df,
        'feature_names': feature_names,
        'quant_indices': quant_indices,
        'cat_group_info': cat_group_info,
        'attack_indices': attack_positions,
        'attack_type': attack_type,
    }, save_dir / f"rf_raw_data_seed{seed}.joblib")

    print(f"Saved raw data to {save_dir}/rf_raw_data_seed{seed}.joblib")
    '''


if __name__ == "__main__":
    # For CICIoT2023, you can choose from: ddos, dos, recon, web_based, brute_force, spoofing, mirai
    # For TON_IoT, you can choose from: backdoor, ddos, dos, injection, mitm, password, ransomware, scanning, xss
    
    # Default settings
    seed = 20
    dataset = 'CICIoT2023'  # or 'TON_IoT'
    attack_type = 'ddos'  # Choose from the attack types above
    
    # Optional: command line arguments
    '''
    # For use in Production code
    import sys

    # Parse command line arguments
    if len(sys.argv) > 1:
        seed = int(sys.argv[1])
    if len(sys.argv) > 2:
        attack_type = sys.argv[2]
    if len(sys.argv) > 3:
        dataset = sys.argv[3]
    '''

    print(f"Running experiment with:")
    print(f"  Seed: {seed}")
    print(f"  Attack Type: {attack_type}")
    print(f"  Dataset: {dataset}")
    
    main(seed, attack_type, dataset)