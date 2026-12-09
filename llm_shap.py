import joblib
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import ollama
from pathlib import Path

from cvss_context import get_attack_context

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def load_shap_explanations(seed, load_dir="shap_explanations"):
    """Load saved SHAP explanations"""
    dir_path = Path(__file__).parent.resolve()
    
    load_path = dir_path / load_dir / f"shap_explanations_seed{seed}.joblib"

    data = joblib.load(load_path)

    return (
        data['model'],
        data['X_test'],
        data['X_train'],
        data['raw_explanation'],
        data['combined_explanation'],
        data['feature_groups'],
        data['label_names'],
        # data['attack_indices']
    )


def extract_attack_explanation(explanation):
    """Extract attack class explanation from SHAP explanation object"""
    if len(explanation.values.shape) == 3:
        # Multi-class explanation, extract attack class (class 1)
        attack_expl = shap.Explanation(
            values=explanation.values[:, :, 1],
            base_values=explanation.base_values[:, 1] if explanation.base_values.ndim > 1 else explanation.base_values,
            data=explanation.data,
            feature_names=explanation.feature_names
        )
    else:
        # Binary classification explanation
        attack_expl = explanation
    
    return attack_expl


def main(seed, attack_type="ransomware"):
    print(f"\n--- Processing SHAP values for (Seed {seed}, Attack: {attack_type}) ---")
        
    # Load SHAP explanation
    model, X_test, X_train, raw_expl, combined_expl, feature_groups, label_names = load_shap_explanations(seed)

    # For XGB
    # model, X_test, X_train, raw_expl, combined_expl, feature_groups, label_names = load_shap_explanations(seed, load_dir="shap_explanations_xgb")
        
    # Skip if loading failed
    if combined_expl is None:
        print(f"Skipping seed {seed} due to loading error")
        return
      
    
    # Get feature names from the model or data
    # feature_names = X_test.columns.tolist() if hasattr(X_test, 'columns') else [f'feature_{i}' for i in range(X_test.shape[1])]
        
    print(f"Label names: {label_names}")
    # print(f"Number of features: {len(feature_names)}")
    print(f"Explanation shape: {combined_expl.values.shape}")
        
    # Extract SHAP values for the positive class (attack)
    attack_combined_expl = extract_attack_explanation(combined_expl)
    attack_original_expl = extract_attack_explanation(raw_expl)
        
    # Calculate global importance (mean absolute SHAP)
    global_importances = np.abs(attack_combined_expl.values).mean(axis=0)
    feature_names = attack_combined_expl.feature_names

    # 2. Create a clean summary for the LLM
    summary_df = pd.DataFrame({
        'feature': feature_names,
        'importance': global_importances
    }).sort_values(by='importance', ascending=False)

    # Convert to a readable string format
    data_str = summary_df.to_string(index=False)

    # Model options: gemma4 (default 9b), gemma4:27b, gemma3:4b (local)
    ollama_model = "gemma4"

    cvss_context = get_attack_context(attack_type)

    prompt = f"""
You are a cybersecurity analyst assistant. A Random Forest IDS model has detected a {attack_type.upper()} attack.

{cvss_context}

Based on SHAP (Shapley Additive Explanations), here are the global feature importances ranked by their average impact on the model's output:

{data_str}

Using the CVSS 4.0 risk context and the SHAP feature importances above, provide a structured explanation for a SOC analyst covering:
1. Severity and impact: What does the CVSS score tell us about the risk level and what systems are affected?
2. Detection drivers: Which network features are the primary indicators of this attack and what do they reveal about the attack behaviour?
3. Recommended actions: What immediate steps should the analyst take given this risk level and the detected features?
    """

    response = ollama.generate(model=ollama_model, prompt=prompt)
    print(response["response"])

   

if __name__ == "__main__":
    # Seed lists by model and attack type
    # RF - DDoS:        [1,2,3,4,5,6,7,8,11,12,13,14,15,16,17,21,22,23,31,32,33,41,42,43,55,56,57,71,88,123]
    # RF - DDoS 1000:   [201,202,203,204,205,206,207,208,211,212,213,214,215,216,217,221,222,223,231,232,233,241,242,243,255,256,257,271,288,323]
    # RF - Ransomware:  [51,52,53,91,92,95,96,97,98,99,110,111,112,113,114,125,126,127,128,129,143,144,145,146,147,148,149,150,151,152]
    # XGB - DDoS:       [9,10,18,19,20,25,26,27,28,29,45,46,47,48,61,62,63,64,65,66,81,82,83,84,85,86,87,89,93,142]
    # XGB - DDoS 1000:  [209,210,218,219,220,225,226,227,228,229,245,246,247,248,261,262,263,264,265,266,281,282,283,284,285,286,287,289,293,342]
    # XGB - Ransomware: [72,73,74,75,76,77,78,101,102,103,104,105,106,107,108,121,122,130,131,132,133,134,135,136,137,138,139,161,162,163]

    main(51, attack_type="ransomware")



