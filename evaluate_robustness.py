# Imports
import os
import joblib
import numpy as np
import pandas as pd
import shap
from pathlib import Path
from robustness_utils import (add_gaussian_noise, perturb_categorical, top_k_overlap, embedding_similarity,
    explanation_to_text, llm_only_explanation, llm_shap_explanation, llm_judge_similarity
)



# Set seeds for reproducibility
def set_all_seeds(seed):
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

    os.environ["HF_TOKEN"] = os.getenv("HF_TOKEN", "")




# Compute SHAP values for a single sample
def compute_shap_for_sample(explainer, sample, class_idx=1):
    shap_vals = explainer.shap_values(sample.reshape(1, -1))
    if isinstance(shap_vals, list):
        # For binary classification, shap_values returns list of two arrays
        return shap_vals[class_idx][0]
    else:
        # Newer versions return array with shape (n_samples, n_features, n_classes)
        return shap_vals[0, :, class_idx]


def main(seed, n_samples, llm_models):
    print(f"Evaluation started with seed number {seed}")

    # data_path = Path(f"robustness_data/rf_raw_data_seed{seed}.joblib")
    data_path = Path(f"robustness_data/rf_raw_data_CICIOT23_PARQUET_seed{seed}.joblib")
    data = joblib.load(data_path)

    model = data['model']
    explainer = data['explainer']
    X_test = data['X_test']
    # X_train = data['X_train']
    feature_names = data['feature_names']
    quant_indices = data['quant_indices']
    cat_group_info = data['cat_group_info']
    attack_indices = data['attack_indices']
    attack_type = data['attack_type']

    # Handle if attack_type is a list (for backward compatibility)
    if isinstance(attack_type, list):
        attack_type = attack_type[0]  # Use first attack type for binary

    indices = attack_indices[:n_samples]

    results = []
    noise_levels = [0.05, 0.1, 0.2]
    flip_probs = [0.1, 0.2]

    for sample_idx in indices:
        original_sample = X_test.iloc[sample_idx].values

        # Compute original SHAP once per sample (using the loaded explainer)
        original_shap = compute_shap_for_sample(explainer, original_sample, class_idx=1)
        orig_shap_text = explanation_to_text(original_shap, feature_names, top_n=10)

        orig_llm_texts = {}
        orig_llm_shap_texts = {}
        for llm_model in llm_models:
            orig_llm_texts[llm_model] = llm_only_explanation(original_sample, feature_names, llm_model, attack_type=attack_type)
            orig_llm_shap_texts[llm_model] = llm_shap_explanation(original_shap, feature_names, llm_model, attack_type=attack_type)

        # Gaussian noise perturbations - Quantitative features only
        for noise in noise_levels:
            perturbed = add_gaussian_noise(original_sample, quant_indices, noise)
            perturbed_pred = model.predict(pd.DataFrame([perturbed], columns=feature_names))
            if perturbed_pred != 1:
                continue

            perturbed_shap = compute_shap_for_sample(explainer, perturbed, class_idx=1)
            asi = top_k_overlap(original_shap, perturbed_shap, k=10)
            pert_shap_text = explanation_to_text(perturbed_shap, feature_names, top_n=10)
            shap_emb_sim = embedding_similarity(orig_shap_text, pert_shap_text)

            for llm_model in llm_models:
                pert_llm_text = llm_only_explanation(perturbed, feature_names, llm_model, attack_type=attack_type)
                llm_emb_sim = embedding_similarity(orig_llm_texts[llm_model], pert_llm_text)
                llm_judge_score = llm_judge_similarity(orig_llm_texts[llm_model], pert_llm_text, model_name=llm_model)

                pert_llm_shap_text = llm_shap_explanation(perturbed_shap, feature_names, llm_model, attack_type=attack_type)
                shap_llm_score = llm_judge_similarity(orig_llm_shap_texts[llm_model], pert_llm_shap_text, model_name=llm_model)

                results.append({
                    'sample_idx': sample_idx,
                    'perturbation_type': 'gaussian_noise',
                    'perturbation_level': noise,
                    'llm_model': llm_model,
                    'asi_top10': asi,
                    'shap_emb_sim': shap_emb_sim,
                    'shap_llm_judge_score': shap_llm_score,
                    'llm_emb_sim': llm_emb_sim,
                    'llm_judge_score': llm_judge_score
                })

        # Categorical flip perturbations
        for flip_prob in flip_probs:
            perturbed = perturb_categorical(original_sample, cat_group_info, flip_prob)
            perturbed_pred = model.predict(pd.DataFrame([perturbed], columns=feature_names))
            if perturbed_pred != 1:
                continue

            perturbed_shap = compute_shap_for_sample(explainer, perturbed, class_idx=1)
            asi = top_k_overlap(original_shap, perturbed_shap, k=10)
            pert_shap_text = explanation_to_text(perturbed_shap, feature_names, top_n=10)
            shap_emb_sim = embedding_similarity(orig_shap_text, pert_shap_text)

            for llm_model in llm_models:
                pert_llm_text = llm_only_explanation(perturbed, feature_names, llm_model, attack_type=attack_type)
                llm_emb_sim = embedding_similarity(orig_llm_texts[llm_model], pert_llm_text)
                llm_judge_score = llm_judge_similarity(orig_llm_texts[llm_model], pert_llm_text, model_name=llm_model)

                pert_llm_shap_text = llm_shap_explanation(perturbed_shap, feature_names, llm_model, attack_type=attack_type)
                shap_llm_score = llm_judge_similarity(orig_llm_shap_texts[llm_model], pert_llm_shap_text, model_name=llm_model)

                results.append({
                    'sample_idx': sample_idx,
                    'perturbation_type': 'categorical_flip',
                    'perturbation_level': flip_prob,
                    'llm_model': llm_model,
                    'asi_top10': asi,
                    'shap_emb_sim': shap_emb_sim,
                    'shap_llm_judge_score': shap_llm_score,
                    'llm_emb_sim': llm_emb_sim,
                    'llm_judge_score': llm_judge_score
                })

    results_df = pd.DataFrame(results)
    output_path = Path(f"robustness_results_seed{seed}_pilot{n_samples}.csv")
    results_df.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")
 


if __name__ == "__main__":
    # Set Seed: backdoor 10-19, ddos 20-29, dos 30-39, injection 40-49, mitm 50-59, password 60-69, ransomware 70-79, scanning 80-89, xss 90-99
    # current_seed = 20

    # For use in Production code
    import sys
    if len(sys.argv) < 2:
        print("Usage: python evaluate_robustness.py <seed>")
        sys.exit(1)
    current_seed = int(sys.argv[1])

    # Set perturbations sample
    num_samples = 100

    set_all_seeds(current_seed)
    models_to_test = ['gemma3:4b', 'llama3.1:8b'] # 'qwen3:8b'

    main(current_seed,num_samples, models_to_test)