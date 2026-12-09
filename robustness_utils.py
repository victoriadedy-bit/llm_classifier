# Imports
import numpy as np
import pandas as pd
import json
import random
from openai import OpenAI
from sentence_transformers import SentenceTransformer


# Load ollama
_ollama_client = None
def get_ollama_client():
    global _ollama_client
    if _ollama_client is None:
        _ollama_client = OpenAI(
            # local base_url is port 11434
            # base_url="http://localhost:11434/v1",

            # remote base_url is port 21434
            base_url="http://127.0.0.1:21434/v1",

            api_key="ollama"
        )
    return _ollama_client


# Load sentence transformer
_st_model = None
def get_sentence_model():
    global _st_model
    if _st_model is None:
        _st_model = SentenceTransformer('all-MiniLM-L6-v2')
    return _st_model


# Perturbation functions; add gaussian noise to numerical features
def add_gaussian_noise(sample, quant_indices, noise_level=0.05):
    perturbed = sample.copy()
    for idx in quant_indices:
        noise = np.random.normal(0, noise_level)
        perturbed[idx] = np.clip(sample[idx] + noise, 0.0, 1.0)
    return perturbed


# For categorical features, we assume one-hot encoding. Randomly change one categorical feature's value with given probability. For each categorical group, with probability flip_prob, pick a new random category.
def perturb_categorical(sample, cat_group_info, flip_prob=0.1):
    perturbed = sample.copy()
    for orig_col, indices in cat_group_info.items():
        if np.random.random() < flip_prob:
            # Choose a random index among the group to set to 1
            new_idx = np.random.choice(indices)
            for i in indices:
                perturbed[i] = 1.0 if i == new_idx else 0.0
    return perturbed


# Explanation comparison functions based on Attribution Stability Index (ASI); Fraction of top-K features (by absolute SHAP) that overlap.
# We are checking the top k features, and see if they are changed under perturbation, only care about the features and not qualitative qualities
def top_k_overlap(shap_orig, shap_pert, k=10):
    orig_top = set(np.argsort(np.abs(shap_orig))[-k:])
    pert_top = set(np.argsort(np.abs(shap_pert))[-k:])
    return len(orig_top & pert_top) / k


# For grouped top-K, we first sum absolute SHAP values within groups, then take top-K groups, and compute overlap.
def grouped_top_k_overlap(shap_orig, shap_pert, cat_group_info, k=5):
    # Build grouped importances
    def group_importances(shap_vals):
        grouped = {}
        # Add individual quantitative features
        # We'll need quant_indices from caller – better pass quant_indices explicitly
        # For now assume cat_group_info covers only categorical; we'll add quant as separate groups.
        pass
    # Implementation will be provided in final script.


# Convert SHAP values to a natural language summary
def explanation_to_text(shap_values, feature_names, top_n=10):
    '''
    model = SentenceTransformer("all-MiniLM-L6-v2")

    sentences = [
        "The weather is lovely today.",
        "It's so sunny outside!",
        "He drove to the stadium.",
    ]

    # 2. Calculate embeddings by calling model.encode()
    embeddings = model.encode(sentences)
    print(embeddings.shape)
    # [3, 384]

    # 3. Calculate the embedding similarities
    similarities = model.similarity(embeddings, embeddings)
    print(similarities)
    # tensor([[1.0000, 0.6660, 0.1046],
    #         [0.6660, 1.0000, 0.1411],
    #         [0.1046, 0.1411, 1.0000]])
    '''

    idx = np.argsort(np.abs(shap_values))[::-1][:top_n]
    lines = []
    for i in idx:
        direction = "increases" if shap_values[i] > 0 else "decreases"
        lines.append(f"{feature_names[i]} {direction} attack likelihood by {abs(shap_values[i]):.3f}")
    return " ".join(lines)


# Compute cosine similarity between sentence embeddings of two explanations
def embedding_similarity(text1, text2):
    model = get_sentence_model()
    emb1 = model.encode(text1)
    emb2 = model.encode(text2)
    # The formula of Cosine Similarities, dot product of the array formed by emb1 and emb2
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))


# Use LLM to explain the classification based on raw features only (no SHAP)
# Model names: 'gemma3:4b', 'llama3.1:8b', 'qwen3:8b'
def llm_only_explanation(sample_vector, feature_names, model_name="gemma3:4b", attack_type="attack", temperature=0.1):
    description_lines = []
    for name, val in zip(feature_names, sample_vector):
        if val != 0:
            description_lines.append(f"{name}: {val:.3f}" if isinstance(val, float) else f"{name}: {val}")
    sample_desc = "\n".join(description_lines[:30])

    prompt = f"""
You are a cybersecurity expert. A network intrusion detection model has classified this sample as a {attack_type} attack.
Below are the feature values of a network traffic sample.
Based on these feature values, write a concise 3-4 sentence summary describing the main factors the model is using to classify this traffic as malicious.
Write a 1-2 sentence summary of any potential implications for security monitoring or response.

Feature values:
{sample_desc}

Summary:
"""
    try:
        client = get_ollama_client()
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=256,
        )
        summary = response.choices[0].message.content.strip()
        print(f"\n{'='*60}\n[{model_name}] LLM-only explanation:\n{summary}\n{'='*60}\n")
        return summary
    except Exception as e:
        print(f"LLM-only explanation failed for {model_name}: {e}")
        return ""



# Use LLM to explain the classification based on top SHAP features; parameters are top_n features with |SHAP| >= min_abs, sorted by absolute value
def llm_shap_explanation(shap_values, feature_names, model_name="gemma3:4b", attack_type="attack", top_n=50, min_abs=0.001, temperature=0.1):
    # Select features with non-negligible importance
    mask = np.abs(shap_values) >= min_abs
    indices = np.where(mask)[0]

    # Sort descending by absolute SHAP
    sorted_idx = indices[np.argsort(-np.abs(shap_values[indices]))]

    # Take at most top_n
    selected_idx = sorted_idx[:top_n]

    lines = []
    for i in selected_idx:
        direction = "increases" if shap_values[i] > 0 else "decreases"
        lines.append(f"{feature_names[i]}: {direction} attack likelihood by {shap_values[i]:.4f}")
    feature_desc = "\n".join(lines)

    prompt = f"""
You are a cybersecurity expert. A network intrusion detection model has classified this sample as a {attack_type} attack.
Below are the most influential features and their SHAP contributions (positive = toward attack, negative = toward normal).
Based on these contributions, write a concise 3-4 sentence summary describing the main factors the model is using to classify this traffic as malicious.
Write a 1-2 sentence summary of any potential implications for security monitoring or response.

Feature contributions:
{feature_desc}

Summary:
"""
    try:
        client = get_ollama_client()
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=256,
        )
        summary = response.choices[0].message.content.strip()
        print(f"\n{'='*60}\n[{model_name}] LLM SHAP explanation:\n{summary}\n{'='*60}\n")
        return summary
    except Exception as e:
        print(f"LLM SHAP explanation failed for {model_name}: {e}")
        return ""
    

# Use LLM to judge similarity of two explanations on a scale of 1-5
def llm_judge_similarity(text1, text2, model_name="gemma3:4b", temperature=0.0):
    prompt = f"""
You are a cybersecurity expert evaluating the consistency of machine learning explanations.
Below are two explanations generated for the same network traffic sample.
The first is the original explanation; the second is after applying a small perturbation to the input.
On a scale of 1 to 5 (1 = completely different, 5 = essentially identical), rate how similar the two explanations are in terms of:
- Which features are important
- The direction of their influence
- The relative magnitude

Provide only the numeric score.

Original explanation:
{text1}

Perturbed explanation:
{text2}

Score (1-5):
"""
    try:
        client = get_ollama_client()
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=10,
        )
        score_text = response.choices[0].message.content.strip()
        import re
        match = re.search(r'\d+', score_text)
        if match:
            score = int(match.group())
            print(f"[{model_name}] Judge similarity score: {score}")
            return score
        print(f"[{model_name}] Judge similarity could not parse score from: {score_text}")
        return None
    except Exception as e:
        print(f"LLM judge failed for {model_name}: {e}")
        return None
