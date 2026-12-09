"""
CVSS 4.0 risk context loader for the XAIDS LLM explanation pipeline.

Looks up validated CVSS 4.0 scores from cvss_mapping.json and returns
a formatted context block ready to inject into an LLM prompt.
"""

import json
import os
from pathlib import Path

_DEFAULT_MAPPING = (
    Path(__file__).parent.parent.parent.parent.parent / "XAIDS" / "cvss_mapping.json"
)
_MAPPING_PATH = Path(os.environ.get("CVSS_MAPPING_PATH", str(_DEFAULT_MAPPING)))

# Dataset label → cvss_mapping.json key
_LABEL_MAP = {
    "ddos": "DDoS",
    "ransomware": "Ransomware",
    "backdoor": "Backdoor",
    "injection": "Injection",
    "xss": "XSS",
    "password": "Password",
    "mitm": "MITM",
    "scanning": "Scanning",
    "botnet": "Botnet",
    "dos": "DoS-Hulk",
    "normal": "BENIGN",
}


def _load_mapping() -> dict:
    with open(_MAPPING_PATH, "r") as f:
        return json.load(f)


def get_attack_context(attack_type: str) -> str:
    """
    Return a formatted CVSS 4.0 risk context block for use in an LLM prompt.
    Returns an empty string if the attack type is not in the mapping.
    """
    key = _LABEL_MAP.get(attack_type.lower())
    if not key:
        return ""

    mapping = _load_mapping()
    attack = mapping["attacks"].get(key)
    if not attack or attack["cvss_base"]["score"] == 0:
        return ""

    base = attack["cvss_base"]
    threat = attack["cvss_threat"]

    at_label = "required" if base["AT"] == "Present" else "none"

    return (
        f"CVSS 4.0 Risk Assessment:\n"
        f"  Attack          : {attack['label']}\n"
        f"  Base score      : {base['score']} ({base['severity']})\n"
        f"  Threat score    : {threat['score']} (Exploit Maturity: {threat['E']})\n"
        f"  Vector          : {base['vector']}\n"
        f"  Vulnerable system impact  : C={base['VC']}  I={base['VI']}  A={base['VA']}\n"
        f"  Subsequent system impact  : C={base['SC']}  I={base['SI']}  A={base['SA']}\n"
        f"  Attack requirements       : {base['AT']} (special preconditions: {at_label})\n"
        f"  Risk summary    : {attack['risk_summary']}"
    )
