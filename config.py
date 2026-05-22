"""
Configuration management for LangGraph story generation pipeline.
"""
import json
from pathlib import Path
from typing import Dict, List


def load_config(config_path: str = "CONFIG_LIST.json") -> List[Dict]:
    local_config = Path(__file__).parent / config_path

    if local_config.exists():
        config_file = local_config
    else:
        raise FileNotFoundError(
            f"Config file not found. Please create {config_path} with your API keys."
        )

    with open(config_file) as f:
        config_list = json.load(f)

    return config_list


def filter_config(config_list: List[Dict], model: str = "gpt-4o-mini") -> Dict:
    for config in config_list:
        if config.get("model") == model:
            return config

    raise ValueError(f"Model {model} not found in configuration")


# Story archetypes
ARCHETYPES = [
    "Rags to Riches",  # Starts low and gradually rises, ending in a high state
    "Riches to Rags",  # Starts high and gradually falls, ending in a low state
    "Man in a Hole",   # Starts high, has a dilemma or crisis, and finally finds a way out
    "Double Man in a Hole",  # Two cycles of fall and rise
    "Icarus",          # A rise followed by a sharp fall
    "Cinderella",      # A rise, followed by a fall, ending with a significant rise
    "Oedipus"          # A fall, followed by a rise, ending with a significant fall
]

ARCHETYPE_DESCRIPTIONS = {
    "Rags to Riches": "Protagonist starts in a disadvantaged situation and ends in a much better one.",
    "Riches to Rags": "Protagonist starts in a high-status position but ends in a significantly lower state.",
    "Man in a Hole": "Protagonist falls into a dilemma and finds a way out, ending better than at the beginning.",
    "Double Man in a Hole": "Protagonist faces two cycles of dilemma and recovery.",
    "Icarus": "Protagonist rises to success but then faces a drastic downfall.",
    "Cinderella": "Protagonist rises, faces a setback, and ultimately achieves a higher state.",
    "Oedipus": "Protagonist falls, recovers, and then faces another significant downfall.",
}
