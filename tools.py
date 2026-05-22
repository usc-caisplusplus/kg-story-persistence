"""
Tool functions for story generation and knowledge graph extraction.
"""
import os
from pathlib import Path
from typing import Dict


def get_next_story_path(base_dir: str = "./storiesKG") -> str:
    base_path = Path(base_dir)
    base_path.mkdir(parents=True, exist_ok=True)

    # Find all existing story folders
    existing_stories = [
        int(d.name.replace("story", ""))
        for d in base_path.iterdir()
        if d.is_dir() and d.name.startswith("story") and d.name[5:].isdigit()
    ]

    # Get next story number
    next_num = max(existing_stories, default=0) + 1
    return str(base_path / f"story{next_num}")


def save_file(story: str, filepath: str, output_path: str = None) -> str:
    # Auto-create next story folder if no path provided
    if output_path is None:
        output_path = get_next_story_path()

    os.makedirs(output_path, exist_ok=True)
    full = Path(output_path) / filepath
    with open(full, 'w') as f:
        f.write(story)
    return f"Successfully saved {filepath} to {output_path}"


def log_entities(graph_data: Dict, filepath: str, output_path: str = None) -> tuple[str, str]:
    # Auto-create next story folder if no path provided
    if output_path is None:
        output_path = get_next_story_path()

    # Helper to load previous graph if exists
    prev_chapter = int(filepath.replace("graph_", "").replace(".txt", "")) - 1
    prev_path = Path(output_path) / f"graph_{prev_chapter}.txt"
    existing_nodes = set()
    existing_edges = set()

    if prev_path.exists():
        with open(prev_path) as f:
            lines = f.read().splitlines()
            mode = None
            for line in lines:
                if line.startswith("# Entities"):
                    mode = "nodes"
                elif line.startswith("# Relationships"):
                    mode = "edges"
                elif line.strip() == "":
                    continue
                else:
                    if mode == "nodes":
                        existing_nodes.add(line.strip())
                    elif mode == "edges":
                        existing_edges.add(line.strip())

    # New nodes (use normalized ID for consistency)
    for node in graph_data.get("nodes", []):
        node_id = node.get("id", "unknown")  # Use normalized ID
        category = node.get("type", "uncategorized")
        label = node.get("label", node_id)  # Keep label for display
        existing_nodes.add(f"{label} ({category})")

    # Build ID to label mapping for edges
    id_to_label = {node.get("id", "unknown"): node.get("label", node.get("id", "unknown"))
                   for node in graph_data.get("nodes", [])}

    # New edges (convert IDs to labels for display)
    for edge in graph_data.get("edges", []):
        src_id = edge.get("from", "unknown")
        tgt_id = edge.get("to", "unknown")
        rel = edge.get("label", "related_to")

        # Use labels for display if available, otherwise use IDs
        src_label = id_to_label.get(src_id, src_id)
        tgt_label = id_to_label.get(tgt_id, tgt_id)

        existing_edges.add(f"{src_label} → {tgt_label} [{rel}]")

    # Build graph text
    graph_text = "# Entities\n"
    graph_text += "\n".join(sorted(existing_nodes))
    graph_text += "\n\n# Relationships\n"
    graph_text += "\n".join(sorted(existing_edges))

    # Write combined
    os.makedirs(output_path, exist_ok=True)
    full = Path(output_path) / filepath
    with open(full, "w") as f:
        f.write(graph_text)

    return (f"Successfully updated cumulative graph and saved as {filepath} to {output_path}", graph_text)
