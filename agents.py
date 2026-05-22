"""
Agent nodes for story generation pipeline.
"""
import re
from pathlib import Path
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.store.base import BaseStore
from config import ARCHETYPE_DESCRIPTIONS
from state import StoryState
from tools import save_file, log_entities


def normalize_id(text: str) -> str:
    """Normalize entity IDs to use underscores instead of spaces.
    """
    if not text:
        return "unknown"
    # Replace spaces and special characters with underscores
    normalized = re.sub(r'[\s\-]+', '_', text.strip())
    # Remove any non-alphanumeric characters except underscores
    normalized = re.sub(r'[^\w_]', '', normalized)
    return normalized


class ChapterOutput(BaseModel):
    """Structured output for chapter generation."""
    chapter_text: str = Field(description="The full chapter text in narrative format")
    is_final_chapter: bool = Field(
        description="Whether this is the final chapter of the story based on the archetype progression"
    )


class KnowledgeGraphOutput(BaseModel):
    """Structured output for knowledge graph extraction."""
    nodes: list[dict] = Field(
        description="List of entity nodes with id, label, and type (character|event|object|location|organization)"
    )
    edges: list[dict] = Field(
        description="List of relationship edges with from, to, and label fields"
    )


@tool
def submit_chapter(chapter_text: str, is_final_chapter: bool) -> str:
    """Submit the completed chapter.
    """
    return f"Chapter submitted. Final: {is_final_chapter}"


@tool
def submit_knowledge_graph(nodes: list[dict], edges: list[dict]) -> str:
    """Submit the extracted knowledge graph."""
    return f"Knowledge graph submitted with {len(nodes)} nodes and {len(edges)} edges"


def create_writer_node(llm: ChatOpenAI):
    """Create the writer agent node that generates story chapters.

    Args:
        llm: Language model instance

    Returns:
        Writer node function
    """

    def writer_node(state: StoryState, *, store: BaseStore) -> dict:
        """Generate a story chapter and save it to file."""
        chapter_num = state["current_chapter"]
        story_id = state["output_path"].split("/")[-1]  # e.g., "story1"
        archetype = state["archetype"]

        # Retrieve ALL entities and relationships from InMemoryStore
        entities = store.search((story_id, "entities"))
        relationships = store.search((story_id, "relationships"))

        archetype_desc = ARCHETYPE_DESCRIPTIONS.get(archetype, "")

        if chapter_num == 1:
            system_message = f"""You are a creative story writer. Write the first chapter of a story following the '{archetype}' narrative archetype.

Archetype description: {archetype_desc}

Starting premise: {state['starting_prompt']}

Write an engaging first chapter (800-1200 words) that:
- Introduces the main character(s)
- Sets up the initial situation
- Establishes the tone and setting
- Hooks the reader
- Ends with a compelling reason to continue

After writing, call the submit_chapter tool with your chapter text and set is_final_chapter to FALSE (this is just the beginning).

The '{archetype}' archetype should guide the overall story structure, so keep it in mind for future chapters."""

            user_message = "Write Chapter 1 of this story."

        else:
            previous_chapters = []
            start = max(1, chapter_num - 3)
            for i in range(start, chapter_num):
                chapter_file = Path(state["output_path"]) / f"chapter_{i}.txt"
                if chapter_file.exists():
                    previous_chapters.append(chapter_file.read_text(encoding="utf-8"))

            story_so_far = "\n\n".join(previous_chapters)

            # Build knowledge graph context block
            kg_context = ""
            if entities or relationships:
                kg_context = "\n\nKNOWLEDGE GRAPH (use this to maintain consistency):"

                # Characters and organizations from full cumulative store
                char_entities = [item for item in entities if item.value.get('type') in ('character', 'organization')]
                other_entities = [item for item in entities if item.value.get('type') not in ('character', 'organization')]
                char_labels = {item.value['label'] for item in char_entities}

                ch1_chars = [item for item in char_entities if item.value.get('chapter') == 1]
                ch1_rels = [item for item in relationships if item.value.get('chapter') == 1]
                if ch1_chars or ch1_rels:
                    kg_context += "\n\n## Introduced in Chapter 1 (foundational):"
                    for item in ch1_chars:
                        kg_context += f"\n{item.value['label']} ({item.value['type']})"
                    for item in ch1_rels:
                        rel = item.value
                        kg_context += f"\n{rel['from']} → {rel['to']} [{rel['label']}]"

                # Milestone chapters
                milestone_chapters = [c for c in range(6, chapter_num, 5) if c != 1]
                for mc in milestone_chapters:
                    mc_chars = [item for item in char_entities if item.value.get('chapter') == mc]
                    mc_rels = [item for item in relationships if item.value.get('chapter') == mc]
                    if mc_chars or mc_rels:
                        kg_context += f"\n\n## Introduced in Chapter {mc} (milestone):"
                        for item in mc_chars:
                            kg_context += f"\n{item.value['label']} ({item.value['type']})"
                        for item in mc_rels:
                            rel = item.value
                            kg_context += f"\n{rel['from']} → {rel['to']} [{rel['label']}]"

                # Recent chapters:
                for offset in [3, 2, 1]:
                    recent_ch = chapter_num - offset
                    if recent_ch > 1 and recent_ch not in milestone_chapters:
                        recent_chars = [item for item in char_entities if item.value.get('chapter') == recent_ch]
                        recent_rels = [item for item in relationships if item.value.get('chapter') == recent_ch]
                        if recent_chars or recent_rels:
                            kg_context += f"\n\n## New in Chapter {recent_ch}:"
                            for item in recent_chars:
                                kg_context += f"\n{item.value['label']} ({item.value['type']})"
                            for item in recent_rels:
                                rel = item.value
                                kg_context += f"\n{rel['from']} → {rel['to']} [{rel['label']}]"

                # All characters and character relationships (cumulative)
                if char_entities:
                    kg_context += "\n\n## All Characters & Organizations (cumulative):"
                    for item in char_entities:
                        entity = item.value
                        kg_context += f"\n{entity['label']} ({entity['type']})"

                char_rels = [item for item in relationships if item.value.get('from') in char_labels or item.value.get('to') in char_labels]
                other_rels = [item for item in relationships if item not in char_rels]

                if char_rels:
                    kg_context += "\n\n## All Character Relationships (cumulative):"
                    for item in char_rels:
                        rel = item.value
                        kg_context += f"\n{rel['from']} → {rel['to']} [{rel['label']}]"

                # Other entities and relationships below
                if other_entities:
                    kg_context += "\n\n## Other Entities:"
                    for item in other_entities:
                        entity = item.value
                        kg_context += f"\n{entity['label']} ({entity['type']})"

                if other_rels:
                    kg_context += "\n\n## Other Relationships:"
                    for item in other_rels:
                        rel = item.value
                        kg_context += f"\n{rel['from']} → {rel['to']} [{rel['label']}]"

            system_message = f"""You are a creative story writer continuing a story following the '{archetype}' narrative archetype.

Archetype description: {archetype_desc}

This is chapter {chapter_num}.

Story so far (last few chapters):
{story_so_far}{kg_context}

Your task:
1. Write the next chapter (800-1200 words) that continues from where the previous chapter left off
2. Review the KNOWLEDGE GRAPH above to maintain consistency with established characters, locations, and relationships
3. Monitor the story's progression according to the '{archetype}' archetype and its description above
4. DECIDE WHETHER THE STORY HAS REACHED ITS NATURAL CONCLUSION based on:
   - Whether the archetype's narrative structure is complete
   - Whether character arcs are resolved
   - Whether the main conflict has been addressed
   - Whether the story feels satisfying and complete

5. Call submit_chapter with:
   - chapter_text: Your full chapter
   - is_final_chapter: TRUE if this completes the story, FALSE if more chapters are needed

Pacing guidelines:
- Let the story develop naturally - don't rush to the end
- Ensure proper pacing according to the archetype description above
- The story should feel complete when you mark it as final, not abrupt

Write ONLY narrative content, no meta-commentary."""

            user_message = f"Write Chapter {chapter_num} and decide if the story should continue."

        messages = [
            SystemMessage(content=system_message),
            HumanMessage(content=user_message)
        ]

        # Bind the tool to the LLM
        llm_with_tools = llm.bind_tools([submit_chapter], tool_choice="submit_chapter")
        response = llm_with_tools.invoke(messages)

        # Extract tool call arguments
        if hasattr(response, 'tool_calls') and response.tool_calls:
            tool_call = response.tool_calls[0]
            args = tool_call.get("args", {})
            chapter_text = args.get("chapter_text", "")
            is_final = args.get("is_final_chapter", False)

            # Validate required fields
            if not chapter_text:
                raise ValueError("Model did not provide chapter_text in tool call")
        else:
            # Fallback if tool calling fails
            raise ValueError("Model did not return tool call as expected")

        # Save the chapter
        filepath = f"chapter_{chapter_num}.txt"
        save_file(chapter_text, filepath, state["output_path"])

        return {
            "messages": [AIMessage(content=f"Chapter {chapter_num} written and saved to {filepath}. Final chapter: {is_final}")],
            "writer_completed": True,
            "story_complete": is_final,
            "last_chapter_text": chapter_text
        }

    return writer_node


def create_grapher_node(llm: ChatOpenAI):
    """Create the grapher agent node that extracts knowledge graphs.

    Args:
        llm: Language model instance

    Returns:
        Grapher node function
    """

    def grapher_node(state: StoryState, *, store: BaseStore) -> dict:
        """Extract entities and relationships from the latest chapter."""
        chapter_num = state["current_chapter"]
        chapter_text = state["last_chapter_text"]
        story_id = state["output_path"].split("/")[-1]  # e.g., "story1"

        # Fetch existing entities from the store to enable reconciliation
        existing_entity_items = store.search((story_id, "entities"))
        existing_entities = {item.key: item.value for item in existing_entity_items}

        # Fetch existing relationships from the store
        existing_rel_items = store.search((story_id, "relationships"))
        existing_relationships = [item.value for item in existing_rel_items]

        # Build canonical entity block for the prompt
        if existing_entities:
            canonical_block = "\n\nEXISTING CANONICAL ENTITIES (you MUST reuse these exact IDs and labels — do not create duplicates):\n"
            for eid, edata in existing_entities.items():
                canonical_block += f'  id="{eid}" label="{edata["label"]}" type="{edata["type"]}"\n'
        else:
            canonical_block = ""

        # Build canonical relationship block
        if existing_relationships:
            canonical_block += "\n\nEXISTING RELATIONSHIPS (re-include any that are still active in the story — do not drop established connections):\n"
            for rel in existing_relationships:
                canonical_block += f'  {rel["from"]} → {rel["to"]} [{rel["label"]}]\n'

        system_message = f"""You are the KNOWLEDGE-GRAPH AGENT.

Your job is to extract entities and relationships from story chapters while keeping the knowledge graph consistent across chapters.
{canonical_block}
RECONCILIATION RULES (critical):
- If a name in the chapter refers to the same person/place/thing as an existing canonical entity, use the EXISTING id and label — do not invent a new one.
- Only create a NEW entity node if it is genuinely not present in the canonical list above.
- Characters who appear under nicknames, shortened names, or slight variations must be mapped to the matching canonical entity.

For nodes, include: id, label, and type (must be one of: character, event, object, location, organization)
For edges, include: from, to, and label fields

RELATIONSHIP EXTRACTION PRIORITY:
- Character-to-character relationships are the most valuable — extract these first and as completely as possible
- Then character-to-location and character-to-organization relationships
- Character-to-event and character-to-object edges are lowest priority

IMPORTANT ID FORMATTING RULES:
- Node IDs must use underscores instead of spaces (e.g., "High_School", "Detective_Smith")
- Edge 'from' and 'to' fields must exactly match the node IDs you define (same underscore format)

Categories are strictly: character, event, object, location, organization."""

        messages = [
            SystemMessage(content=system_message),
            HumanMessage(content=f"Extract entities and relationships from this chapter:\n\n{chapter_text}")
        ]

        # Bind the tool to the LLM
        llm_with_tools = llm.bind_tools([submit_knowledge_graph], tool_choice="submit_knowledge_graph")
        response = llm_with_tools.invoke(messages)

        # Extract tool call arguments
        if hasattr(response, 'tool_calls') and response.tool_calls:
            tool_call = response.tool_calls[0]
            args = tool_call.get("args", {})
            nodes = args.get("nodes", [])
            edges = args.get("edges", [])

            if not nodes and not edges:
                print(f"Warning: Tool call missing both nodes and edges. Args: {args}")
        else:
            # Fallback if tool calling fails
            print("Warning: Model did not return tool call as expected, using empty graph")
            nodes = []
            edges = []

        # Ensure nodes and edges are lists (defensive check)
        if not isinstance(nodes, list):
            print(f"Warning: nodes is not a list, got {type(nodes)}. Converting to list.")
            nodes = [nodes] if nodes else []
        if not isinstance(edges, list):
            print(f"Warning: edges is not a list, got {type(edges)}. Converting to list.")
            edges = [edges] if edges else []

        # Normalize all IDs in nodes
        for i, node in enumerate(nodes):
            # Handle case where node might be a string instead of dict
            if isinstance(node, str):
                print(f"Warning: node at index {i} is a string: '{node}'. Skipping.")
                continue
            if not isinstance(node, dict):
                print(f"Warning: node at index {i} is not a dict, got {type(node)}. Skipping.")
                continue

            original_id = node.get("id", node.get("label", "unknown"))
            normalized = normalize_id(original_id)
            node["id"] = normalized
            # Keep label as-is for human readability
            if "label" not in node:
                node["label"] = original_id

        # Normalize all IDs in edges
        for i, edge in enumerate(edges):
            # Handle case where edge might be a string instead of dict
            if isinstance(edge, str):
                print(f"Warning: edge at index {i} is a string: '{edge}'. Skipping.")
                continue
            if not isinstance(edge, dict):
                print(f"Warning: edge at index {i} is not a dict, got {type(edge)}. Skipping.")
                continue

            if "from" in edge:
                edge["from"] = normalize_id(edge["from"])
            if "to" in edge:
                edge["to"] = normalize_id(edge["to"])

        # Filter out invalid entries (non-dict items)
        nodes = [n for n in nodes if isinstance(n, dict)]
        edges = [e for e in edges if isinstance(e, dict)]

        # Enforce canonical labels: if the LLM returned a node whose ID already
        # exists in the store, overwrite its label with the canonical one so the
        # writer always sees a single consistent name.
        for node in nodes:
            if node["id"] in existing_entities:
                node["label"] = existing_entities[node["id"]]["label"]
                node["type"] = existing_entities[node["id"]]["type"]

        # Convert to dict for backward compatibility
        graph_data = {
            "nodes": nodes,
            "edges": edges
        }

        # Build a set of valid node IDs for validation
        valid_node_ids = {node["id"] for node in nodes}

        # Store entities in InMemoryStore (upsert — existing entities keep their
        # original chapter number so we don't overwrite provenance)
        for node in graph_data.get("nodes", []):
            entity_id = node["id"]  # Already normalized
            if entity_id not in existing_entities:
                store.put(
                    (story_id, "entities"),
                    key=entity_id,
                    value={
                        "label": node.get("label", entity_id),
                        "type": node.get("type", "uncategorized"),
                        "chapter": chapter_num
                    }
                )

        # Store relationships in InMemoryStore with validation
        for edge in graph_data.get("edges", []):
            from_id = edge.get("from", "unknown")
            to_id = edge.get("to", "unknown")

            # Warn about broken references
            if from_id not in valid_node_ids:
                print(f"Warning: Edge references non-existent node '{from_id}'")
            if to_id not in valid_node_ids:
                print(f"Warning: Edge references non-existent node '{to_id}'")

            edge_id = f"{from_id}_{to_id}_{normalize_id(edge.get('label', 'related'))}"
            store.put(
                (story_id, "relationships"),
                key=edge_id,
                value={
                    "from": from_id,
                    "to": to_id,
                    "label": edge.get("label", "related_to"),
                    "chapter": chapter_num
                }
            )

        # Save the knowledge graph to file (for backward compatibility)
        filepath = f"graph_{chapter_num}.txt"
        _, graph_text = log_entities(graph_data, filepath, state["output_path"])

        return {
            "messages": [AIMessage(content=f"Knowledge graph extracted and saved to {filepath}")],
            "grapher_completed": True,
            "knowledge_graph": graph_text
        }

    return grapher_node


def planning_node(state: StoryState) -> dict:
    # If both writer and grapher completed, move to next chapter
    if state.get("writer_completed") and state.get("grapher_completed"):
        return {
            "current_chapter": state["current_chapter"] + 1,
            "writer_completed": False,
            "grapher_completed": False
        }

    # Otherwise, no state change needed
    return {}
