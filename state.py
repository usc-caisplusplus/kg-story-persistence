"""
State definition for the LangGraph story generation pipeline.
"""
from typing import TypedDict, Annotated, Sequence
from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage


class StoryState(TypedDict):
    """State for the story generation workflow."""
    # Messages for conversation history
    messages: Annotated[Sequence[BaseMessage], add_messages]

    # Current chapter number
    current_chapter: int

    # Story archetype
    archetype: str

    # Starting prompt for the story
    starting_prompt: str

    # Output directory path
    output_path: str

    # Tracking completion status
    writer_completed: bool
    grapher_completed: bool
    story_complete: bool

    # Last chapter text for grapher to process
    last_chapter_text: str

    # Cumulative knowledge graph
    knowledge_graph: str
