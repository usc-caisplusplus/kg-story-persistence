"""
LangGraph workflow definition for story generation with knowledge graph extraction.
"""
from typing import TYPE_CHECKING
from langgraph.graph import StateGraph, END
from langgraph.store.memory import InMemoryStore
from langchain_openai import ChatOpenAI
from state import StoryState
from agents import create_writer_node, create_grapher_node, planning_node

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph


def should_continue(state: StoryState) -> str:
    """Router function to determine next step in the workflow."""
    # Check if story is complete
    if state.get("story_complete", False):
        # Need to run grapher one last time if not yet done
        if not state.get("grapher_completed", False):
            return "grapher"
        return END

    # If writer hasn't completed, run writer
    if not state.get("writer_completed", False):
        return "writer"

    # If writer completed but grapher hasn't, run grapher
    if not state.get("grapher_completed", False):
        return "grapher"

    # Both completed, plan next chapter
    return "planning"


def after_planning(_state: StoryState) -> str:
    return "writer"


def create_story_graph(llm: ChatOpenAI):
    # Create the knowledge graph store
    store = InMemoryStore()

    # Create the graph
    workflow = StateGraph(StoryState)

    # Create agent nodes
    writer_node = create_writer_node(llm)
    grapher_node = create_grapher_node(llm)

    # Add nodes
    workflow.add_node("writer", writer_node)
    workflow.add_node("grapher", grapher_node)
    workflow.add_node("planning", planning_node)

    # Set entry point
    workflow.set_entry_point("writer")

    # Add conditional edges
    workflow.add_conditional_edges(
        "writer",
        should_continue,
        {
            "grapher": "grapher",
            END: END
        }
    )

    workflow.add_conditional_edges(
        "grapher",
        should_continue,
        {
            "planning": "planning",
            END: END
        }
    )

    workflow.add_conditional_edges(
        "planning",
        after_planning,
        {
            "writer": "writer"
        }
    )

    # Compile the graph with store
    return workflow.compile(store=store), store
