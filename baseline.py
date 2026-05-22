"""
Vanilla LLM story generation
"""
import random
from pathlib import Path
from typing import TypedDict, Annotated
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from config import load_config, filter_config, ARCHETYPES, ARCHETYPE_DESCRIPTIONS
from tools import get_next_story_path


# Story generation prompts
STARTING_PROMPTS = [
    "A renowned detective receives an anonymous letter claiming that a murder will occur in exactly 48 hours.",
    "A small coastal town's lighthouse keeper is found dead, and the only clue is a series of mysterious light patterns.",
    "During a chess tournament, the reigning champion collapses dead mid-game, poisoned by a rare toxin.",
    "A young apprentice discovers they can see magical creatures that no one else can perceive.",
    "In a world where dragons have been extinct for centuries, a farmer finds a living dragon egg in their field.",
    "A colony ship arrives at a distant planet only to find it already inhabited by humans who left Earth centuries later.",
    "An AI developed to predict crime begins warning about murders that haven't been planned yet.",
    "A family moves into their dream home, only to discover the previous owners never actually left.",
    "Two rival wedding planners are forced to collaborate on the biggest celebrity wedding of the year.",
    "A treasure map tattooed on a dying sailor leads to an island that doesn't appear on any modern charts.",
]


class SimpleStoryState(TypedDict):
    """State for simple story generation."""
    messages: Annotated[list, add_messages]
    current_chapter: int
    archetype: str
    starting_prompt: str
    output_path: str
    story_complete: bool


@tool
def submit_chapter(chapter_text: str, is_final_chapter: bool) -> str:
    """Submit the completed chapter.
    """
    return f"Chapter submitted. Final: {is_final_chapter}"


def save_chapter(chapter_text: str, chapter_num: int, output_path: str):
    """Save chapter to file."""
    filepath = Path(output_path) / f"chapter_{chapter_num}.txt"
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(chapter_text)
    print(f"Saved: {filepath}")


def generate_chapter(state: SimpleStoryState, llm: ChatOpenAI) -> dict:
    """Generate a single chapter of the story.

    The LLM decides when the story reaches its natural conclusion based on the archetype.
    """
    current_chapter = state["current_chapter"]
    archetype = state["archetype"]
    starting_prompt = state["starting_prompt"]
    output_path = state["output_path"]

    print(f"Generating Chapter {current_chapter}...")

    archetype_desc = ARCHETYPE_DESCRIPTIONS.get(archetype, "")

    # Build the prompt based on chapter number
    if current_chapter == 1:
        system_prompt = f"""You are a creative story writer. Write the first chapter of a story following the '{archetype}' narrative archetype.

Archetype description: {archetype_desc}

Starting premise: {starting_prompt}

Write an engaging first chapter (800-1200 words) that:
- Introduces the main character(s)
- Sets up the initial situation
- Establishes the tone and setting
- Hooks the reader
- Ends with a compelling reason to continue

After writing, call the submit_chapter tool with your chapter text and set is_final_chapter to FALSE (this is just the beginning).

The '{archetype}' archetype should guide the overall story structure, so keep it in mind for future chapters."""

        user_prompt = f"Write Chapter 1 of this story."

    else:
        # Get story so far from previous messages
        previous_chapters = [msg.content for msg in state["messages"] if isinstance(msg, AIMessage)]
        story_summary = "\n\n".join(previous_chapters[-3:]) if len(previous_chapters) > 3 else "\n\n".join(previous_chapters)

        system_prompt = f"""You are a creative story writer continuing a story following the '{archetype}' narrative archetype.

Archetype description: {archetype_desc}

This is chapter {current_chapter}.

Story so far (last few chapters):
{story_summary}

Your task:
1. Write the next chapter (800-1200 words) that continues from where the previous chapter left off
2. Monitor the story's progression according to the '{archetype}' archetype and its description above
3. DECIDE WHETHER THE STORY HAS REACHED ITS NATURAL CONCLUSION based on:
   - Whether the archetype's narrative structure is complete
   - Whether character arcs are resolved
   - Whether the main conflict has been addressed
   - Whether the story feels satisfying and complete

4. Call submit_chapter with:
   - chapter_text: Your full chapter
   - is_final_chapter: TRUE if this completes the story, FALSE if more chapters are needed

Pacing guidelines:
- Let the story develop naturally - don't rush to the end
- Ensure proper pacing according to the archetype description above
- The story should feel complete when you mark it as final, not abrupt

Write ONLY narrative content, no meta-commentary."""

        user_prompt = f"Write Chapter {current_chapter} and decide if the story should continue."

    # Generate chapter using tool calling
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ]

    # Bind the tool to force structured output
    llm_with_tools = llm.bind_tools([submit_chapter], tool_choice="submit_chapter")
    response = llm_with_tools.invoke(messages)

    # Extract tool call arguments
    if hasattr(response, 'tool_calls') and response.tool_calls:
        tool_call = response.tool_calls[0]
        args = tool_call.get("args", {})
        chapter_text = args.get("chapter_text", "")
        is_final = args.get("is_final_chapter", False)

        if not chapter_text:
            raise ValueError("Model did not provide chapter_text in tool call")
    else:
        raise ValueError("Model did not return tool call as expected")

    # Save chapter
    save_chapter(chapter_text, current_chapter, output_path)

    # Print decision
    if is_final:
        print(f"[GENERATE_CHAPTER] Story complete after chapter {current_chapter}")
    else:
        print(f"[GENERATE_CHAPTER] Chapter {current_chapter} done, continuing...")

    return {
        "messages": [AIMessage(content=chapter_text)],
        "current_chapter": current_chapter + 1,
        "story_complete": is_final
    }


def should_continue(state: SimpleStoryState) -> str:
    """Determine if we should continue generating chapters."""
    if state["story_complete"]:
        return "end"
    return "continue"


def create_simple_story_graph(llm: ChatOpenAI) -> StateGraph:
    """Create a simple LangGraph for story generation."""

    # Create graph
    workflow = StateGraph(SimpleStoryState)

    # Add node for chapter generation
    def chapter_node(state: SimpleStoryState) -> dict:
        return generate_chapter(state, llm)

    workflow.add_node("generate_chapter", chapter_node)

    # Add conditional edges
    workflow.add_conditional_edges(
        "generate_chapter",
        should_continue,
        {
            "continue": "generate_chapter",
            "end": END
        }
    )

    # Set entry point
    workflow.set_entry_point("generate_chapter")

    return workflow.compile()


def main():
    # Load configuration
    config_list = load_config()
    config = filter_config(config_list, model="claude-haiku-4-5")

    # Create LLM client
    llm = ChatOpenAI(
        model=config["model"],
        api_key=config["api_key"],
        base_url=config["base_url"],
        temperature=0.8  # Higher temperature for more creative stories
    )

    # Set output path
    output_path = get_next_story_path(base_dir="./storiesNoKG")
    Path(output_path).mkdir(parents=True, exist_ok=True)

    # Select random archetype and starting prompt
    archetype = random.choice(ARCHETYPES)
    starting_prompt = random.choice(STARTING_PROMPTS)

    print(f"Starting story generation...")
    print(f"Output path: {output_path}")
    print(f"Archetype: {archetype}")
    print(f"Starting prompt: {starting_prompt}")
    print(f"Model: {config['model']}")
    print("-" * 50)

    # Create the graph
    app = create_simple_story_graph(llm)

    # Initialize state
    initial_state: SimpleStoryState = {
        "messages": [],
        "current_chapter": 1,
        "archetype": archetype,
        "starting_prompt": starting_prompt,
        "output_path": output_path,
        "story_complete": False
    }

    # Run the workflow
    try:
        final_state = app.invoke(initial_state, {"recursion_limit": 30})

        print("\n" + "=" * 50)
        print("Story generation complete!")
        print(f"Total chapters: {final_state['current_chapter'] - 1}")
        print(f"Output directory: {output_path}")
        print("=" * 50)

    except Exception as e:
        print(f"Error during generation: {e}")
        print(f"Partial output saved to: {output_path}")


if __name__ == "__main__":
    main()
