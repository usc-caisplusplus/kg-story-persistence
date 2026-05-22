"""
Main
"""
import random
from pathlib import Path
from langchain_openai import ChatOpenAI
from graph import create_story_graph
from state import StoryState
from config import load_config, filter_config, ARCHETYPES
from tools import get_next_story_path

# Starting prompts for story generation (various genres)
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


def main():
    # Load configuration
    config_list = load_config()
    config = filter_config(config_list, model="claude-haiku-4-5")

    # Create LLM client
    llm = ChatOpenAI(
        model=config["model"],
        api_key=config["api_key"],
        base_url=config["base_url"],
        temperature=0.7
    )

    # Set output path - automatically finds next available story folder
    output_path = get_next_story_path()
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

    # Create the graph and store
    app, store = create_story_graph(llm)

    # Initialize state
    initial_state: StoryState = {
        "messages": [],
        "current_chapter": 1,
        "archetype": archetype,
        "starting_prompt": starting_prompt,
        "output_path": output_path,
        "writer_completed": False,
        "grapher_completed": False,
        "story_complete": False,
        "last_chapter_text": "",
        "knowledge_graph": ""
    }

    # Run the workflow
    max_iterations = 60 
    iteration = 0

    state = initial_state
    for step in app.stream(state, {"recursion_limit": max_iterations}):
        iteration += 1

        # Print progress
        for node_name, node_state in step.items():
            if node_name in ["writer", "grapher"]:
                if "messages" in node_state and node_state["messages"]:
                    print(f"[{node_name.upper()}] {node_state['messages'][-1].content}")

            # Update state
            state.update(node_state)

        # Check termination
        if state.get("story_complete") and state.get("grapher_completed"):
            print("\n" + "=" * 50)
            print("Story generation complete!")
            print(f"Total chapters: {state['current_chapter']}")
            print(f"Output directory: {output_path}")
            print("=" * 50)
            break

        if iteration >= max_iterations:
            print("\n" + "=" * 50)
            print("Maximum iterations reached.")
            print(f"Generated {state['current_chapter']} chapter(s)")
            print("=" * 50)
            break


if __name__ == "__main__":
    main()
