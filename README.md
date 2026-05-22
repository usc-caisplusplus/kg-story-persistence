# Remember Me: Enhancing Long-term Character Persistence in LLM-Generated Stories using Knowledge Graphs

This repository contains the code for the paper *"Remember Me: Enhancing Long-term Character Persistence in LLM-Generated Stories using Knowledge Graphs"*.

We propose a multi-agent story generation pipeline built with LangGraph that uses iteratively constructed knowledge graphs (KGs) as long-term context storage to improve character and relationship consistency across chapters of LLM-generated fiction.


### Knowledge Graph Format

Graphs are stored as cumulative text files (`graph_N.txt`), accumulating all entities and relationships through chapter N.

## Repository Structure

```
kg-story-persistence/
├── main.py                    # Entry point: runs the KG-guided multi-agent pipeline
├── baseline.py                # Baseline: LangGraph pipeline without knowledge graph
├── graph.py                   # LangGraph workflow definition and routing logic
├── agents.py                  # Writer and grapher agent node implementations
├── state.py                   # Typed state definition for the workflow
├── tools.py                   # File I/O and knowledge graph accumulation functions
├── config.py                  # Config loading and story arc definitions
├── retention_analysis/        # Retention metric computation and statistical analysis
│   └── analyze_retention.py
├── requirements.txt
└── CONFIG_LIST.json           # API key configuration (not committed)
```

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure API keys** in `CONFIG_LIST.json`:
   ```json
   [
       {
           "model": "claude-haiku-4-5",
           "api_key": "YOUR_ANTHROPIC_API_KEY",
           "base_url": "https://api.anthropic.com/v1"
       }
   ]
   ```

## Usage

### Generate KG-guided stories (main pipeline)

```bash
python main.py
```

Stories are saved to `storiesKG/story{N}/` with `chapter_N.txt` and `graph_N.txt` files per chapter.

### Generate baseline stories (no KG)

```bash
python baseline.py
```

Stories are saved to `storiesNoKG/story{N}/`.


### Run retention analysis

```bash
cd retention_analysis
python analyze_retention.py   # compute retention metrics
```

## Configuration

In `main.py`, the model is set via `filter_config(config_list, model="claude-haiku-4-5")`. To use a different model, add its entry to `CONFIG_LIST.json` and update this call.
