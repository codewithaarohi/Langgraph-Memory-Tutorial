# LangGraph Memory Tutorial

This project demonstrates how memory works in LangGraph using practical coding examples.

## Topics Covered

- What memory is in AI agents
- Short-term memory
- Long-term memory
- Difference between state and memory
- How checkpointers work
- Practical implementation using LangGraph

Video Tutorial (Hindi) - https://youtu.be/WiblSpbLZrs

---

# Setup

## Create Environment
python -m venv langgraph_env1

Activate environment:

### Windows

langgraph_env1\Scripts\activate


### Mac/Linux

source langgraph_env1/bin/activate


---

# Install Packages

pip install langgraph python-dotenv

pip install langchain langchain-groq

pip install -U "psycopg[binary,pool]" langgraph-checkpoint-postgres
---

# Create .env File

```env
GROQ_API_KEY=your_api_key_here
```

---
