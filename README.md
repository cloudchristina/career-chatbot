---
title: career-chatbot
app_file: app.py
sdk: gradio
sdk_version: 6.2.0
---
# Career Chatbot

AI career assistant that answers questions about your LinkedIn profile with factual accuracy evaluation and LLM observability.

## Features

- **Chat** - GPT-4o-mini chatbot representing your profile
- **Evaluation** - Groq/Llama checks response accuracy
- **Observability** - Langfuse tracing for all LLM calls
- **Lead Capture** - Pushover notifications for contacts

## Setup

```bash
# Install
uv add -r requirements.txt

# Configure .env (see .env.example)
OPENAI_API_KEY=your_key
GROQ_API_KEY=your_key
LANGFUSE_PUBLIC_KEY=your_key
LANGFUSE_SECRET_KEY=your_key

# Add profile.pdf (LinkedIn export)

# Run
uv run app.py
```

Open http://localhost:7860

## Tech Stack

- OpenAI GPT-4o-mini (chat)
- Groq Llama 3.1 (evaluation)
- Langfuse (observability)
- Gradio (UI)
