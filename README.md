# AI LinkedIn Post Generator

This project uses CrewAI to create an intelligent system that can research topics, summarize content, and generate professional LinkedIn posts.

## Features

- Web research using DuckDuckGo search
- Content summarization
- Professional LinkedIn post generation
- Sequential processing using multiple AI agents

## Setup

1. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root and add your OpenAI API key:
```
OPENAI_API_KEY=your_api_key_here
```

## Usage

Run the script:
```bash
python main.py
```

When prompted, enter the topic you want to research. The system will:
1. Conduct research on the topic
2. Summarize the findings
3. Generate a professional LinkedIn post

## Requirements

- Python 3.8+
- OpenAI API key
- Internet connection for web research

## Note

Make sure you have a valid OpenAI API key as the CrewAI framework uses OpenAI's models for the agents' operations. 