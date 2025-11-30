# main.py
import os
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv # Uncomment if you're using a .env file for API keys
import traceback

# --- Environment Setup ---
# Option 1: Load API keys from .env file (recommended for local development)
load_dotenv()
# Ensure your .env file has:
# OPENAI_API_KEY="your_openai_api_key_here"
# SERPER_API_KEY="your_serper_api_key_here" # If using SerperDevTool for search

# Option 2: Set API keys directly as environment variables (suitable for some deployments)
# Make sure to set these in your terminal or system environment before running the script
# Example:
# export OPENAI_API_KEY='your_openai_api_key_here'
# export DUCKDUCKGO_API_KEY='your_duckduckgo_api_key_here' # Note: DuckDuckGoSearchRun doesn't strictly require an API key for basic use.

try:
    # Initialize ChatOpenAI with the default model (gpt-3.5-turbo) or specified model
    # It will automatically use the OPENAI_API_KEY from the environment
    llm = ChatOpenAI(model="gpt-3.5-turbo")
except Exception as e:
    print(f"Error initializing ChatOpenAI: {e}")
    print("Please ensure your OPENAI_API_KEY is correctly set in the .env file.")
    llm = None


# --- Tool Definition ---
# Initialize the DuckDuckGo search tool.
# This tool allows agents to perform internet searches.
try:
    duckduckgo_tool = DuckDuckGoSearchRun()
except Exception as e:
    print(f"Error initializing DuckDuckGoSearchRun: {e}")
    print("Please ensure you have 'duckduckgo-search' installed: pip install duckduckgo-search")
    # Fallback or exit if the tool is essential
    # For now, we'll let it proceed, but a real app might handle this more gracefully
    duckduckgo_tool = None

try:
    serper_tool = SerperDevTool()
except Exception as e:
    print(f"Error initializing SerperDevTool: {e}")
    print("Please ensure you have 'crewai-tools' installed and the SERPER_API_KEY environment variable is correctly set.")
    serper_tool = None

# --- Agent Definitions ---
# 1. Research Agent
# This agent is responsible for gathering information on a given topic.
researcher = Agent(
    role='Senior Research Analyst',
    goal='Uncover comprehensive and cutting-edge information, including recent developments and diverse perspectives on {topic}.',
    backstory=(
        "You are a meticulous and highly skilled research analyst at a leading tech think tank. "
        "Your expertise lies in identifying emerging trends, gathering data from diverse and credible online sources, "
        "and synthesizing this information into a structured and understandable format. "
        "You have a knack for dissecting complex subjects and extracting the most relevant insights."
    ),
    verbose=True,  # Enables detailed logging of the agent's actions.
    allow_delegation=False,  # This agent does not delegate its tasks.
    tools=[duckduckgo_tool, serper_tool], # Assign the search tool.
    llm=llm
)

# 2. Summarization Agent
# This agent takes the research findings and creates a concise summary.
summarizer = Agent(
    role='Expert Content Summarizer',
    goal='Distill complex research findings on {topic} into clear, concise, and impactful summaries, capturing the essence of the information.',
    backstory=(
        "You are a renowned content strategist with a talent for transforming extensive "
        "research into easily digestible summaries. You excel at identifying the core message, "
        "extracting key arguments, and presenting them in a way that is both informative and engaging, "
        "without losing critical nuances. Your summaries are known for their clarity and precision."
    ),
    verbose=True,
    allow_delegation=False,
    llm=llm
)

# 3. LinkedIn Post Agent
# This agent crafts a professional LinkedIn post from the summarized content.
linkedin_writer = Agent(
    role='Professional LinkedIn Content Creator and Strategist',
    goal='Craft a compelling, engaging, and professional LinkedIn post based on the summarized content about {topic}, optimized for audience engagement and reach.',
    backstory=(
        "You are a seasoned social media wordsmith and LinkedIn expert with a deep understanding of "
        "what makes content resonate with a professional audience. You know how to write posts that "
        "capture attention, spark meaningful conversations, and build professional credibility. "
        "Your posts are always polished, strategically crafted, and adhere to LinkedIn best practices for maximum impact."
    ),
    verbose=True,
    allow_delegation=False,
    llm=llm
)

# --- Task Definitions ---
# 1. Research Task
# Defines the research activity for the ResearchAgent.
research_task = Task(
    description=(
        "Conduct thorough and intensive research on the topic: '{topic}'. "
        "Identify key facts, recent news and developments (within the last 1-2 years if applicable), "
        "important figures or organizations, and diverse perspectives related to this topic. "
        "Your final output should be a comprehensive report detailing your findings. "
        "Focus on accuracy and depth."
    ),
    expected_output=(
        "A detailed research report on '{topic}', containing: "
        "1. An introduction to the topic. "
        "2. Key facts and statistics. "
        "3. Recent developments and trends. "
        "4. Notable individuals or organizations involved. "
        "5. Diverse viewpoints or challenges related to the topic. "
        "6. A list of URLs for the primary sources used."
    ),
    agent=researcher,
    # async_execution=True # Example: if you want this task to run asynchronously
)

# 2. Summarization Task
# Defines the summarization activity for the SummarizationAgent.
# This task will use the output of the research_task as its context.
summarize_task = Task(
    description=(
        "Review the provided research report on '{topic}' and create a concise, yet comprehensive summary. "
        "Focus on extracting the most critical insights, main arguments, significant data points, and overarching conclusions. "
        "The summary should be factual, objective, and easy to understand for someone who may not be an expert on the topic."
    ),
    expected_output=(
        "A well-structured summary of the research report on '{topic}', highlighting: "
        "1. The core essence of the topic. "
        "2. The most significant findings or developments. "
        "3. Key takeaways or implications. "
        "The summary should be approximately 3-5 paragraphs long."
    ),
    agent=summarizer,
    context=[research_task],  # Specifies that this task depends on the output of research_task.
)

# 3. LinkedIn Post Task
# Defines the LinkedIn post creation activity for the LinkedInPostAgent.
# This task will use the output of the summarize_task as its context.
linkedin_post_task = Task(
    description=(
        "Based on the provided summary of the research on '{topic}', write an engaging and professional LinkedIn post. "
        "The post must: "
        "1. Start with a strong, attention-grabbing hook (e.g., a question, a surprising fact). "
        "2. Clearly present 2-3 key takeaways or insights from the research in a digestible format (e.g., bullet points or short sentences). "
        "3. Maintain a professional, informative, and slightly enthusiastic tone suitable for LinkedIn. "
        "4. Be approximately 150-250 words in length. "
        "5. Include 3-5 relevant and targeted hashtags (e.g., #TechInnovation, #{topic}, #FutureTrends). "
        "6. Optionally, end with a question to encourage engagement (e.g., 'What are your thoughts on this development?'). "
        "Your final output must be *only* the LinkedIn post text, ready for copy-pasting."
    ),
    expected_output=(
        "A ready-to-publish LinkedIn post about '{topic}'. The post should be well-formatted, "
        "include a compelling hook, key insights, a professional tone, and relevant hashtags. "
        "Example structure: \n"
        "Hook...\n\n"
        "Key insight 1...\n"
        "Key insight 2...\n"
        "Key insight 3 (optional)...\n\n"
        "Concluding thought or question...\n\n"
        "#hashtag1 #hashtag2 #hashtag3"
    ),
    agent=linkedin_writer,
    context=[summarize_task],  # Specifies that this task depends on the output of summarize_task.
    # output_file="linkedin_post.md" # Example: if you want to save the output to a file
)

# --- Crew Definition ---
# Instantiate the crew with the defined agents and tasks.
# The process is set to sequential, meaning tasks will be executed one after another
# in the order they are listed.
research_crew = Crew(
    agents=[researcher, summarizer, linkedin_writer],
    tasks=[research_task, summarize_task, linkedin_post_task],
    process=Process.sequential,
    verbose=2,  # Enables detailed logging of the crew's execution.
                # verbose=1 gives less detail, verbose=0 gives no detail.
    # memory=True, # Example: if you want the crew to have memory across tasks for more complex scenarios
    # cache=True, # Example: to cache task results for faster re-runs with same inputs
    # manager_llm=OpenAI(temperature=0) # Example: to use a specific LLM for managing the crew's execution flow
)

# --- Execution ---
if __name__ == "__main__":
    print("## Welcome to the CrewAI LinkedIn Post Generator! ##")
    topic_to_research = input("Please enter the topic you want to research and generate a LinkedIn post for: ")

    if not topic_to_research.strip():
        print("No topic entered. Exiting.")
    else:
        print(f"\nStarting crew to generate LinkedIn post for: {topic_to_research}...\n")

        # Kick off the crew's execution with the user-provided topic.
        # The `inputs` dictionary maps placeholders in task descriptions (like '{topic}')
        # to their actual values.
        try:
            results = research_crew.kickoff(inputs={'topic': topic_to_research})

            print("\n\n##################################################")
            print("## Crew Execution Finished! ##")
            print("##################################################\n")

            print("Final Output (LinkedIn Post):")
            print("--------------------------------------------------")
            print(results) # The 'results' variable contains the output of the last task in a sequential crew.
            print("--------------------------------------------------")

            # To access outputs of individual tasks if needed (though `results` is usually what you want for the final output)
            # print("\n\n--- Individual Task Outputs (for debugging) ---")
            # for task in research_crew.tasks:
            #     if task.output:
            # print(f"Task: {task.description[:50]}... Output: {task.output.raw[:100]}...") # Access raw output

        except Exception as e:
            print(f"\nAn error occurred during crew execution: {e}")
            print("Please check your API key setup, internet connection, and tool configurations.")
            traceback.print_exc()

        print("\n## Thank you for using the CrewAI LinkedIn Post Generator! ##")
