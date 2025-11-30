from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="llama3",
    base_url="http://localhost:11434/v1",
    api_key="NA"
)

try:
    print("Sending test query to Ollama...")
    response = llm.invoke("Hello, are you working?")
    print("Response received:")
    print(response.content)
except Exception as e:
    print(f"Error: {e}")
