from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

@tool
def search_policy_docs(query:str) -> str:
    """Search the company policy documents and return the most relevant informatio"""

    return "Policy says 20 days of annual leave."

tools = [search_policy_docs]
llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")

llm_with_tools = llm.bind_tools(tools)

response = llm_with_tools.invoke("How many leaves can I take in a year?")
print(f"Calls made to tools: {bool(response.tool_calls)}")
print(f"Response: {response.content}")

response2 = llm_with_tools.invoke("What is the weather in Tokyo?")
print(f"Calls made to tools: {bool(response2.tool_calls)}")
print(f"Response: {response2.text}")





    