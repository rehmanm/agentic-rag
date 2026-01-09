from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

@tool
def search_policy_docs(query:str) -> str:
    """Search the company policy documents and return the most relevant informatio"""

    return "Policy says 20 days of annual leave."

tools = [search_policy_docs]
llm = ChatGoogleGenerativeAI(
    model="models/gemini-2.5-flash",
    model_kwargs={"system_instruction": "You are a HR bot. If a question is not about leave or expenses, say you don't know."}
    )

llm_with_tools = llm.bind_tools(tools)


def agent_executor(query:str) -> str:
    response = llm_with_tools.invoke(query)

    if not response.tool_calls:
        return response.text

    return "I found the information you need: " + search_policy_docs.invoke({"query": query})


print(agent_executor("How many leaves can I take in a year?"))
print(agent_executor("What is the weather in Tokyo?"))