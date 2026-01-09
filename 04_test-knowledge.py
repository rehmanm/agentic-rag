from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document

load_dotenv()

text_data = [
    "Company Leave Policy: Employees get 20 days of annual leave.",
    "Expense Reimbursement: Submit all receipts within 30 days."
]

docs = [Document(page_content=text) for text in text_data]

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector_store = InMemoryVectorStore.from_documents(docs, embeddings)

@tool
def search_policy_docs(query:str) -> str:
    """Search the company policy documents and return the most relevant informatio"""

    retreived_docs = vector_store.similarity_search(query, k=1)
    return retreived_docs[0].page_content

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
print(agent_executor("How to get my expenses reimbursed?"))
print(agent_executor("What is the weather in Tokyo?"))