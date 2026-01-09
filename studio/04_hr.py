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
llm = ChatGoogleGenerativeAI(model="models/gemini-2.5-flash")

llm_with_tools = llm.bind_tools(tools)

from langgraph.graph import StateGraph, START, END
from langgraph.graph import MessagesState
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt import tools_condition

from langchain_core.messages import SystemMessage, HumanMessage

sys_message = SystemMessage(content="You are a HR bot. If a question is not about leave or expenses, say you don't know.")

def assistant(state: MessagesState):
    return {"messages": llm_with_tools.invoke([sys_message] + state["messages"])}


builder = StateGraph(MessagesState)
builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools=tools))

builder.add_edge(START, "assistant")
builder.add_conditional_edges("assistant", tools_condition)
builder.add_edge("tools", "assistant")

graph = builder.compile()

messages = graph.invoke({
    "messages": HumanMessage(content = "What is the weather in tokyo?")
})

for m in messages['messages']:
    m.pretty_print()