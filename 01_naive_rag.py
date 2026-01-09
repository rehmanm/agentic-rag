import os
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

query = "How many holidays do I get"

retreived_docs = vector_store.similarity_search(query, k=1)
print(f"Retrieved Context: {retreived_docs[0].page_content}")