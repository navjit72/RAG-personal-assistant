from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

# 1. Load your PDF
loader = PyPDFLoader("data.pdf")
data = loader.load()

# 2. Split text into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = text_splitter.split_documents(data)

# 3. Create Local Embeddings
local_embeddings = OllamaEmbeddings(model="nomic-embed-text")

# 4. Store in Local Vector Database
vector_db = Chroma.from_documents(
    documents=chunks, 
    embedding=local_embeddings,
    persist_directory="./my_local_db"
)

# 5. Initialize Local Chat Model
local_llm = ChatOllama(model="llama3.2:3b", temperature=0)

# 6. Setup the Retrieval Chain
qa_chain = RetrievalQA.from_chain_type(
    llm=local_llm, 
    retriever=vector_db.as_retriever()
)

question = "What does this document say about the main project goals?"
response = qa_chain.invoke(question)

print("\n--- AI RESPONSE ---")
print(response["result"])