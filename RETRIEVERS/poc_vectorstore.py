from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

documents = [
    Document(page_content="The future of energy is Renewable energies"),
    Document(page_content="Solar energy is the best optimal solution for the next decade"),
    Document(page_content="Wind energy is the most underrated energies which need more research and investments"),
    Document(page_content="HydroPower needs to be more optimized for flood regions of the world"),
]

embedding_model = HuggingFaceEmbeddings()

vector_store = Chroma.from_documents(
    documents=documents,
    embedding=embedding_model,
    collection_name="my_collection"
)

retriever = vector_store.as_retriever(search_kwargs={"k": 2})

query = "What is solar used for"

results = retriever.invoke(query)

for i, doc in enumerate(results):
    print(f"\n ------Result {i + 1}--------")
    print(f"\n Content: \n {doc.page_content}...")