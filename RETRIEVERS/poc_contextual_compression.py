from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings, ChatHuggingFace, HuggingFacePipeline
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation", 
    pipeline_kwargs={
        "max_length": 2048,
        "temperature": 0.7,
    },
)

documents = [
    Document(page_content='Solar and Wind (with Storage): These are now commercially mature and cost-competitive. In prime resource regions, hybrid "solar/wind + battery storage" systems deliver firm, round-the-clock electricity at a levelized cost of $54–$82/MWh, which is cheaper than new coal in China ($70–$85/MWh) and new gas globally (over $100/MWh). Since 2010, solar PV installed costs have fallen 87%, onshore wind by 55%, and battery storage by 93%.'),
    Document(page_content="""Hydropower: While a mature baseload and storage technology, its commercial trajectory differs from solar and wind. Between 2010 and 2023, hydropower's levelized cost of electricity (LCOE) actually rose by 33% and installed costs by 92%, due to complex, site-specific construction and long lead times. It remains valuable for grid flexibility, but new projects face high upfront capital and permitting hurdles."""),
    Document(page_content="""Geothermal: This offers continuous baseload power with a high capacity factor (70–95%) and a competitive LCOE of roughly $50–$90/MWh. However, commercial viability is tempered by high upfront exploration and drilling risks, which create financial uncertainty and slow deployment despite favorable operating costs."""),
    Document(page_content="""Bioenergy: Commercial viability is highly variable and feedstock-dependent, as fuel accounts for 20–50% of generation costs. While some projects using local residues are cost-effective, broader deployment is limited by feedstock availability, transport costs, and competition for land, alongside financing hurdles."""),
    Document(page_content="""Marine Energy (Tidal/Wave): This is in the pre-commercial stage. LCOEs remain high (e.g., $0.20–$0.45/kWh for tidal), and global installed capacity is negligible. However, IRENA confirms a commercialization pathway, projecting costs could fall to roughly $120–$140/MWh once cumulative capacity reaches 2 GW, following the cost-reduction trajectory of offshore wind."""),
    Document(page_content="""Advanced Biofuels (Lignocellulosic): While technologically promising for decarbonizing transport, commercial viability is currently constrained. Second-generation biorefineries require very large capital investments (often hundreds of millions of dollars), and investors face risks from technology uncertainty, feedstock price volatility, and high enzyme costs. Policy support and market incentives are generally needed to bridge the commercialization gap."""),
]

embedding = HuggingFaceEmbeddings()

vector_store = FAISS.from_documents(documents, embedding)

base_retriever = vector_store.as_retriever(search_kwargs = {"k" : 5})

base_compressor = LLMChainExtractor.from_llm(llm)

compression_retriever = ContextualCompressionRetriever(base_retriever = base_retriever, base_compressor = base_compressor)

query="Which is the best form of commercially viable Renewable Energies"

results = compression_retriever.invoke(query)

for i, doc in enumerate(results):
    print(f"-------Result {i + 1}------------")
    print(f"Content: \n {doc.page_content}...")