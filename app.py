import os
from dotenv import load_dotenv
from llama_index.core.response.pprint_utils import pprint_response
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.indices.postprocessor import SimilarityPostprocessor
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, load_index_from_storage
load_dotenv()
os.environ['OpenAI_API_Key'] = os.getenv("OpenAI_API_Key")
groq_api_key = os.getenv("Groq_API_Key")

PERSIST_DIR = "./storage"
if not os.path.exists(PERSIST_DIR):
    document = SimpleDirectoryReader("content").load_data()
    index = VectorStoreIndex.from_documents(document)
    index.storage_context.persist(persist_dir= PERSIST_DIR)
else:
    storage_context= StorageContext.from_defaults(persist_dir= PERSIST_DIR)
    index= load_index_from_storage(storage_context)

retriever = VectorIndexRetriever(index=index, similarity_top_k=1)
postprocessor = SimilarityPostprocessor(similarity_cutoff=0.80)
query_engine= RetrieverQueryEngine(retriever=retriever, node_postprocessors=[postprocessor])
response= query_engine.query("What Services do you offer? ")
pprint_response(response, show_source=True)
print(response)