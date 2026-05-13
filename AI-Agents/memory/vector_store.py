from chromadb.utils import embedding_functions
import chromadb
from chromadb.api.types import EmbeddingFunction

class VectorStore:
    def __init__(self):
        local_ef: EmbeddingFunction  = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        self.client = chromadb.Client()
        self.collection = self.client.create_collection(name="my_collection", embedding_function=local_ef)

    def add(self, id, documents, metadata):
        print(f"Adding to vector store: ID={id}, Document={documents}, Metadata={metadata}")
        self.collection.add(ids=[id], documents=[documents], metadatas=[metadata])

    def query(self, query: str):
        results = self.collection.query(query_texts=[query], n_results=1)
        print(results)
        return  results['metadatas'][0]
