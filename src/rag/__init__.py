from docling.document_converter import DocumentConverter
from docling_core.types.io import DocumentStream
from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
from io import BytesIO
from chromadb import PersistentClient
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pathlib import Path

db_path = Path("chroma_db")
db_path.mkdir(exist_ok=True)


class RAG:
    client = PersistentClient(db_path)
    collection = client.get_or_create_collection("documents", embedding_function=SentenceTransformerEmbeddingFunction(
        model_name="intfloat/multilingual-e5-large", device="cpu"))  # type: ignore

    def load_document_bytes_to_db(self, document_bytes: BytesIO, document_name="document"):
        doc_stream = DocumentStream(name=document_name, stream=document_bytes)
        conversion_result = DocumentConverter().convert(doc_stream)
        chunker = HierarchicalChunker()
        chunks = list(chunker.chunk(conversion_result.document))
        texts = []
        metadatas = []
        ids = []
        for i, chunk in enumerate(chunks):
            text = chunker.contextualize(chunk)
            if len(text.strip()) > 10:
                texts.append(text)
                metadatas.append(
                    {"chunk_id": i, "doc_filename": document_name})
                ids.append(f"{document_name}_{i}")
        self.collection.add(ids=ids, documents=texts, metadatas=metadatas)

    def get_chunks_count(self):
        return self.collection.count()

    def query_context(self, text: str, results_number: int):
        results = self.collection.query(query_texts=[text], n_results=results_number, include=[
                                        "documents", "metadatas", "distances"])
        sources = results["documents"][0] if results["documents"] else []
        return "\\n\\n".join(
            [f"[{i+1}] {doc}" for i, doc in enumerate(sources)])


__all__ = ["RAG"]
