"""UdaPlay's reusable vector store manager, shared by Part 1, Part 2 and the long-term memory.

`lib.vector_db.VectorStoreManager` keeps its collections in memory and sends embeddings to OpenAI's
default URL. `UdaPlayVectorStore` keeps the same API (`get_store`, `create_store`,
`get_or_create_store`, `delete_store`) but:
- stores every collection on disk (`chromadb.PersistentClient`), so Part 2 can reopen what Part 1 built;
- embeds through `OPENAI_BASE_URL` (the Vocareum endpoint), with the key from `OPENAI_API_KEY`.

Load the .env file before creating it. In the Udacity workspace, run the pysqlite3 setup cell
before importing this module (it imports chromadb).
"""
import os

import chromadb
from chromadb.utils import embedding_functions

from lib.vector_db import VectorStore, VectorStoreManager


class UdaPlayVectorStore(VectorStoreManager):
    """Persistent ChromaDB collections with OpenAI embeddings, one manager for the whole project."""

    def __init__(self, path: str = "chromadb"):
        # super().__init__ is not called: it would create an in-memory client and a default-URL
        # embedding function, the two things this class replaces.
        self.path = path
        self.chroma_client = chromadb.PersistentClient(path=path)
        self.embedding_function = embedding_functions.OpenAIEmbeddingFunction(
            api_key_env_var="OPENAI_API_KEY",
            api_base=os.getenv("OPENAI_BASE_URL"),
        )

    def __repr__(self) -> str:
        return f"UdaPlayVectorStore(path={self.path!r}, collections={self.collection_names()})"

    def get_store(self, name: str):
        """Like the inherited get_store, but opens the collection with this manager's embedding function.

        lib's version calls get_collection without it, so queries would be embedded with Chroma's
        default model instead of the one the collection was built with.
        """
        try:
            return VectorStore(self.chroma_client.get_collection(name, embedding_function=self.embedding_function))
        except Exception:
            return None

    def collection_names(self) -> list[str]:
        return sorted(c.name for c in self.chroma_client.list_collections())

    def rebuild_collection(self, name: str):
        """Delete the collection if it exists and create it again, empty.

        Re-running Part 1 therefore rebuilds the collection cleanly, with no duplicates.
        """
        self.delete_store(name)
        return self.chroma_client.create_collection(name=name, embedding_function=self.embedding_function)

    def open_collection(self, name: str):
        """Open an existing collection with the embedding function it was built with."""
        if name not in self.collection_names():
            raise RuntimeError(
                f"Collection '{name}' not found in ./{self.path}. "
                "Run Part 1 (Udaplay_01_starter_project.ipynb) first."
            )
        return self.chroma_client.get_collection(name, embedding_function=self.embedding_function)
