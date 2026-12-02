"""Persistent Chroma memory with explicit local Ollama embeddings."""
from uuid import uuid4
from datetime import datetime, timezone

class MemoryStore:
    def __init__(self, path, client, embedding_model):
        import chromadb
        self._db = chromadb.PersistentClient(path=str(path))
        self._model = embedding_model
        self._client = client
        # Dedicated collection prevents accidental reuse with a different embedding model.
        import hashlib
        name = 'mem_' + hashlib.sha256(embedding_model.encode()).hexdigest()[:16]
        self.collection = self._db.get_or_create_collection(name=name, metadata={'hnsw:space': 'cosine'})

    def _embed(self, text):
        return self._client.embed(model=self._model, input=text)['embeddings'][0]

    def save(self, text):
        text = text.strip()
        if not text or len(text) > 500: raise ValueError('Memory must contain 1–500 characters')
        # Exact duplicate suppression only; contradictory/outdated facts remain a limitation.
        existing = self.collection.get(where={'text_key': text.casefold()}, include=['documents'])
        if existing['ids']: return {'saved': False, 'reason': 'duplicate', 'id': existing['ids'][0]}
        mem_id = str(uuid4())
        self.collection.add(ids=[mem_id], documents=[text], embeddings=[self._embed(text)], metadatas=[{'text_key': text.casefold(), 'created_at': datetime.now(timezone.utc).isoformat()}])
        return {'saved': True, 'id': mem_id}

    def retrieve(self, query, limit=3, max_distance=0.65):
        if not self.collection.count(): return []
        res = self.collection.query(query_embeddings=[self._embed(query)], n_results=min(limit, self.collection.count()), include=['documents', 'distances', 'metadatas'])
        hits = []
        for mid, text, distance, metadata in zip(res['ids'][0], res['documents'][0], res['distances'][0], res['metadatas'][0]):
            if distance is not None and distance <= max_distance:
                hits.append({'id': mid, 'text': text, 'distance': round(float(distance), 4), 'metadata': metadata})
        return hits

    def list_all(self, limit=100):
        res = self.collection.get(limit=limit, include=['documents', 'metadatas'])
        return [{'id': mid, 'text': text, 'metadata': meta} for mid, text, meta in zip(res['ids'], res['documents'], res['metadatas'])]

    def delete(self, memory_id):
        self.collection.delete(ids=[memory_id])
