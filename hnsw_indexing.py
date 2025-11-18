import hnswlib
import numpy as np
import pickle
from embedding_handler import EmbeddingHandler

class Indexing:

    def __init__(self, dim, num_elements):
        self.dim = dim

        self.p = hnswlib.Index(space='cosine', dim=dim)

        # max_elements must match (or exceed) actual number you will insert
        # Increased M to 16 for better connectivity and recall
        self.p.init_index(max_elements=num_elements, ef_construction=200, M=16)

    def add_elements(self, data):
        # data shape => (N, dim)
        num_elements = data.shape[0]
        ids = np.arange(num_elements)

        self.p.add_items(data, ids)

    def search_queries(self, query_vector, k=3):
        query_vector = np.array(query_vector, dtype="float32")
        # Set ef higher for better recall (should be >= k)
        self.p.set_ef(max(50, k * 2))
        return self.p.knn_query(query_vector, k=k)
