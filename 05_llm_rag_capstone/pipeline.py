"""Project 04: capstone pipeline interfaces."""


class RAGPipeline:
    def __init__(self, retriever=None, reranker=None, generator=None):
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator

    def retrieve(self, query, top_k=5):
        raise NotImplementedError("Implement after Project 02")

    def rerank(self, query, documents):
        raise NotImplementedError("Optional: implement after Project 02 reranker milestone")

    def generate(self, query, context):
        raise NotImplementedError("Implement after Project 03")

    def answer(self, query):
        raise NotImplementedError("Final integration task")
