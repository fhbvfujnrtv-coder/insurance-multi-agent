import asyncio
import os
import httpx
from dotenv import load_dotenv
from langchain_milvus import Milvus

from app.infra.database import AsyncSessionFactory
from .repository import ParentChunkRepository

load_dotenv()


async def rerank_by_api(query: str, docs: list, top_n: int):
    if not docs:
        return []
    api_key = os.getenv("OPENAI_API_KEY")
    async with httpx.AsyncClient(timeout=15.0, trust_env=False) as client:
        resp = await client.post(
            "https://dashscope.aliyuncs.com/compatible-api/v1/reranks",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": "qwen3.7-text-rerank",
                "query": query,
                "documents": [d.page_content for d in docs],
                "top_n": min(top_n, len(docs)),
            },
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        return [docs[item["index"]] for item in results]


class ParentChunkRetriever:

    def __init__(self, vector_store: Milvus):
        self._vector_store = vector_store

    async def retrieve(self, query: str, k: int, product_id: int):
        # 1. 混合检索粗排（用 ranker_type="rrf" + asyncio.to_thread 避开异步方法报错）
        raw_chunks = await asyncio.to_thread(
            self._vector_store.similarity_search,
            query,
            k=10,
            expr=f"product_id == {product_id}",
            ranker_type="rrf",
            ranker_params={"k": 60},
        )
        child_chunks = await rerank_by_api(query, raw_chunks, top_n=k)

        # 2. 从子块中拿到 parent_id，并且去重
        parent_ids = list(
            dict.fromkeys(
                child.metadata.get("parent_id")
                for child in child_chunks
                if child.metadata.get("parent_id")
            )
        )
        if not parent_ids:
            return []

        # 3. 查询父块
        async with AsyncSessionFactory() as session:
            repo = ParentChunkRepository(session)
            parents = await repo.query_by_ids(parent_ids)

        # 4. 把 parents 按照检索回来的顺序排序
        parent_id_dict = {
            str(parent.id): parent
            for parent in parents
        }
        parent_chunks = [
            parent_id_dict.get(id)
            for id in parent_ids
            if id in parent_id_dict
        ]

        return parent_chunks
# 加在 app/rag/retriever.py 文件最底部
# from app.infra.milvus import vector_store  # 替换为你项目里实际导出 vector_store 的路径
#
# retriever = ParentChunkRetriever(vector_store)
