import chunk
from decimal import Decimal

import langchain
from fastapi.encoders import jsonable_encoder
from sqlalchemy.ext.asyncio import result

from app.infra.database import AsyncSessionFactory
from app.modules.product.models import Product
from app.modules.product.service import ProductService
from langchain.tools import tool

from app.rag import retriever
from app.rag.models import ParentChunk


@tool
async def  query_candidate_products(
        categories: list[str],
        premium_min: Decimal,
        limit_per_category: int=5
):
    """
    根据险种和保费条件查询可用于推荐的候选保险产品。当用户咨询具体保险产品或需要保险产品推荐时使用。

    Args:
        categories: 产品分类列表，可选值为 medical、critical_illness、life、accident。
        premium_min: 最低保费上限，可选参数，只返回最低保费小于该值的产品。
        limit_per_category: 每个险种最多返回的产品数量，可选参数，默认5。
    """
    async with AsyncSessionFactory() as session:
        #1
        service=ProductService(session)
        #2调用service 得到候选产品
        products:list[Product]=await service.list_candidates(
            categories,
            premium_min,
            limit_per_category
        )
        #3 返回给ai，最好把prduct处理成json
        # 3.返回给AI，最好把Product处理成json返回
        return jsonable_encoder(products)

from app.rag.models import ParentChunk



async def retrieve_insurance_clause(
    query: str,
    product_id: int,
    k: int = 5,
) -> list[str]:
    """查询指定保险产品的条款内容。

    Args:
        query: 需要从保险条款中查询的问题。
        product_id: 保险产品ID。
        k: 返回的文档数量，默认为 5。
    """
    # 1. 检索父块
    chunks: list[ParentChunk] = await retriever.retrieve(
        query=query,
        k=k,
        product_id=product_id,
    )

    # 2. 把查询到的 parent_chunk 格式化成字符串列表返回给大模型
    results = [
        f"section_path: {chunk.section_path}\ncontent: {chunk.content}"
        for chunk in chunks
    ]

    return results


