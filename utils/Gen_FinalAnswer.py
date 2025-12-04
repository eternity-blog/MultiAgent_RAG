# /utils/Gen_FinalAnswer.py
import sys
import os
import logging

# 添加 KGARevion 路径
kga_utils_path = "/root/autodl-tmp/KGARevion"
if kga_utils_path not in sys.path:
    sys.path.append(kga_utils_path)

from KGARevion_Call import Final_Gen

logger = logging.getLogger("Gen_FinalAnswer")

def _Gen_FinalAnswer(filtered_triplets, query):
    try:
        logger.info(f"调用 Final_Gen，三元组类型: {type(filtered_triplets)}")
        
        response = Final_Gen(filtered_triplets, query)
        
        logger.info(f"Final_Gen 返回类型: {type(response)}")
        
        return response
        
    except Exception as e:
        logger.error(f"Gen_FinalAnswer 调用失败: {e}", exc_info=True)
        
        return None