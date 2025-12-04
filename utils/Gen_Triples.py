# /utils/Gen_Triples.py
import sys
import os

# 添加 KGARevion 路径
kga_utils_path = "/root/autodl-tmp/KGARevion"
if kga_utils_path not in sys.path:
    sys.path.append(kga_utils_path)

from KGARevion_Call import run_query

def _Gen_Rev2_Triples(query):
    
    return run_query(query)