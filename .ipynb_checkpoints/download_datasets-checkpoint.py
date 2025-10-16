# -*- coding: utf-8 -*-
"""
下载医学 QA 数据集（通过 hf-mirror.com 镜像）
包括：
- openlifescienceai/medmcqa
- qiaojin/PubMedQA
- kroshan/BioASQ
"""

import os
from datasets import load_dataset

# 使用 Hugging Face 镜像源
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 目标数据集
datasets_to_download = {
    "MedMCQA": "openlifescienceai/medmcqa",
    "PubMedQA": "qiaojin/PubMedQA",
    "BioASQ": "kroshan/BioASQ",
}

# 下载路径为当前目录下datasets文件夹
output_dir = os.path.join(os.getcwd(), "datasets")
os.makedirs(output_dir, exist_ok=True)

print(f"当前目录：{output_dir}")
print("开始下载医学 QA 数据集...\n")

for name, repo in datasets_to_download.items():
    print(f"🔹 正在下载 {name} ...")
    try:
        dataset = load_dataset(repo)
        save_path = os.path.join(output_dir, name)
        dataset.save_to_disk(save_path)
        print(f"✅ {name} 下载完成，已保存到: {save_path}\n")
    except Exception as e:
        print(f"❌ 下载 {name} 失败: {e}\n")

print("🎉 所有任务完成！")
