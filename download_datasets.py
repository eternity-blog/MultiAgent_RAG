# -*- coding: utf-8 -*-
"""
下载医学 QA 数据集（通过 hf-mirror.com 镜像）
包括：
- openlifescienceai/medmcqa
- qiaojin/PubMedQA（含多个配置）
- kroshan/BioASQ
"""

import os
from datasets import load_dataset

# 使用 Hugging Face 镜像源
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# 目标数据集（含 PubMedQA 的配置项）
datasets_to_download = {
    "MedMCQA": {"repo": "openlifescienceai/medmcqa", "config": None},
    "PubMedQA": {"repo": "qiaojin/PubMedQA", "config": "pqa_labeled"},
    "BioASQ": {"repo": "kroshan/BioASQ", "config": None},
}

# 下载路径为当前目录下 datasets 文件夹
output_dir = os.path.join(os.getcwd(), "datasets")
os.makedirs(output_dir, exist_ok=True)

print(f"📂 当前下载目录：{output_dir}")
print("🚀 开始下载医学 QA 数据集...\n")

for name, info in datasets_to_download.items():
    repo = info["repo"]
    config = info["config"]
    save_path = os.path.join(output_dir, name)

    # 如果该数据集已存在，则跳过
    if os.path.exists(save_path) and os.listdir(save_path):
        print(f"⏩ 检测到 {name} 已存在，跳过下载。\n")
        continue

    print(f"🔹 正在下载 {name} ...")
    try:
        if config:
            dataset = load_dataset(repo, config)
        else:
            dataset = load_dataset(repo)

        dataset.save_to_disk(save_path)
        print(f"✅ {name} 下载完成，已保存到: {save_path}\n")
    except Exception as e:
        print(f"❌ 下载 {name} 失败: {e}\n")

print("🎉 所有任务完成！")

