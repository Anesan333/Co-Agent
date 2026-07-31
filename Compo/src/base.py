import os
from tqdm import tqdm
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoProcessor
from typing import List, Dict, Optional, Tuple, Any
from PIL import Image


class BaseAgent:
    """
    基础智能体类，封装了与视觉大模型（如Qwen3-VL）的交互。
    """
    def __init__(self, model, processor, role_prompt: str, device: str = "cuda"):
        self.model = model
        self.processor = processor
        self.role_prompt = role_prompt
        self.device = device

    def generate(self, image: str, context: str, **kwargs) -> str:
        messages = [
            {"role": "system", "content": self.role_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": context}
                ]
            }
        ]
        # 根据 Qwen-VL 家族的特性构造 prompt
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=kwargs.get("max_new_tokens", 512))
        
        generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, outputs)]
        response = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        return response
    
if __name__ == "__main__":

    name = "/home/xiaoyyan/Data/xiaoyu/models/Qwen3-VL-8B-Instruct"

    # default: Load the model on the available device(s)
    model = AutoModelForImageTextToText.from_pretrained(
        name, dtype="auto", device_map="auto"
    )

    processor = AutoProcessor.from_pretrained(name)

    role_prompt = ""

    agent = BaseAgent(model, processor,role_prompt)

    miao = agent.generate("https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg",
                   "Describe this image.")
    
    print(miao)