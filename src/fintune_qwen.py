import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # 单卡训练
import torch
import json
from datasets import load_dataset
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
    TrainerCallback
)
from peft import LoraConfig, get_peft_model, TaskType
# ==========================================
# 1. 配置参数
# ==========================================
MODEL_PATH = "/saved_file2/zhigao/models/fintuned_qwen3/base_model_qwen3-8b/qwen/Qwen3-8B"
OUTPUT_DIR = "/saved_file2/zhigao/models/fintuned_qwen3/sft2"
TRAIN_DATA_PATH = "/home/zhigao/fly/final/z1120/dataset_v1/finetune_data/train.json"
VAL_DATA_PATH = "/home/zhigao/fly/final/z1120/dataset_v1/finetune_data/val.json"

LORA_RANK = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
MAX_SEQ_LENGTH = 4096

# ==========================================
# 2. 实时日志回调
# ==========================================
class RealTimeLogCallback(TrainerCallback):
    def __init__(self, log_path: str):
        self.log_path = log_path
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        with open(self.log_path, "w", encoding="utf-8") as f:
            f.write("=== Qwen3-8B Combat LoRA Training Logs ===\n")

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and "loss" in logs:
            with open(self.log_path, "a", encoding="utf-8") as f:
                log_entry = {
                    "step": state.global_step,
                    "epoch": round(state.epoch, 4) if state.epoch else None,
                    "loss": round(logs.get("loss", 0.0), 4),
                    "learning_rate": logs.get("learning_rate"),
                }
                f.write(json.dumps(log_entry) + "\n")
                f.flush()

# ==========================================
# 3. 自定义 Trainer (加入样本加权损失 & 防止数值溢出)
# ==========================================
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        weights = inputs.pop("weight", None)
        labels = inputs.pop("labels", None)
        
        # 【安全网 1】: 只保留模型认识的特征，阻断任何可能的脏数据传入底层
        allowed_keys = ["input_ids", "attention_mask", "position_ids", "inputs_embeds", "past_key_values", "use_cache"]
        clean_inputs = {k: v for k, v in inputs.items() if k in allowed_keys}
        
        outputs = model(**clean_inputs)
        
        if labels is None:
            return (outputs.loss, outputs) if return_outputs else outputs.loss
            
        # 强制转为 float32 防止 NaN 梯度爆炸
        logits = outputs.logits.float()
        
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        loss = loss.view(shift_labels.size(0), -1)
        
        valid_mask = (shift_labels != -100).float()
        valid_token_count = valid_mask.sum(dim=1).clamp(min=1e-5)
        
        loss_per_sample = (loss * valid_mask).sum(dim=1) / valid_token_count
        
        if weights is not None:
            weights = weights.to(loss_per_sample.device).view(-1)
            weighted_loss = (loss_per_sample * weights).mean()
        else:
            weighted_loss = loss_per_sample.mean()
            
        outputs.loss = weighted_loss
        return (weighted_loss, outputs) if return_outputs else weighted_loss

# ==========================================
# 4. 自定义 Collator (安全提取特征)
# ==========================================
@dataclass
class CustomDataCollator:
    tokenizer: Any
    pad_to_multiple_of: Optional[int] = None
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        weights = [feature.get("weight", 1.0) for feature in features]
        
        # 【安全网 2】: 剔除 instruction 等字符串列，防止被错误 batch 化导致崩溃
        clean_features = []
        for f in features:
            clean_features.append({
                "input_ids": f["input_ids"],
                "attention_mask": f["attention_mask"],
                "labels": f["labels"]
            })
            
        base_collator = DataCollatorForSeq2Seq(
            self.tokenizer, 
            padding=True, 
            pad_to_multiple_of=self.pad_to_multiple_of
        )
        batch = base_collator(clean_features)
        batch["weight"] = torch.tensor(weights, dtype=torch.float32)
        return batch

# ==========================================
# 5. 主流程
# ==========================================
def main():
    print(">>> 1. 正在加载 Tokenizer 和 模型...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
        attn_implementation="flash_attention_2" 
    )

    print(">>> 2. 正在注入 LoRA 适配器...")
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(">>> 3. 正在加载和预处理数据...")
    dataset = load_dataset("json", data_files={"train": TRAIN_DATA_PATH, "val": VAL_DATA_PATH})

    def preprocess_function(example):
        prompt_text = f"{example['instruction']}\n{example['input']}"
        messages = [{"role": "user", "content": prompt_text}]
        
        prompt_str = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(example["output"], add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
        
        input_ids = prompt_ids + response_ids
        
        if len(input_ids) > MAX_SEQ_LENGTH:
            input_ids = input_ids[:MAX_SEQ_LENGTH]
            prompt_len = min(len(prompt_ids), MAX_SEQ_LENGTH)
        else:
            prompt_len = len(prompt_ids)
            
        labels = [-100] * prompt_len + input_ids[prompt_len:]
        
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
            "weight": example.get("weight", 1.0)
        }

    tokenized_datasets = dataset.map(preprocess_function, remove_columns=dataset["train"].column_names)

    print(">>> 4. 配置 Trainer 并启动训练...")
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=1.0e-4,
        num_train_epochs=3.0,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=True,
        logging_steps=1,
        save_steps=1000,
        remove_unused_columns=False,
        report_to="none"
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["val"],
        data_collator=CustomDataCollator(tokenizer=tokenizer),
        callbacks=[RealTimeLogCallback(log_path="/home/zhigao/fly/final/z1120/finetune/peft/training_loss.log")]
    )

    trainer.train()
    
    print(">>> 5. 训练完成，正在保存模型...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"LoRA 权重已保存至：{OUTPUT_DIR}")

if __name__ == "__main__":
    main()