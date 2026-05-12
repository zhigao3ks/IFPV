import os
import json
import random
import re
import numpy as np
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

def robust_json_extractor(text):
    text = text.strip()
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    text = re.sub(r'<think>.*', '', text, flags=re.DOTALL)
    text = text.strip()
    
    try:
        return json.loads(text)
    except:
        pass
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if match:
        try: return json.loads(match.group(1))
        except: pass
    match = re.search(r'(\{.*\})', text, re.DOTALL)
    if match:
        try: return json.loads(match.group(1))
        except: pass
    return None

class LocalVLLMRedBrain:
    def __init__(self, base_model_path, lora_path, map_size, initial_enemies_str, update_interval_sec=2.0):
        self.update_interval = update_interval_sec
        self.last_think_time = -1e9
        
        # 记录蓝方（友军）的历史轨迹：fid -> list of positions
        self.history = {} 
        self.history_max_len = 10  # 必须保持10个点，与训练集一致
        
        # 记录环境的静态信息，用于构造严格对齐的 Input
        self.map_w, self.map_h = map_size
        self.initial_enemies_str = initial_enemies_str
        
        print(f"🧠 [Red Brain] Initializing Local vLLM Engine...")
        print(f"   Base: {base_model_path}")
        print(f"   LoRA: {lora_path}")
        
        self.llm = LLM(
            model=base_model_path,
            tensor_parallel_size=1,  
            trust_remote_code=True,
            gpu_memory_utilization=0.75, 
            enforce_eager=True,
            enable_lora=True,
            max_lora_rank=64,
            max_model_len=4096,
            disable_custom_all_reduce=True
        )
        
        self.lora_req = LoRARequest("red_brain_adapter", 1, lora_path) if lora_path else None
        
        # 参数与 eval.py 严格对齐
        self.sampling_params = SamplingParams(
            temperature=0.1, 
            top_p=0.9,
            max_tokens=1024,
            stop=["<|im_end|>"]
        )

    def observe(self, t, friend_idx):
        """每一帧调用，记录敌方轨迹"""
        for fid, finfo in friend_idx.items():
            if fid not in self.history:
                self.history[fid] = []
            
            # 控制采样频率：过滤掉距离过近的帧数据，确保时间步差类似训练集
            if not self.history[fid] or self._dist(self.history[fid][-1], finfo["pos"]) > 1.0:
                self.history[fid].append(list(finfo["pos"]))
                if len(self.history[fid]) > self.history_max_len:
                    self.history[fid].pop(0)

    def _dist(self, p1, p2):
        return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)**0.5

    def step(self, t, enemy_idx, friend_idx):
        if t < self.last_think_time + self.update_interval - 1e-9:
            return {} 
            
        self.last_think_time = t
        
        ap_units = {eid: einfo for eid, einfo in enemy_idx.items() if einfo.get("type") == "AP"}
        if not ap_units or not friend_idx:
            return {}

        prompts = []
        requests = []
        
        for eid, einfo in ap_units.items():
            # ================= 新增：4:6 比例的目标选择逻辑 =================
            
            # 1. 区分存活的战斗机(F)和轰炸机(B)
            f_targets = {fid: f for fid, f in friend_idx.items() if fid.startswith("F") and f.get("hp", 200) > 0}
            b_targets = {fid: f for fid, f in friend_idx.items() if fid.startswith("B") and f.get("hp", 200) > 0}
            
            target_pool = {}
            # 2. 如果两者都存活，按照 40% 选F，60% 选B 的概率决定当前 AP 的优先目标池
            if f_targets and b_targets:
                if random.random() < 0.60:
                    target_pool = b_targets
                else:
                    target_pool = f_targets
            else:
                # 如果只有一种存活，就只能打活着的
                target_pool = b_targets if b_targets else f_targets
                
            # 3. 在选定的目标池中，寻找最近的单位
            closest_fid = None
            min_d = float('inf')
            for fid, finfo in target_pool.items():
                d = self._dist(einfo["pos"], finfo["pos"])
                if d < min_d:
                    min_d = d
                    closest_fid = fid
            # ================================================================
            
            # 检查历史数据是否足够
            if not closest_fid or len(self.history.get(closest_fid, [])) < 3:
                continue 
            
            # 1. Instruction
            instruction = f"Analyze the intent of {closest_fid} and predict its trajectory for the next 2 seconds. Note: The history represents the past 2s of trajectory (10 points), and the output prediction is also 10 points for the future 2s."
            
            # 2. History 字符串处理
            def format_coord(v):
                return f"{int(v)}" if v == int(v) else f"{round(v, 1)}"
            
            hist_str_list = [f"[{format_coord(p[0])}, {format_coord(p[1])}]" for p in self.history[closest_fid]]
            history_str = ", ".join(hist_str_list)
            
            # 3. Input Data
            input_data = (
                f"Map: {self.map_w}x{self.map_h}\n"
                f"Enemies (Initial): {self.initial_enemies_str}\n"
                f"History: {history_str}"
            )
            
            # 4. Prompt 模板
            prompt = f"<|im_start|>user\n{instruction}\n{input_data}<|im_end|>\n<|im_start|>assistant\n"
            
            prompts.append(prompt)
            requests.append((eid, closest_fid))

        if not prompts:
            return {}

        print(f"⏱️ [t={t:.1f}] LLM predicting trajectories for {len(prompts)} units...")
        outputs = self.llm.generate(prompts, self.sampling_params, lora_request=self.lora_req, use_tqdm=False)

        commands = {}
        for req, out in zip(requests, outputs):
            eid, fid = req
            
            raw_text = out.outputs[0].text
            parsed_data = robust_json_extractor(raw_text)
            
            if parsed_data and "prediction" in parsed_data and len(parsed_data["prediction"]) > 0:
                # ================= 新增：随机选取预测点作为拦截坐标 =================
                intercept_point = random.choice(parsed_data["prediction"]) 
                # =====================================================================
                commands[eid] = {
                    "intercept_point":intercept_point,
                    "predicted_trajectory": parsed_data["prediction"],
                    "target_id": fid
                }
                print(f"   => AP [{eid}] intercepting [{fid}] at random future point {intercept_point}")
            else:
                print(f"   => AP [{eid}] failed to parse prediction.")

        return commands
    
    def reset_for_new_scenario(self, map_size, initial_enemies_str):
        """用于在连续多场仿真之间重置大脑的记忆状态"""
        self.history = {} 
        self.last_think_time = -1e9
        self.map_w, self.map_h = map_size
        self.initial_enemies_str = initial_enemies_str
        print("🧠 [Red Brain] Memory wiped. Ready for new scenario.")