import os
import json
import random
import re
import requests
import numpy as np
import concurrent.futures
import time

def robust_json_extractor(text):
    if text is None: return None
    text = text.strip()
    
    # 移除可能存在的 <think> 标签及其内容
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    text = re.sub(r'<think>.*', '', text, flags=re.DOTALL)
    text = text.strip()
    
    try:
        return json.loads(text)
    except:
        pass
        
    match = re.search(r'\x60{3}(?:json)?\s*(\{.*?\})\s*\x60{3}', text, re.DOTALL)
    if match:
        try: return json.loads(match.group(1))
        except: pass
        
    match = re.search(r'(\{.*\})', text, re.DOTALL)
    if match:
        try: return json.loads(match.group(1))
        except: pass
        
    return None

class OnlineLLMRedBrain:
    def __init__(self, api_key, model_name, map_size, initial_enemies_str, update_interval_sec=3.0):
        self.update_interval = update_interval_sec
        self.last_think_time = -1e9
        self.history = {} 
        self.history_max_len = 10 
        self.map_w, self.map_h = map_size
        self.initial_enemies_str = initial_enemies_str
        
        self.api_key = api_key
        self.model_name = model_name
        self.api_url = "https://api.siliconflow.cn/v1/chat/completions"
        
        print(f"🌐 [Online Red Brain] Initializing API Engine...")
        print(f"   Model: {self.model_name}")
        print(f"   API Endpoint: {self.api_url}")

    def reset_for_new_scenario(self, map_size, initial_enemies_str):
        self.history = {} 
        self.last_think_time = -1e9
        self.map_w, self.map_h = map_size
        self.initial_enemies_str = initial_enemies_str
        print("🧠 [Online Red Brain] Memory wiped. Ready for new scenario.")

    def observe(self, t, friend_idx):
        for fid, finfo in friend_idx.items():
            if fid not in self.history:
                self.history[fid] = []
            if not self.history[fid] or self._dist(self.history[fid][-1], finfo["pos"]) > 1.0:
                self.history[fid].append(list(finfo["pos"]))
                if len(self.history[fid]) > self.history_max_len:
                    self.history[fid].pop(0)

    def _dist(self, p1, p2):
        return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)**0.5

    def _call_api(self, instruction, input_data, max_retries=3):
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        system_message = (
            "You are an AI assistant specialized in trajectory prediction. "
            "Do NOT include any reasoning, explanation, or <think> tags. "
            "You MUST output the result in strict JSON format. "
            "Your response MUST be a valid JSON object with EXACTLY two keys: "
            "\"thought_process\" (a short string) and \"prediction\" (a list of 10 [x,y] coordinates). "
            "Reference Example:{\"thought_process\": \"Unit moving East-North...\", \"prediction\": [[10.0,20.0],[11.0,21.0]]}"
        )
        
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": f"{instruction}\n{input_data}"}
            ],
            "temperature": 0.1,
            "top_p": 0.9,
            "max_tokens": 1024
        }
        
        # 加入重试机制与更长的超时时间
        for attempt in range(max_retries):
            try:
                response = requests.post(self.api_url, json=payload, headers=headers, timeout=600)
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
            except Exception as e:
                print(f"   [API Request Failed - Attempt {attempt+1}/{max_retries}] {e}")
                if attempt < max_retries - 1:
                    time.sleep(2) # 失败后稍作等待再重试
        return None

    def step(self, t, enemy_idx, friend_idx):
        if t < self.last_think_time + self.update_interval - 1e-9:
            return {} 
            
        self.last_think_time = t
        
        ap_units = {eid: einfo for eid, einfo in enemy_idx.items() if einfo.get("type") == "AP"}
        if not ap_units or not friend_idx:
            return {}

        requests_data = []
        
        for eid, einfo in ap_units.items():
            f_targets = {fid: f for fid, f in friend_idx.items() if fid.startswith("F") and f.get("hp", 200) > 0}
            b_targets = {fid: f for fid, f in friend_idx.items() if fid.startswith("B") and f.get("hp", 200) > 0}
            
            target_pool = {}
            if f_targets and b_targets:
                if random.random() < 0.60:
                    target_pool = b_targets
                else:
                    target_pool = f_targets
            else:
                target_pool = b_targets if b_targets else f_targets
                
            closest_fid = None
            min_d = float('inf')
            for fid, finfo in target_pool.items():
                d = self._dist(einfo["pos"], finfo["pos"])
                if d < min_d:
                    min_d = d
                    closest_fid = fid
            
            if not closest_fid or len(self.history.get(closest_fid, [])) < 3:
                continue 
            
            instruction = f"Analyze the intent of {closest_fid} and predict its trajectory for the next 2 seconds."
            
            def format_coord(v):
                return f"{int(v)}" if v == int(v) else f"{round(v, 1)}"
            
            hist_str_list = [f"[{format_coord(p[0])}, {format_coord(p[1])}]" for p in self.history[closest_fid]]
            history_str = ", ".join(hist_str_list)
            
            input_data = (
                f"Map: {self.map_w}x{self.map_h}\n"
                f"Enemies (Initial): {self.initial_enemies_str}\n"
                f"History: {history_str}"
            )
            
            requests_data.append({
                "eid": eid,
                "fid": closest_fid,
                "instruction": instruction,
                "input_data": input_data
            })

        if not requests_data:
            return {}

        print(f"⏱️ [t={t:.1f}] Requesting Online API for {len(requests_data)} units concurrently...")
        
        commands = {}
        
        # 控制并发数为3，防止瞬间发包过多
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            future_to_req = {
                executor.submit(self._call_api, req["instruction"], req["input_data"]): req 
                for req in requests_data
            }
            
            for future in concurrent.futures.as_completed(future_to_req):
                req = future_to_req[future]
                eid = req["eid"]
                fid = req["fid"]
                raw_text = future.result()
                
                parsed_data = robust_json_extractor(raw_text)
                
                if parsed_data and "prediction" in parsed_data and len(parsed_data["prediction"]) > 0:
                    intercept_point = random.choice(parsed_data["prediction"]) 
                    commands[eid] = {
                        "intercept_point": intercept_point,
                        "predicted_trajectory": parsed_data["prediction"],
                        "target_id": fid
                    }
                    print(f"   => AP [{eid}] intercepting [{fid}] at {intercept_point}")
                else:
                    print(f"   => AP [{eid}] failed to parse API response.")

        return commands