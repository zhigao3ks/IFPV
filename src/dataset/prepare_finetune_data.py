import os
import json
import math
import random
import glob

def calculate_distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def generate_thought_process(history, future, enemies):
    if len(history) < 2:
        return "Stationary unit."
    
    start_pos = history[0]
    end_pos = history[-1]
    dist = calculate_distance(start_pos, end_pos)
    speed = dist / 2.0  # 过去2秒的速度
    
    dx = end_pos[0] - start_pos[0]
    dy = end_pos[1] - start_pos[1]
    dir_x = "East" if dx > 0 else "West"
    dir_y = "North" if dy > 0 else "South"
    if abs(dx) < 1e-2 and abs(dy) < 1e-2:
        direction = "Stationary"
    else:
        direction = f"{dir_x}-{dir_y}"
        
    closest_enemy = None
    min_dist = float('inf')
    for enemy_name, enemy_pos in enemies.items():
        d = calculate_distance(end_pos, enemy_pos)
        if d < min_dist:
            min_dist = d
            closest_enemy = enemy_name
            
    context = f"approaching {closest_enemy} (dist={min_dist:.0f})" if closest_enemy else "patrolling"
    
    return f"Unit moving {direction} at speed {speed:.1f}. Context: {context}. Predicting trajectory based on current inertia and tactical avoidance logic."

def process_single_jsonl(file_path):
    samples = []
    timesteps = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            timesteps.append(data)
            
    unit_trajectories = {}
    for data in timesteps:
        for unit, pos in data.get('friend_pos', {}).items():
            if unit not in unit_trajectories:
                unit_trajectories[unit] = []
            unit_trajectories[unit].append((data['t'], pos))
            
    window_size = 20
    
    for unit, traj in unit_trajectories.items():
        if len(traj) < window_size:
            continue
            
        # 根据单位类型动态分配样本权重 (B:F = 4:1)
        sample_weight = 1.0 if unit.startswith('B') else 0.25
            
        for i in range(len(traj) - window_size + 1):
            window = traj[i:i+window_size]
            history = [pos for t, pos in window[:10]]
            future = [pos for t, pos in window[10:]]
            
            initial_enemies = timesteps[i].get('enemy_pos', {})
            enemy_str = "; ".join([f"{k} at {v}" for k, v in initial_enemies.items()])
            
            history_str = ", ".join([f"[{pos[0]:.1f}, {pos[1]:.1f}]" for pos in history])
            
            instruction = (f"Analyze the intent of {unit} and predict its trajectory for the next 2 seconds. "
                           f"Note: The history represents the past 2s of trajectory (10 points), "
                           f"and the output prediction is also 10 points for the future 2s.")
            
            input_text = (f"Map: 260x160\n"
                          f"Enemies (Initial): {enemy_str}\n"
                          f"History: {history_str}")
            
            thought = generate_thought_process(history, future, initial_enemies)
            output_dict = {
                "thought_process": thought,
                "prediction": future
            }
            
            samples.append({
                "instruction": instruction,
                "input": input_text,
                "output": json.dumps(output_dict),
                "weight": sample_weight  # 注入权重字段
            })
            
    sampled_count = max(1, int(len(samples) * 0.05)) if samples else 0
    return random.sample(samples, sampled_count)

def main():
    input_dir = "/home/zhigao/fly/final/z1120/dataset_v1/raw_traces" # 请替换为实际的文件夹路径
    all_samples = []
    
    jsonl_files = glob.glob(os.path.join(input_dir, "*.jsonl"))
    print(f"Found {len(jsonl_files)} jsonl files. Start processing...")
    
    for idx, file_path in enumerate(jsonl_files):
        if idx > 0 and idx % 100 == 0:
            print(f"Processed {idx}/{len(jsonl_files)} files...")
        file_samples = process_single_jsonl(file_path)
        all_samples.extend(file_samples)
        
    print(f"Total extracted samples after 5% sampling: {len(all_samples)}")
    
    random.shuffle(all_samples)
    
    split_idx = int(len(all_samples) * 0.8)
    train_data = all_samples[:split_idx]
    val_data = all_samples[split_idx:]
    
    with open("/home/zhigao/fly/final/z1120/dataset_v1/finetune_data/train.json", "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
        
    with open("/home/zhigao/fly/final/z1120/dataset_v1/finetune_data/val.json", "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
        
    print(f"Done! Train samples: {len(train_data)}, Validation samples: {len(val_data)}.")

if __name__ == "__main__":
    main()