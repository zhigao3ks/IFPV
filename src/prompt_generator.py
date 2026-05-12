import os
import json
from typing import Dict, Any
from utils import load_scenario, get_cc_pos, get_range

# ==========================
# 0. 辅助函数：提取单位列表
# ==========================
def get_bomber_list_str(scn: Dict[str, Any]) -> str:
    """
    从 Scenario 中动态提取所有轰炸机的 ID，并拼接成字符串。
    例如："B-1, B-2, B-3, B-4, B-5"
    """
    units = scn.get("scenario", {}).get("friendly", {}).get("units", [])
    # 筛选逻辑：Type为轰炸机 或 ID以B-开头
    bombers = [u["id"] for u in units if u.get("type") == "轰炸机" or u["id"].startswith("B-")]
    
    if not bombers:
        return "B-1, B-2, B-3" # Fallback
    return ", ".join(bombers)

# ==========================
# 1. 定义模板 (Templates)
# ==========================

# 注意：
# 1. 凡是 f-string (f"...")：
#    - 注入变量（如 range_val）用单花括号 {range_val}
#    - 保留给 main_system 的占位符（如 {scenario_json}）用双花括号 {{scenario_json}}
#    - JSON 示例（不需要替换的死格式）用四花括号 {{{{ "key": "val" }}}} -> 生成文件中是 {{...}} -> format后是 {...}

def get_system_prompt_template(map_w, map_h, range_val, tx, ty):
    return f"""你是一个多智能体空战仿真系统中的核心模块。请严格遵守以下基础环境与物理规则：

【环境参数】
1. 地图范围：{map_w} (宽) x {map_h} (高)。坐标系原点 (0,0) 在左下角。
2. 敌我识别：
   - 友方：轰炸机 (列表见具体任务)，战斗机 (F-1..F-n)。
   - 敌方：目标 CC-01 (当前坐标 {tx}, {ty})；威胁单位 AAT/MTR/AP。
3. 武器规则 (轰炸机)：
   - 武器：远程空对地导弹。
   - 射程 (Range)：{range_val} (单位与地图坐标一致)。
   - 发射机制 `launch_missile`：支持 `at_wp` (航路点下标预约)。
   - 命中率：随距离衰减。发射点离目标越近，命中率越高。

【核心约束 (Hard Constraints)】
1. 距离公式：对于目标 T({tx},{ty}) 和发射点 P(px,py)，距离 d = sqrt(({tx}-px)^2 + ({ty}-py)^2)。
2. **绝对红线**：发射瞬间 d 必须 ≤ {range_val}。为保证容错，建议规划在 d ≤ {range_val - 5.0}。
3. 动作时序：预约发射 (`at_wp`) 必须在到达该点之前下达命令（通常在 t=0 时刻统一下达）。
4. 输出格式：严格输出纯净的 JSON 字符串，不要包含 Markdown 代码块标记或其他闲聊文本。
"""

def get_pathfinder_prompt_template(range_val, safe_dist, bomber_list_str):
    # 修复：JSON 示例使用四重花括号 {{{{ ... }}}}
    # 动态注入：{bomber_list_str}
    return f"""【角色任务】
你是 Pathfinder（路径规划专家）。你的任务是为 **{bomber_list_str}** 各生成 2-3 条不同战术走廊（COA）的飞行路线。

【输入数据】
<SCENARIO>
{{scenario_json}}
</SCENARIO>

【思维步骤】
1. **读取态势**：解析 CC-01 坐标 (tx,ty) 和导弹射程 Range ({range_val})。识别敌方 AAT/MTR 的高威胁圆区。
2. **规划走廊**：
   - 北线 (North) / 中线 (Center) / 南线 (South)。
   - *要求*：路径尽量避开 AAT/MTR 的核心重叠区，或选择在其边缘穿过。
3. **生成航路点 (Waypoints)**：
   - 起点在西侧。
   - 必须延伸到距 CC-01 至少 {safe_dist} 单位的范围内（进入射程）。
   - *自检*：确保所有点都在地图边界内。
4. **设定发射建议 (Launches)**：
   - 遍历你生成的 waypoints，计算每个点 P_k 到 CC-01 的距离 d_k。
   - 筛选出 d_k ≤ {range_val - 2.0} 的点作为候选发射点 (at_wp)。

【输出格式】
请输出如下 JSON 结构（仅示例）：
{{{{
  "coas": [
    {{{{
      "name": "B1-NORTH-A",
      "bomber": "B-1",
      "waypoints": [[10,50], [100,80], [150,90]], 
      "launches": [
        {{{{ "target": "CC-01", "at_wp": 2, "count": 4 }}}} 
      ],
      "notes": "北线迂回，在 wp2 处发射。"
    }}}},
    {{{{
      "name": "B2-CENTER-A", 
      "..." : "..."
    }}}}
  ]
}}}}
"""

def get_analyst_prompt_template(range_val, safe_dist):
    # 修复：JSON 示例使用四重花括号 {{{{ ... }}}}
    return f"""【角色任务】
你是 Analyst（战术分析与安全官）。你的核心职责是**校验** Pathfinder 的方案，并进行**强制修补**。

【输入数据】
<SCENARIO>
{{scenario_json}}
</SCENARIO>
<COAS>
{{pathfinder_output_json}}
</COAS>

【校验与修补规则】
对每条 COA 执行以下检查逻辑：
1. **获取目标**：CC-01 坐标 (tx, ty)，射程 R_max = {range_val}。
2. **逐点测距**：对于 `launches` 中指定的 `at_wp = k`，计算距离 d。
3. **强制修补 (Critical)**：
   - **情况 A (d ≤ {safe_dist})**：安全。标记 `ok=true`。
   - **情况 B ({safe_dist} < d ≤ {range_val})**：边缘。标记 `risk="high"`，建议保留。
   - **情况 C (d > {range_val})**：**违规！必须修复！**
     - *修复方案*：保持航路方向不变，将该航路点 W_k 沿着向目标 CC-01 的连线移动，直到 d = {safe_dist}。
     - 在输出的 `waypoints_patch` 字段中提供这一整套修正后的航路点。

【输出格式】
{{{{
  "reviews": [
    {{{{
      "name": "B1-NORTH-A",
      "bomber": "B-1",
      "is_valid": true,
      "metrics": {{{{ "min_dist_to_target": 52.3, "threat_level": "medium" }}}},
      "correction": {{{{
        "needed": true,
        "reason": "原 wp[3] 距离 {range_val + 2.0} 超出射程",
        "waypoints_patch": [[10,50], [100,80], [150,90]] 
      }}}},
      "launch_recommendation": {{{{ "at_wp": 2, "count": 4 }}}},
      "escort_request": "建议战斗机在 (140, 90) 压制 MTR-2"
    }}}}
  ]
}}}}
"""

def get_commander_prompt_template():
    # 注意：这不是 f-string。
    # 占位符（如 {scenario_json}）用单花括号。
    # JSON 示例用双花括号 {{ ... }} -> 生成文件中是 {{...}} -> format后是 {...}
    return """【角色任务】
你是 Commander（总指挥官）。根据 Analyst 的评估报告，制定最终行动计划 `final_plan.json`。

【输入数据】
<SCENARIO>
{scenario_json}
</SCENARIO>
<ANALYST_REPORT>
{analyst_output_json}
</ANALYST_REPORT>

【决策逻辑】
1. **轰炸机指派**：
   - 优先选择 Analyst 标记 `is_valid=true` 且 `threat_level` 较低的路线。
   - **必须使用** Analyst 提供的 `waypoints_patch` (若存在) 替代原计划。
   - 使用推荐的 `launch_recommendation`。
2. **战斗机指派**：
   - 响应 Analyst 的 `escort_request`。
   - 若无建议，则前出至目标附近构建防线。
3. **自检**：单机导弹数 ≤ 4，全队 ≤ 12 (或 Scenario 定义的 totals)。

【输出格式】
{{
  "plan_id": "final_mission_v1",
  "summary": "摘要...",
  "step_sequence": [
    {{
      "timestamp_sec": 0.0,
      "actor": "B-1",
      "action": "move_path",
      "waypoints": [[...], [...], [...]] 
    }},
    {{
      "timestamp_sec": 0.0,
      "actor": "B-1",
      "action": "launch_missile",
      "target": "CC-01",
      "count": 4,
      "at_wp": 2
    }},
    {{
      "timestamp_sec": 0.0,
      "actor": "F-1",
      "action": "move_to",
      "target": [155, 115]
    }}
  ]
}}
"""

# ==========================
# 2. 生成逻辑
# ==========================

def generate_prompts(scenario_path: str, output_dir: str = "agents"):
    print(f"🔄 Generating dynamic prompts from: {scenario_path}")
    
    if not os.path.exists(scenario_path):
        print(f"❌ Scenario not found: {scenario_path}")
        return

    scn = load_scenario(scenario_path)
    
    # 提取参数
    tx, ty = get_cc_pos(scn)
    rng = get_range(scn)
    map_size = scn.get("scenario", {}).get("map_size", [260, 160])
    map_w, map_h = map_size[0], map_size[1]
    safe_dist = rng - 5.0 
    
    # 动态提取轰炸机列表
    bomber_list_str = get_bomber_list_str(scn)

    print(f"   - Context: Map={map_w}x{map_h}, Target=({tx},{ty}), Range={rng}")
    print(f"   - Bombers: {bomber_list_str}")

    # 生成内容
    system_content = get_system_prompt_template(map_w, map_h, rng, tx, ty)
    
    # 传入 bomber_list_str
    pf_content = get_pathfinder_prompt_template(rng, safe_dist, bomber_list_str)
    
    an_content = get_analyst_prompt_template(rng, safe_dist)
    cm_content = get_commander_prompt_template()

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    files = {
        "system_prompt.txt": system_content,
        "pathfinder_prompt.txt": pf_content,
        "analyst_prompt.txt": an_content,
        "commander_prompt.txt": cm_content
    }

    for filename, content in files.items():
        path = os.path.join(output_dir, filename)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"   ✅ Updated: {path}")

if __name__ == "__main__":
    # 默认测试
    generate_prompts("scenario.json")