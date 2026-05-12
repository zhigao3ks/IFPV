###   接入本地微调模型

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sim_engine.py
包含修复：
  (A) 导弹统计：missiles_launched 以“枚数”累计，命中/脱靶逐枚统计。
  (B) 敌方开火统计：summary 增加 enemy_fire_fired / hits / misses。
  (C) 武器读表：优先从 sim_params 读取，兼容 scenario 定义。
  (D) 速度读表：友机速度优先读 sim_params。
  (E) [新增] 敌方巡逻：AP 单位按照 patrol 字段定义的路径循环移动。
"""
import os
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional
import json, math, random
from local_vllm_brain import LocalVLLMRedBrain
# -------------------------
# CONFIG
# -------------------------
@dataclass
class CONFIG:
    scenario_path: str = "/home/zhigao/fly/final/z1120/experiments/KeShiHuaGaiZao/scenario.json"
    plan_path: str = "/home/zhigao/fly/final/z1120/experiments/KeShiHuaGaiZao/test_plan.json"
    out_trace_path: str = "/home/zhigao/fly/final/z1120/experiments/KeShiHuaGaiZao/trace.jsonl"
    out_summary_path: str = "/home/zhigao/fly/final/z1120/experiments/KeShiHuaGaiZao/summary.json"

    time_step: float = 0.2
    max_time: float = 20
    random_seed: Optional[int] = None
    deterministic: bool = False
    deterministic_hit_threshold: float = 0.99

    # 行为参数
    wp_reach_eps: float = 1.5
    enforce_resources: bool = True

    # [NEW] 核心开关
    enable_llm_brain: bool = True   # 是否启用 LLM 大脑
    llm_update_interval: float = 2.0 # LLM 思考间隔
    
    # [新增] 敌方巡逻速度
    enemy_patrol_speed: float = 10.0

    # 命中概率与压制
    distance_shape: float = 0.3    # 命中率随距离衰减的尺度（占射程的比例）
    suppression_duration: float = 4.0
    suppression_pk_mult: float = 0.6     # 被压制时命中率乘子
    suppression_rof_mult: float = 1.6    # 被压制时射速（rof）放大 => 射击间隔更长

# -------------------------
# 读写
# -------------------------
def load_json(p: str) -> Dict[str, Any]:
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(p: str, data: Dict[str, Any]):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# -------------------------
# 工具
# -------------------------
def dist(a: Tuple[float,float], b: Tuple[float,float]) -> float:
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2)**0.5

def step_toward(a: Tuple[float,float], b: Tuple[float,float], step: float) -> Tuple[float,float]:
    d = dist(a,b)
    if d < 1e-9 or step >= d:
        return b
    r = step/d
    return (a[0] + (b[0]-a[0])*r, a[1] + (b[1]-a[1])*r)

def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))

def distance_attenuation(p_base: float, d_launch: float, rng: float, shape: float) -> float:
    """按发射时与目标的距离对命中率做衰减。远处~0.7*p_base，近处趋近 p_base。"""
    if rng <= 1e-9:
        return p_base
    frac = clamp01(d_launch / rng)   # 0..1
    att = 0.7 + 0.3*(1.0 - frac)     # 远处=0.7，近处=1.0
    return p_base * att

# -------------------------
# 索引构建
# -------------------------
def build_enemy_index(scenario: Dict[str, Any]) -> Dict[str, Dict]:
    m = {}
    enemy = scenario["enemy"]
    # CC
    if "CC-01" in enemy:
        cc = enemy["CC-01"]
        m[cc["id"]] = {"id": cc["id"], "pos": tuple(cc["pos"]), "hp": float(cc.get("hp", 1800)), "type": "CC"}
    # 三类面火力
    for grp in ("AAT", "MTR", "AP"):
        for u in enemy.get(grp, {}).get("units", []):
            # 如果有 pos 用 pos，否则用 patrol 第一个点，否则原点
            default_pos = tuple(u.get("patrol", [[0,0]])[0])
            pos = tuple(u["pos"]) if "pos" in u else default_pos
            m[u["id"]] = {"id": u["id"], "pos": pos, "hp": float(u.get("hp", 200)), "type": grp, "spec": u}
    return m

def build_friend_index(scenario: Dict[str, Any]) -> Dict[str, Dict]:
    m = {}
    for u in scenario["friendly"].get("units", []):
        m[u["id"]] = {
            "id": u["id"],
            "pos": tuple(u.get("pos", (0,0))),
            "hp": float(u.get("hp", 200)),
            "speed": float(u.get("speed", 12.0)),  # 将用 sim_params 覆盖
            "type": u.get("type", "轰炸机"),
            "weapon": u.get("weapon", None),
            "missiles": int(u.get("missiles", 0)),
            "gun_rounds": int(u.get("gun_rounds", 0)),
        }
    return m

# -------------------------
# 参数模型
# -------------------------
def friendly_missile_model(sim_params: Dict[str, Any]) -> Dict[str, Any]:
    return sim_params.get("friendly",{}).get("munitions",{}).get("bomber_missile",{})

def friendly_missile_speed(sim_params: Dict[str, Any]) -> float:
    return float(friendly_missile_model(sim_params).get("speed", 30.0))

def friendly_missile_range(sim_params: Dict[str, Any]) -> float:
    return float(friendly_missile_model(sim_params).get("range", 60.0))

def friendly_p_hit_vs(sim_params: Dict[str, Any], tgt_type: str) -> float:
    return float(friendly_missile_model(sim_params).get("p_hit_vs", {}).get(tgt_type, 0.5))

def friendly_damage_vs(sim_params: Dict[str, Any], tgt_type: str) -> float:
    return float(friendly_missile_model(sim_params).get("damage", {}).get(tgt_type, 300.0))

def fighter_gun_model(sim_params: Dict[str, Any]) -> Dict[str, Any]:
    return sim_params.get("friendly",{}).get("munitions",{}).get("fighter_gun",{})

def fighter_gun_range(sim_params: Dict[str, Any]) -> float:
    return float(fighter_gun_model(sim_params).get("range", 22.0))

def fighter_gun_rof(sim_params: Dict[str, Any]) -> float:
    return float(fighter_gun_model(sim_params).get("rof", 6.0))   # 秒/次

def fighter_gun_burst_rounds(sim_params: Dict[str, Any]) -> int:
    return int(fighter_gun_model(sim_params).get("burst_rounds", 50))

def fighter_gun_p_hit_vs(sim_params: Dict[str, Any], tgt_type: str) -> float:
    return float(fighter_gun_model(sim_params).get("p_hit_vs", {}).get(tgt_type, 0.1))

def fighter_gun_damage_vs(sim_params: Dict[str, Any], tgt_type: str) -> float:
    return float(fighter_gun_model(sim_params).get("damage", {}).get(tgt_type, 20))

def enemy_weapon_model(scenario: Dict[str, Any], sim_params: Dict[str, Any], wpn_name: str) -> Dict[str, Any]:
    if not wpn_name: return {}
    m = sim_params.get("enemy",{}).get("munitions",{}).get(wpn_name, None)
    if m: return m
    return scenario.get("enemy",{}).get("munitions",{}).get(wpn_name, {})

def enemy_weapon_of_unit(scenario: Dict[str, Any], sim_params: Dict[str, Any], enemy_unit: Dict[str, Any]) -> Dict[str, Any]:
    wpn_name = enemy_unit.get("weapon", "")
    return enemy_weapon_model(scenario, sim_params, wpn_name)

def friendly_aircraft_speed(sim_params: Dict[str, Any], unit_type: str, default_speed: float) -> float:
    speed_tbl = sim_params.get("friendly",{}).get("speed", {})
    if not speed_tbl:
        speed_tbl = sim_params.get("friendly",{}).get("aircraft_speed", {})
    spd = speed_tbl.get(unit_type, default_speed)
    try:
        return float(spd)
    except Exception:
        return float(default_speed)

# -------------------------
# 主仿真
# -------------------------
def simulate_and_save(cfg: CONFIG,shared_llm_brain=None) -> Dict[str, Any]:
    print(f"🚀 Start Simulation | LLM_Brain: {'[ON]' if cfg.enable_llm_brain else '[OFF]'} | Trace: {cfg.out_trace_path}")

    environment = load_json(cfg.scenario_path)
    scenario = environment["scenario"]
    sim_params = environment["sim_params"]
    
    plan_data = load_json(cfg.plan_path)
    plan = {}
    # 兼容新大模型生成的嵌套格式与旧格式
    if "generated_plan" in plan_data and "step_sequence" in plan_data["generated_plan"]:
        plan["step_sequence"] = plan_data["generated_plan"]["step_sequence"]
        plan["plan_id"] = plan_data.get("plan_id", "unknown")
    elif "step_sequence" in plan_data:
        plan["step_sequence"] = plan_data["step_sequence"]
        plan["plan_id"] = plan_data.get("plan_id", "unknown")
    elif isinstance(plan_data, list):
        plan["step_sequence"] = plan_data
        plan["plan_id"] = "unknown"
    else:
        plan["step_sequence"] = []

    if cfg.random_seed is not None:
        random.seed(cfg.random_seed)

    enemy_idx = build_enemy_index(scenario)
    friend_idx = build_friend_index(scenario)

    # ======= 新增：构建 Enemies (Initial) 静态字符串 =======
    enemy_strs = []
    for eid, einfo in enemy_idx.items():
        # 取一位小数以匹配训练集风格
        x, y = einfo['pos']
        # 兼容整数和长浮点数，完全对齐训练集风格
        x_str = f"{int(x)}" if x == int(x) else f"{x}"
        y_str = f"{int(y)}" if y == int(y) else f"{y}"
        enemy_strs.append(f"{eid} at [{x_str}, {y_str}]")
    initial_enemies_str = "; ".join(enemy_strs)
    # ========================================================

    # 应用速度表
    for fid, finfo in friend_idx.items():
        finfo["speed"] = friendly_aircraft_speed(sim_params, finfo["type"], finfo["speed"])

    # HP
    hp = {**{k:v["hp"] for k,v in enemy_idx.items()},
          **{k:v["hp"] for k,v in friend_idx.items()}}

    # 资源
    team_missiles_cap = int(scenario["friendly"]["totals"]["total_missiles"])
    team_gun_cap = int(scenario["friendly"]["totals"]["total_gun_rounds"])
    team_missiles_used = 0
    team_gun_used = 0

    # 计划步骤
    raw_steps = plan.get("step_sequence", [])
    steps = []
    if raw_steps:
        min_t = min(s.get("timestamp_sec", s.get("t", 0.0)) for s in raw_steps)
        for s in raw_steps:
            ts = s.get("timestamp_sec", s.get("t", 0.0)) - min_t
            ns = dict(s); ns["timestamp_sec"] = float(ts); steps.append(ns)
    steps.sort(key=lambda x: x["timestamp_sec"])

    # 状态容器
    movements: Dict[str, Dict[str, Any]] = {}      
    routes: Dict[str, Dict[str, Any]] = {}         
    in_flight: List[Dict[str, Any]] = []           
    pending_wp_launches: Dict[str, List[Dict[str, Any]]] = {}
    suppressed_until: Dict[str, float] = {}
    last_fire_time_enemy: Dict[str, float] = {eid: -1e9 for eid in enemy_idx}
    last_fire_time_friend: Dict[str, float] = {fid: -1e9 for fid in friend_idx}

    #****** [NEW] 初始化 或 挂载 红方 指挥官 *******
    llm_brain = None
    if cfg.enable_llm_brain:
        if shared_llm_brain is not None:
            # 使用外部传入的全局大脑，并重置其记忆
            llm_brain = shared_llm_brain
            llm_brain.reset_for_new_scenario(tuple(scenario["map_size"]), initial_enemies_str)
        else:
            # 单次运行时的默认初始化逻辑
            print("💡 Loading Fine-tuned LoRA as Defensive Brain...")
            llm_brain = LocalVLLMRedBrain(
                base_model_path="/saved_file2/zhigao/models/fintuned_qwen3/base_model_qwen3-8b/qwen/Qwen3-8B",
                lora_path="/saved_file2/zhigao/models/fintuned_qwen3/sft2/checkpoint-39000", 
                map_size=tuple(scenario["map_size"]),
                initial_enemies_str=initial_enemies_str, 
                update_interval_sec=cfg.llm_update_interval
            )

    # 准备输出文件
    os.makedirs(os.path.dirname(cfg.out_trace_path), exist_ok=True)
    trace_f = open(cfg.out_trace_path, "w", encoding="utf-8")

    # 统计变量
    missiles_launched = 0
    missile_hits = 0
    missile_misses = 0
    friendly_gun_fired = 0
    friendly_gun_hits = 0
    friendly_gun_misses = 0
    enemy_killed = 0
    friend_lost = 0
    enemy_fire_fired = 0
    enemy_fire_hits = 0
    enemy_fire_misses = 0

    # --- 内部函数 ---
    def log_frame(t: float, events: List[Dict[str, Any]],predictions:Dict = None):
        frame = {
            "t": round(t,3),
            "friend_pos": {k: list(v["pos"]) for k,v in friend_idx.items()},
            "enemy_pos": {k: list(v["pos"]) for k,v in enemy_idx.items()},
            "hp": {k: round(v,2) for k,v in hp.items()},
            "events": events,
            "predictions": predictions or {}
        }
        print(json.dumps(frame, ensure_ascii=False), file=trace_f)

    def schedule_wp_launch(actor: str, at_wp: int, count: int, target):
        pending_wp_launches.setdefault(actor, []).append({
            "at_wp": int(at_wp), "count": int(count), "target": target
        })

    def try_launch(now: float, actor: str, count: int, target, events: List[Dict[str, Any]]):
        nonlocal team_missiles_used, missiles_launched
        if hp.get(actor,0.0) <= 0.0:
            events.append({"type":"order_ignored_dead","time":now,"actor":actor,"action":"launch_missile"})
            return
        have_unit = friend_idx[actor].get("missiles",0)
        allow = int(count)
        if cfg.enforce_resources:
            allow = min(allow, have_unit)
            allow = min(allow, max(0, team_missiles_cap - team_missiles_used))
        if allow <= 0:
            events.append({"type":"launch_failed","time":now,"actor":actor,"reason":"ammo_depleted"})
            return

        tgt_pos, tgt_type, tgt_id = None, None, None
        if isinstance(target, str) and target in enemy_idx:
            tgt_pos = enemy_idx[target]["pos"]; tgt_type = enemy_idx[target]["type"]; tgt_id = target
        elif isinstance(target, (list,tuple)) and len(target)==2:
            tgt_pos = (float(target[0]), float(target[1])); tgt_type = "CC"
        else:
            events.append({"type":"launch_failed","time":now,"actor":actor,"reason":"bad_target"})
            return

        src_pos = friend_idx[actor]["pos"]
        rng = friendly_missile_range(sim_params)
        dcur = dist(src_pos, tgt_pos)
        if dcur > rng + 1e-9:
            events.append({"type":"launch_failed","time":now,"actor":actor,"reason":"out_of_range","distance":dcur,"range":rng})
            return

        speed = friendly_missile_speed(sim_params)
        p_base = friendly_p_hit_vs(sim_params, tgt_type)
        dmg = friendly_damage_vs(sim_params, tgt_type)

        missiles_launched += allow
        for _ in range(allow):
            mid = f"MSL-{len(in_flight)+1:04d}"
            in_flight.append({
                "id": mid, "actor": actor,
                "pos": tuple(src_pos), "speed": speed,
                "target_id": tgt_id, "target_static": None if tgt_id else tgt_pos,
                "rng": rng, "p_base": p_base, "dmg": dmg, "d_launch": dcur
            })
        friend_idx[actor]["missiles"] -= allow
        team_missiles_used += allow
        events.append({"type":"launch","time":now,"actor":actor,"count":allow,"target":tgt_id or tgt_pos})

    # --- 仿真开始 ---
    step_cursor = 0
    t = 0.0

    
    # 记录真正的开局 T=0.0 初始状态
    log_frame(0.0, [])
    active_llm_commands = {}

    while t <= cfg.max_time:
        events: List[Dict[str, Any]] = []

        # 1) 执行计划步骤
        while step_cursor < len(steps) and steps[step_cursor]["timestamp_sec"] <= t + 1e-9:
            s = steps[step_cursor]; step_cursor += 1
            actor = s.get("actor"); action = s.get("action")
            if actor not in friend_idx or hp.get(actor,0.0) <= 0.0:
                events.append({"type":"order_ignored_dead","time":t,"actor":actor,"action":action})
                continue
            if action == "move_to":
                target = tuple(s.get("target", friend_idx[actor]["pos"]))
                movements[actor] = {"from": friend_idx[actor]["pos"], "to": target, "start": t, "speed": friend_idx[actor]["speed"]}
                if actor in routes: del routes[actor]
                events.append({"type":"move_set","time":t,"actor":actor,"to":target})
            elif action == "move_path":
                wps = [tuple(x) for x in s.get("waypoints", [])]
                if not wps:
                    events.append({"type":"route_failed","time":t,"actor":actor,"reason":"empty_waypoints"})
                else:
                    routes[actor] = {"wps": wps, "seg_idx": 0, "from": friend_idx[actor]["pos"], "to": wps[0], "seg_start_t": t, "speed": friend_idx[actor]["speed"]}
                    if actor in movements: del movements[actor]
                    events.append({"type":"route_set","time":t,"actor":actor,"waypoints":wps})
            elif action == "launch_missile":
                count = int(s.get("count",1)); target = s.get("target","CC-01")
                at_wp = s.get("at_wp", None)
                if isinstance(at_wp, int):
                    schedule_wp_launch(actor, at_wp, count, target)
                    events.append({"type":"launch_scheduled_wp","time":t,"actor":actor,"at_wp":at_wp,"count":count,"target":target})
                else:
                    try_launch(t, actor, count, target, events)

        # 2) 推进 move_to
        for actor, mv in list(movements.items()):
            if hp.get(actor,0.0) <= 0.0:
                del movements[actor]; continue
            pos = friend_idx[actor]["pos"]
            speed = mv["speed"]
            new_pos = step_toward(pos, mv["to"], speed*cfg.time_step)
            friend_idx[actor]["pos"] = new_pos
            if dist(new_pos, mv["to"]) <= cfg.wp_reach_eps:
                friend_idx[actor]["pos"] = mv["to"]; del movements[actor]

        # 3) 推进 move_path
        for actor, rt in list(routes.items()):
            if hp.get(actor,0.0) <= 0.0:
                events.append({"type":"route_cancelled","time":t,"actor":actor,"reason":"unit_destroyed"})
                del routes[actor]; continue
            wps = rt["wps"]; idx = rt["seg_idx"]; speed = rt["speed"]
            if idx >= len(wps):
                continue
            cur_pos = friend_idx[actor]["pos"]
            target_wp = wps[idx]
            new_pos = step_toward(cur_pos, target_wp, speed*cfg.time_step)
            friend_idx[actor]["pos"] = new_pos
            if dist(new_pos, target_wp) <= cfg.wp_reach_eps:
                friend_idx[actor]["pos"] = target_wp
                rt["seg_idx"] = idx + 1
                events.append({"type":"wp_reached","time":t,"actor":actor,"wp_idx":idx})
                for req in list(pending_wp_launches.get(actor, [])):
                    if req["at_wp"] == idx:
                        try_launch(t, actor, req["count"], req["target"], events)
                        pending_wp_launches[actor].remove(req)
                if rt["seg_idx"] < len(wps):
                    pass
                else:
                    events.append({"type":"route_done","time":t,"actor":actor})


        # -------------------------------------------------------------
        # [Step 3.5] 敌方巡逻逻辑 
        # -------------------------------------------------------------
        current_predictions = {} # 临时存下这一帧的预测结果，用于可视化

        if cfg.enable_llm_brain and llm_brain is not None:
            llm_brain.observe(t, friend_idx)
            new_commands = llm_brain.step(t, enemy_idx, friend_idx)
            if new_commands:
                # 如果大脑在这一帧给出了新指令，更新到持久化字典中
                active_llm_commands.update(new_commands)

        # C. 执行阶段：控制 AP 单位
        for eid, einfo in enemy_idx.items():
            if hp.get(eid, 0.0) <= 0.0: continue
            if einfo.get("type") != "AP": continue

            target_wp = None
            
           # --- 优先级 1: 响应 LLM 指令 (持久化保持) ---
            if eid in active_llm_commands:
                cmd = active_llm_commands[eid]
                
                # 兼容新版字典返回和旧版列表返回
                if isinstance(cmd, dict) and "intercept_point" in cmd:
                    target_wp = tuple(cmd["intercept_point"])
                    current_predictions[eid] = {
                        "target_id": cmd.get("target_id", ""),
                        "trajectory": cmd.get("predicted_trajectory", []),
                        "intercept_point": cmd["intercept_point"]
                    }
                elif isinstance(cmd, (list, tuple)) and len(cmd) >= 2:
                    target_wp = tuple(cmd)
            
            # --- 优先级 2: 原有巡逻逻辑 (Fallback) ---
            else:
                spec = einfo.get("spec", {})
                patrol_path = spec.get("patrol")
                if patrol_path and len(patrol_path) >= 2:
                    if "patrol_idx" not in einfo: einfo["patrol_idx"] = 0
                    cur_idx = einfo["patrol_idx"]
                    next_idx = (cur_idx + 1) % len(patrol_path)
                    patrol_wp = tuple(patrol_path[next_idx])
                    target_wp = patrol_wp
                    
                    if dist(einfo["pos"], patrol_wp) <= cfg.wp_reach_eps:
                        einfo["patrol_idx"] = next_idx
                        target_wp = tuple(patrol_path[(next_idx + 1) % len(patrol_path)])

            # --- 统一执行移动 ---
            if target_wp:
                cur_pos = einfo["pos"]
                spd = cfg.enemy_patrol_speed 
                new_pos = step_toward(cur_pos, target_wp, spd * cfg.time_step)
                einfo["pos"] = new_pos  

        # 4) 导弹飞行/命中
        still = []
        for msl in in_flight:
            if hp.get(msl["actor"],0.0) <= 0.0:
                continue
            if msl["target_id"] and hp.get(msl["target_id"], 0.0) <= 0.0:
                events.append({"type":"missile_spoiled","time":t,"id":msl["id"],"actor":msl["actor"],"reason":"target_destroyed"})
                continue
            tgt_pos = enemy_idx[msl["target_id"]]["pos"] if msl["target_id"] else msl["target_static"]
            cur = msl["pos"]
            step = msl["speed"]*cfg.time_step
            nxt = step_toward(cur, tgt_pos, step)
            msl["pos"] = nxt
            if dist(nxt, tgt_pos) <= 1.0:
                p_eff = distance_attenuation(msl["p_base"], msl["d_launch"], msl["rng"], cfg.distance_shape)
                hit = (p_eff >= cfg.deterministic_hit_threshold) if cfg.deterministic else (random.random() < p_eff)
                if hit:
                    target_id = msl["target_id"] or "CC-01"
                    hp[target_id] = max(0.0, hp[target_id] - msl["dmg"])
                    events.append({"type":"hit","time":t,"id":msl["id"],"actor":msl["actor"],"target":target_id,"dmg":msl["dmg"],"hp_left":hp[target_id]})
                    missile_hits += 1
                    if hp[target_id] <= 0.0:
                        events.append({"type":"enemy_destroyed","time":t,"target":target_id})
                        if target_id != "CC-01":
                            enemy_killed += 1
                else:
                    events.append({"type":"miss","time":t,"id":msl["id"],"actor":msl["actor"],"target":msl["target_id"] or "CC-01"})
                    missile_misses += 1
            else:
                still.append(msl)
        in_flight = still

        # 5) 战斗机机炮
        fg_range = fighter_gun_range(sim_params); fg_rof = fighter_gun_rof(sim_params); fg_burst = fighter_gun_burst_rounds(sim_params)
        priority = {"AP":0,"MTR":1,"AAT":2,"CC":99}
        for fid, finfo in friend_idx.items():
            if hp.get(fid,0.0) <= 0.0: continue
            if finfo.get("weapon") != "fighter_gun": continue
            last_t = last_fire_time_friend.get(fid, -1e9)
            if t < last_t + fg_rof - 1e-9: continue
            if CONFIG.enforce_resources and cfg.enforce_resources:
                if finfo.get("gun_rounds",0) < fg_burst: continue
                if team_gun_used + fg_burst > team_gun_cap: continue
            candidates = []
            for eid, einfo in enemy_idx.items():
                if hp.get(eid,0.0) <= 0.0: continue
                d = dist(finfo["pos"], einfo["pos"])
                if d <= fg_range + 1e-9:
                    candidates.append((priority.get(einfo["type"],99), d, eid))
            if not candidates: continue
            candidates.sort(key=lambda x: (x[0], x[1]))
            _, dsel, target_id = candidates[0]
            last_fire_time_friend[fid] = t
            friend_idx[fid]["gun_rounds"] -= fg_burst
            team_gun_used += fg_burst
            friendly_gun_fired += 1
            p0 = fighter_gun_p_hit_vs(sim_params, enemy_idx[target_id]["type"])
            rng = fg_range
            p_eff = distance_attenuation(p0, dsel, rng, cfg.distance_shape)
            hit = (p_eff >= cfg.deterministic_hit_threshold) if cfg.deterministic else (random.random() < p_eff)
            if hit:
                dmg = fighter_gun_damage_vs(sim_params, enemy_idx[target_id]["type"]) * (fg_burst/50.0)
                hp[target_id] = max(0.0, hp[target_id] - dmg)
                friendly_gun_hits += 1
                events.append({"type":"gun_hit","time":t,"actor":fid,"target":target_id,"dmg":dmg,"hp_left":hp[target_id]})
                if enemy_idx[target_id]["type"] in ("AP","MTR","AAT"):
                    suppressed_until[target_id] = t + cfg.suppression_duration
                    events.append({"type":"suppressed","time":t,"target":target_id,"until":suppressed_until[target_id]})
                if hp[target_id] <= 0.0:
                    events.append({"type":"enemy_destroyed_friend","time":t,"target":target_id})
                    if target_id != "CC-01":
                        enemy_killed += 1
            else:
                friendly_gun_misses += 1
                events.append({"type":"gun_miss","time":t,"actor":fid,"target":target_id})

        # 6) 敌方开火
        for eid, einfo in enemy_idx.items():
            if hp.get(eid,0.0) <= 0.0: continue
            spec = einfo.get("spec", {})
            wpn = enemy_weapon_of_unit(scenario, sim_params, spec)
            if not wpn: continue
            rng = float(spec.get("range", wpn.get("range", 30.0)))
            rof = float(spec.get("rof", wpn.get("rof", 3.0)))
            base_p = float(wpn.get("p_hit", 0.2))
            dmg = float(wpn.get("damage", 30.0))

            rof_mult = 1.0; p_mult = 1.0
            if t < suppressed_until.get(eid, -1.0):
                rof_mult = cfg.suppression_rof_mult
                p_mult = cfg.suppression_pk_mult

            candidates = []
            for fid, finfo in friend_idx.items():
                if hp.get(fid,0.0) <= 0.0: continue
                d = dist(einfo["pos"], finfo["pos"])
                if d <= rng + 1e-9:
                    pri = 0 if finfo["weapon"] != "fighter_gun" else 1
                    candidates.append((pri, d, fid))
            if not candidates: continue
            candidates.sort(key=lambda x: (x[0], x[1]))
            _, dsel, target_id = candidates[0]

            last_t = last_fire_time_enemy.get(eid, -1e9)
            if t < last_t + rof*rof_mult - 1e-9: continue
            last_fire_time_enemy[eid] = t

            p_eff = distance_attenuation(base_p, dsel, rng, cfg.distance_shape) * p_mult
            enemy_fire_fired += 1
            hit = (p_eff >= cfg.deterministic_hit_threshold) if cfg.deterministic else (random.random() < p_eff)
            if hit:
                enemy_fire_hits += 1
                hp[target_id] = max(0.0, hp[target_id] - dmg)
                events.append({"type":"enemy_hit","time":t,"enemy":eid,"target":target_id,"dmg":dmg,"hp_left":hp[target_id]})
                if hp[target_id] <= 0.0:
                    friend_lost += 1
                    events.append({"type":"friend_destroyed","time":t,"actor":target_id})
                    if target_id in movements: del movements[target_id]
                    if target_id in routes: del routes[target_id]
            else:
                enemy_fire_misses += 1
                events.append({"type":"enemy_miss","time":t,"enemy":eid,"target":target_id})

        # 7) 记录
        log_frame(t + cfg.time_step, events, current_predictions)

        # 8) 终止条件
        if hp.get("CC-01", 1.0) <= 0.0:
            break

        # 友军全灭且无在途导弹时，也可提前结束，节省空跑时间（可选）
        if all(hp.get(fid, 0) <= 0 for fid in friend_idx) and not in_flight:
            break

        t += cfg.time_step

    trace_f.close()

    summary = {
        "plan_id": plan.get("plan_id","final_plan"),
        "end_time": round(t,3),
        "cc_destroyed": hp.get("CC-01", 1.0) <= 0.0,
        "cc_destroy_time": round(t,3) if hp.get("CC-01", 1.0) <= 0.0 else None,
        "missiles_launched": int(missiles_launched),
        "missile_hits": int(missile_hits),
        "missile_misses": int(missile_misses),
        "enemy_killed": int(enemy_killed),
        "friend_lost": int(friend_lost),
        "friendly_gun_fired": int(friendly_gun_fired),
        "friendly_gun_hits": int(friendly_gun_hits),
        "friendly_gun_misses": int(friendly_gun_misses),
        "enemy_fire_fired": int(enemy_fire_fired),
        "enemy_fire_hits": int(enemy_fire_hits),
        "enemy_fire_misses": int(enemy_fire_misses),
    }
    save_json(cfg.out_summary_path, summary)
    return summary

if __name__ == "__main__":
    # 开关：是否进行对比测试 (True: 跑两遍; False: 只跑一遍)
    COMPARISON_MODE = False 
    
    # 如果 COMPARISON_MODE = False，则读取这个开关决定跑哪个
    SINGLE_RUN_USE_LLM = False

    def run_baseline():
        """不带 LLM 的基线仿真"""
        cfg = CONFIG()
        simulate_and_save(cfg)

    def run_llm_enhanced():
        """带 LLM 的增强仿真"""
        cfg = CONFIG()
        simulate_and_save(cfg)

    # 执行逻辑
    if COMPARISON_MODE:
        print("📊 [Mode] Comparison Mode Activated: Running Baseline vs LLM...")
        print("-" * 50)
        run_baseline()
        print("-" * 50)
        run_llm_enhanced()
        print("-" * 50)
        print("🎉 All simulations completed. Check output/ folder for comparison.")
    else:
        print(f"▶️ [Mode] Single Run Mode: LLM={'ON' if SINGLE_RUN_USE_LLM else 'OFF'}")
        if SINGLE_RUN_USE_LLM:
            run_llm_enhanced()
        else:
            run_baseline()
