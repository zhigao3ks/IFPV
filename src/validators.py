
import math, json
from typing import Dict, Any, List, Tuple

def dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2) ** 0.5

def load_scenario(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def cc_pos(scn: Dict[str, Any]) -> Tuple[float, float]:
    return tuple(scn["scenario"]["enemy"]["CC-01"]["pos"])

def map_bounds(scn: Dict[str, Any]) -> Tuple[int, int]:
    return tuple(scn["scenario"]["map_size"])

def missile_range(scn: Dict[str, Any]) -> float:
    return float(scn["sim_params"]["friendly"]["munitions"]["bomber_missile"]["range"])

def validate_waypoints_in_bounds(waypoints: List[List[float]], bounds: Tuple[int,int]) -> List[str]:
    w, h = bounds
    issues = []
    for i,(x,y) in enumerate(waypoints):
        if not (0 <= x <= w and 0 <= y <= h):
            issues.append(f"waypoint[{i}] 越界({x},{y}) 不在 [0,0]-[{w},{h}]")
    return issues

def validate_at_wp_distance(waypoints: List[List[float]], at_wp: int, target_xy: Tuple[float,float], msl_range: float) -> str:
    if at_wp < 0 or at_wp >= len(waypoints):
        return f"at_wp={at_wp} 非法，waypoints 长度={len(waypoints)}"
    d = dist(tuple(waypoints[at_wp]), target_xy)
    if d > msl_range:
        return f"发射点超距 d={d:.1f} > range={msl_range}"
    return ""

def budget_ok(plan: Dict[str, Any], scn: Dict[str, Any]) -> bool:
    team_cap = int(scn["scenario"]["friendly"]["totals"]["total_missiles"])
    per_plane = {u["id"]: u.get("missiles", 0) for u in scn["scenario"]["friendly"]["units"]}
    used_team = 0
    used_per = {k: 0 for k in per_plane.keys()}
    for step in plan.get("step_sequence", []):
        if step.get("action") != "launch_missile": 
            continue
        actor = step["actor"]
        cnt = int(step.get("count", 1))
        used_team += cnt
        used_per[actor] = used_per.get(actor, 0) + cnt
        if used_per[actor] > per_plane.get(actor, 0): 
            return False
    return used_team <= team_cap

def check_plan(plan: Dict[str, Any], scn: Dict[str, Any]) -> List[str]:
    issues = []
    target_xy = cc_pos(scn)
    msl_range = missile_range(scn)
    bounds = map_bounds(scn)

    friend_ids = {u["id"] for u in scn["scenario"]["friendly"]["units"]}
    for i,step in enumerate(plan.get("step_sequence", [])):
        a = step.get("actor")
        act = step.get("action")
        if a not in friend_ids:
            issues.append(f"step#{i} actor={a} 不存在")
            continue
        if act == "move_path":
            wps = step.get("waypoints", [])
            issues += [f"step#{i} {m}" for m in validate_waypoints_in_bounds(wps, bounds)]
        if act == "launch_missile":
            at_wp = step.get("at_wp")
            if isinstance(at_wp, int):
                wps = None
                for j in range(i, -1, -1):
                    s2 = plan["step_sequence"][j]
                    if s2.get("actor")==a and s2.get("action")=="move_path":
                        wps = s2.get("waypoints", [])
                        break
                if wps:
                    msg = validate_at_wp_distance(wps, at_wp, target_xy, msl_range)
                    if msg: issues.append(f"step#{i} {msg}")

    if not budget_ok(plan, scn):
        issues.append("导弹弹药超限（单机或全队）")
    return issues
