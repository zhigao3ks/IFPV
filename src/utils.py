# utils.py
import os, json, re, math
from typing import Dict, Any, Tuple
from Qwen import call_qwen_model

# 默认 API 配置
API_KEY = "your_api_key_here"  

# ==================== 文件与数据加载 ====================

def load_prompt(prompt_dir: str, name: str) -> str:
    """加载提示词模板"""
    path = os.path.join(prompt_dir, name)
    if not os.path.exists(path):
        print(f"Warning: Prompt file not found: {path}")
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def load_scenario(path: str) -> Dict[str, Any]:
    """加载 Scenario JSON 文件"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Scenario file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# ==================== LLM 交互辅助 ====================

def to_xml(tag: str, content: str) -> str:
    """XML 标签包装"""
    return f"<{tag}>\n{content}\n</{tag}>"

def robust_json_extract(text: str):
    """从 LLM 输出中提取 JSON"""
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r'\{.*\}', text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    raise ValueError(f"无法从模型输出中提取合法 JSON: {text[:100]}...")

def call_agent(system_prompt: str, user_prompt: str, **kwargs) -> str:
    """统一的 Agent 调用接口"""
    model = kwargs.get("model", "qwen3-max")
    base_url = kwargs.get("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    return call_qwen_model(
        api_key=API_KEY, 
        system_prompt=system_prompt, 
        user_prompt=user_prompt, 
        model=model, 
        base_url=base_url
    )

# ==================== 场景数据提取与计算 ====================

def get_cc_pos(scn: Dict[str, Any]) -> Tuple[float, float]:
    """获取目标 CC-01 坐标 (兼容多种 JSON 结构)"""
    # 1. 尝试从 scenario.enemy.CC-01 读取 
    try:
        pos = scn["scenario"]["enemy"]["CC-01"]["pos"]
        return float(pos[0]), float(pos[1])
    except (KeyError, TypeError):
        pass

    # 2. 尝试从扁平结构读取 (fallback)
    for key in ("units", "objects", "entities"):
        d = scn.get(key, {})
        if isinstance(d, dict) and "CC-01" in d:
            pos = d["CC-01"].get("pos")
            if pos: return float(pos[0]), float(pos[1])
            
    # 3. 默认值
    return 185.0, 105.0

def get_range(scn: Dict[str, Any]) -> float:
    """获取轰炸机导弹射程"""
    try:
        # 从 sim_params 读取 
        return float(scn["sim_params"]["friendly"]["munitions"]["bomber_missile"]["range"])
    except Exception:
        return 60.0

def clamp(x, lo, hi): 
    return max(lo, min(hi, x))

def euclid(ax, ay, bx, by):
    return math.hypot(ax-bx, ay-by)