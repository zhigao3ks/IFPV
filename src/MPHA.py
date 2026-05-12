import os
import json
import argparse
from typing import Dict, Any

# 引入工具库和验证器
from validators import check_plan
from utils import (
    load_prompt, 
    load_scenario, 
    to_xml, 
    robust_json_extract, 
    call_agent
)
# 引入动态提示词生成器
from prompt_generator import generate_prompts

# 配置 Prompt 文件存放目录
PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "agents")

# =========================================================================
# 1. Pathfinder Agent: 规划 COAs
# =========================================================================
def run_pathfinder(scn_json_str: str, **kwargs) -> Dict[str, Any]:
    print(">>> [1/3] Running Pathfinder...")
    
    # 1. 读取动态生成的 System Prompt (包含当前地图、射程等硬约束)
    sys_p = load_prompt(PROMPTS_DIR, "system_prompt.txt")
    
    # 2. 读取 User Template
    user_tmpl = load_prompt(PROMPTS_DIR, "pathfinder_prompt.txt")
    
    # 3. 填充 Template
    # 模板中包含 {scenario_json} 占位符
    try:
        user_p = user_tmpl.format(scenario_json=scn_json_str)
    except Exception as e:
        print(f"⚠️ Prompt formatting warning: {e}, falling back to concatenation.")
        user_p = user_tmpl + "\n\n" + to_xml("SCENARIO", scn_json_str)
    
    # 4. 调用模型
    raw = call_agent(system_prompt=sys_p, user_prompt=user_p, **kwargs)
    return robust_json_extract(raw)

# =========================================================================
# 2. Analyst Agent: 校验与修补
# =========================================================================
def run_analyst(scn_json_str: str, coas: Dict[str, Any], **kwargs) -> Dict[str, Any]:
    print(">>> [2/3] Running Analyst...")
    
    sys_p = load_prompt(PROMPTS_DIR, "system_prompt.txt")
    user_tmpl = load_prompt(PROMPTS_DIR, "analyst_prompt.txt")
    
    # 将 Pathfinder 的输出转为字符串
    coas_str = json.dumps(coas, ensure_ascii=False)
    
    # 填充 Template ({scenario_json}, {pathfinder_output_json})
    try:
        user_p = user_tmpl.format(
            scenario_json=scn_json_str, 
            pathfinder_output_json=coas_str
        )
    except Exception as e:
        print(f"⚠️ Prompt formatting warning: {e}, falling back to concatenation.")
        user_p = (
            user_tmpl + "\n\n" + 
            to_xml("SCENARIO", scn_json_str) + "\n" + 
            to_xml("COAS", coas_str)
        )
    
    raw = call_agent(system_prompt=sys_p, user_prompt=user_p, **kwargs)
    return robust_json_extract(raw)

# =========================================================================
# 3. Commander Agent: 决策与循环验证
# =========================================================================
def run_commander(scn_json_str: str, analysis: Dict[str, Any], max_retries: int = 3, **kwargs) -> Dict[str, Any]:
    print(">>> [3/3] Running Commander with Validation Loop...")
    
    sys_p = load_prompt(PROMPTS_DIR, "system_prompt.txt")
    user_tmpl = load_prompt(PROMPTS_DIR, "commander_prompt.txt")
    
    scn_data = json.loads(scn_json_str)
    analysis_str = json.dumps(analysis, ensure_ascii=False)

    # 基础 User Prompt (不含 Retry 信息)
    try:
        base_user_p = user_tmpl.format(
            scenario_json=scn_json_str,
            analyst_output_json=analysis_str
        )
    except Exception as e:
        base_user_p = (
            user_tmpl + "\n\n" +
            to_xml("SCENARIO", scn_json_str) + "\n" +
            to_xml("ANALYST_REPORT", analysis_str)
        )

    def _call_commander(prev_plan=None, issues=None, attempt=1):
        # 如果是重试，追加 Repair Context
        current_user_p = base_user_p
        if prev_plan or issues:
            print(f"    -> Retrying (Attempt {attempt})... Issues: {len(issues)}")
            repair_payload = {
                "attempt_idx": attempt, 
                "prev_plan": prev_plan or {}, 
                "validation_issues": issues or []
            }
            repair_xml = to_xml("REPAIR_CONTEXT", json.dumps(repair_payload, ensure_ascii=False, indent=2))
            
            # 将修复指令追加到 prompt 末尾
            current_user_p += "\n" + repair_xml
            current_user_p += "\n<REPAIR_INSTRUCTIONS>系统检测到上述 REPAIR_CONTEXT 中的约束违规。请在生成新计划时强制修复这些问题（特别是射程与弹药限制）。仅输出 JSON。</REPAIR_INSTRUCTIONS>"
        
        return robust_json_extract(call_agent(system_prompt=sys_p, user_prompt=current_user_p, **kwargs))

    # --- 第一次尝试 ---
    plan = _call_commander(attempt=1)
    issues = check_plan(plan, scn_data)
    attempt = 1

    # --- 修正循环 ---
    while issues and attempt < (1 + max_retries):
        attempt += 1
        plan = _call_commander(prev_plan=plan, issues=issues, attempt=attempt)
        issues = check_plan(plan, scn_data)

    # 记录验证结果
    plan["_validation"] = {"ok": len(issues)==0, "issues": issues, "attempts": attempt}
    
    if len(issues) == 0:
        print("    -> Validation Passed! ✅")
    else:
        print(f"    -> Validation Failed after retries. ❌ Issues: {issues}")
        
    return plan

# =========================================================================
# Main Pipeline
# =========================================================================
def main():
    parser = argparse.ArgumentParser(description="Main MAS Orchestrator (Full System)")
    parser.add_argument("--scenario", default="scenario.json", help="Path to scenario file")
    parser.add_argument("--out_plan", default="final_plan.json", help="Path to output plan")
    parser.add_argument("--model", default="qwen3-max", help="Model name")
    args = parser.parse_args()

    # -------------------------------------------------------
    # [Step 0] 动态提示词生成 (Dynamic Prompt Generation)
    # -------------------------------------------------------
    # 每次运行前，根据当前的 scenario.json 刷新 agents/*.txt
    generate_prompts(args.scenario, output_dir=PROMPTS_DIR)
    print("-" * 50)

    # -------------------------------------------------------
    # [Step 1] 加载场景数据
    # -------------------------------------------------------
    scn_data = load_scenario(args.scenario)
    scn_json_str = json.dumps(scn_data, ensure_ascii=False, indent=2)
    
    text = ""
    # -------------------------------------------------------
    # [Step 2] 运行多智能体链 (Pathfinder -> Analyst -> Commander)
    # -------------------------------------------------------
    # 1. Pathfinder 规划
    coas = run_pathfinder(scn_json_str, model=args.model)
    
    text = text+"COAS:\n"+json.dumps(coas,ensure_ascii=False,indent=4)+"\n\n"
        
    # 2. Analyst 评估与修补
    analysis = run_analyst(scn_json_str, coas, model=args.model)

    text = text+"ANALYSIS:\n"+json.dumps(analysis,ensure_ascii=False,indent=4)+"\n\n"

    # 3. Commander 决策与验证
    final_plan = run_commander(scn_json_str, analysis, model=args.model)

    text = text+"PLAN:\n"+json.dumps(final_plan,ensure_ascii=False,indent=4)+"\n\n"

    # -------------------------------------------------------
    # [Step 3] 保存结果
    # -------------------------------------------------------\

    with open("/home/zhigao/fly/final/z1120/output/zhongjianjieguo.txt","w",encoding="utf-8") as file:
        file.write(text)



    with open(args.out_plan, "w", encoding="utf-8") as f:
        json.dump(final_plan, f, ensure_ascii=False, indent=2)
    print(f"Done. Plan saved to {args.out_plan}")

if __name__ == "__main__":
    main()