#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Optional
import os, json, shutil
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.animation import FFMpegWriter, PillowWriter
from matplotlib.patches import Circle, Polygon
from matplotlib.lines import Line2D
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from PIL import Image
# 仅用英文/ASCII 字体，避免中文缺字形
mpl.rcParams["font.sans-serif"] = ["DejaVu Sans"]
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["axes.unicode_minus"] = False

# 绑定系统 ffmpeg
ffmpeg_path = shutil.which("ffmpeg")
if ffmpeg_path:
    mpl.rcParams["animation.ffmpeg_path"] = ffmpeg_path

@dataclass
class VIZCFG:
    scenario_path: str = "scenario.json"
    trace_path: str = "output/sim_trace.jsonl"
    interval_ms: int = 120
    save_as: Optional[str] = "output/out.mp4"
    tail_len: int = 200
    show_events_n: int = 10
    friend_marker_size: int = 80
    ap_marker_size: int = 90
    aat_marker_size: int = 160
    mtr_marker_size: int = 120
    cc_marker_size: int = 220
    show_ranges: bool = True
    show_zones: bool = True

# 射程圈颜色
GROUP_STYLE = {
    "AAT": dict(face=(1.0, 0.2, 0.2, 0.16), edge=(0.8, 0.0, 0.0, 0.32), z=1),
    "MTR": dict(face=(1.0, 0.6, 0.1, 0.12), edge=(0.9, 0.4, 0.0, 0.28), z=1),
    "AP" : dict(face=(0.2, 1.0, 0.4, 0.10), edge=(0.0, 0.8, 0.2, 0.26), z=1),
}
RANGE_DEFAULTS = {"AAT": 40.0, "MTR": 35.0, "AP": 22.0}

# 区域配色：Engagement 更浅；左侧 Support/Staging 蓝色系
ZONE_STYLE = {
    "engagement": dict(face=(1.0, 0.7, 0.7, 0.04), edge=(0.85, 0.3, 0.3, 0.25)),
    "staging":    dict(face=(0.6, 0.8, 1.0, 0.12), edge=(0.25, 0.55, 0.95, 0.40)),
    "support":    dict(face=(0.2, 0.6, 1.0, 0.12), edge=(0.1, 0.4, 0.9, 0.38)),
}

def load_json(path: str) -> Dict[str, Any]:
    if not os.path.exists(path): raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as f: return json.load(f)

def load_trace_jsonl_maybe(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path): return []
    frames = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                try: frames.append(json.loads(s))
                except Exception: pass
    return frames

def get_unit_range(unit: Dict[str, Any], group: str, sim_params: Dict[str, Any]) -> float:
    if "range" in unit:
        try: return float(unit["range"])
        except Exception: pass
    weapon = unit.get("weapon")
    if weapon:
        w = sim_params.get("enemy", {}).get("munitions", {}).get(weapon, {})
        if "range" in w:
            try: return float(w["range"])
            except Exception: pass
    return float(RANGE_DEFAULTS.get(group, 25.0))

def polygon_center(poly: List[List[float]]) -> Tuple[float, float]:
    xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
    return (sum(xs)/max(1,len(xs)), sum(ys)/max(1,len(ys)))

def visualize(cfg: VIZCFG):
    root = load_json(cfg.scenario_path)
    scenario = root.get("scenario", root)
    sim_params = root.get("sim_params", {})
    map_w, map_h = scenario.get("map_size", [100,100])

    frames = load_trace_jsonl_maybe(cfg.trace_path)
    static_mode = (len(frames) == 0)

    enemy = scenario["enemy"]
    aat_units = enemy.get("AAT", {}).get("units", [])
    mtr_units = enemy.get("MTR", {}).get("units", [])
    ap_units  = enemy.get("AP",  {}).get("units", [])
    has_cc = "CC-01" in enemy

    if static_mode:
        friend_ids = [u["id"] for u in scenario.get("friendly", {}).get("units", [])]
        fpos0 = {u["id"]: u.get("pos", [0,0]) for u in scenario.get("friendly", {}).get("units", [])}
        epos0 = {}
        if has_cc: epos0["CC-01"] = enemy["CC-01"]["pos"]
        for u in aat_units: epos0[u["id"]] = u.get("pos", [0,0])
        for u in mtr_units: epos0[u["id"]] = u.get("pos", [0,0])
        for u in ap_units:  epos0[u["id"]] = u.get("pos", [0,0])
        hp0 = {k: float(9999) for k in epos0.keys()}
        frames = [dict(t=0.0, friend_pos=fpos0, enemy_pos=epos0, hp=hp0, events=[])]
    else:
        friend_ids = list(frames[0].get("friend_pos", {}).keys())

    fig, ax = plt.subplots(figsize=(11, 8.5))
    plt.subplots_adjust(right=0.78, bottom=0.08)
    ax.set_xlim(-5, map_w + 5); ax.set_ylim(-5, map_h + 5)
    ax.set_aspect("equal")
    ax.set_title("Battlefield Visualization")
    ax.set_xlabel("X"); ax.set_ylabel("Y")
# --- 添加背景图 ---
    img = Image.open("ocean.png").resize((260, 160))
    img.save("background_ocean.png")
    bg_image_path = "background_ocean.png"
    if os.path.exists(bg_image_path):
        bg_img = plt.imread(bg_image_path)
        ax.imshow(bg_img, extent=[0, map_w, 0, map_h], aspect='equal', alpha=0.6, zorder=0)
    else:
        print(f"[VIZ] 警告：未找到背景图 {bg_image_path}")
    # ---
    # 空域分区
    if cfg.show_zones:
        for z in scenario.get("airspace_zones", []):
            poly = z.get("polygon", [])
            ztype = z.get("type", "staging")
            style = ZONE_STYLE.get(ztype, ZONE_STYLE["staging"])
            patch = Polygon(poly, closed=True, facecolor=style["face"], edgecolor=style["edge"], lw=1.2, zorder=0)
            ax.add_patch(patch)
            cx, cy = polygon_center(poly)
            ax.text(cx, cy, z.get("name", ztype), ha="center", va="center", fontsize=10, color="k", alpha=0.85)

    # 敌军静态点
    for u in aat_units:
        if "pos" in u:
            x, y = u["pos"]; ax.scatter([x], [y], marker="s", s=cfg.aat_marker_size, c="red"); ax.text(x+1, y+1, u["id"], color="red", fontsize=8)
    for u in mtr_units:
        if "pos" in u:
            x, y = u["pos"]; ax.scatter([x], [y], marker="^", s=cfg.mtr_marker_size, c="orange"); ax.text(x+1, y+1, u["id"], color="orange", fontsize=8)
    if has_cc:
        cx, cy = enemy["CC-01"]["pos"]; ax.scatter([cx], [cy], marker="X", s=cfg.cc_marker_size, c="purple"); ax.text(cx+1, cy+1, "CC-01", color="purple", fontsize=9)

    # AP 动态点
    ap_scat = ax.scatter([], [], marker="o", s=cfg.ap_marker_size, c="green", label="AP")

    # 友军点与轨迹
    friend_scat = ax.scatter([], [], s=cfg.friend_marker_size, c="blue", label="Friend")
    friend_trails = {fid: ax.plot([], [], c="blue", linewidth=1, alpha=0.7)[0] for fid in friend_ids}
    trail_hist: Dict[str, List[Tuple[float, float]]] = {fid: [] for fid in friend_ids}

    # 射程圈容器
    range_patches: Dict[str, Circle] = {}
    if cfg.show_ranges:
        for group_name, units in (("AAT", aat_units), ("MTR", mtr_units)):
            style = GROUP_STYLE[group_name]
            for u in units:
                uid = u["id"]; r = get_unit_range(u, group_name, sim_params)
                x, y = u.get("pos", [0, 0])
                circ = Circle((x, y), r, facecolor=style["face"], edgecolor=style["edge"], lw=1.0, zorder=style["z"])
                ax.add_patch(circ); range_patches[uid] = circ

    # 状态栏（上移 + 半透明白底）
    status_text = fig.text(
        0.80, 0.20, "",
        fontsize=10, va="bottom", family="monospace",
        bbox=dict(facecolor="white", alpha=0.70, edgecolor="gray", boxstyle="round,pad=0.3")
    )

    # 图例
    legend_proxy = [
        Line2D([0], [0], marker="o", color="w", label="AAT Range", markerfacecolor=GROUP_STYLE["AAT"]["face"], markersize=12),
        Line2D([0], [0], marker="o", color="w", label="MTR Range", markerfacecolor=GROUP_STYLE["MTR"]["face"], markersize=12),
        Line2D([0], [0], marker="o", color="w", label="AP Range",  markerfacecolor=GROUP_STYLE["AP"]["face"],  markersize=12),
    ]
    ax.legend(handles=legend_proxy, loc="upper left")

    missile_artists: List[Any] = []
    explosion_artists: List[Any] = []
    next_mid = 1

    def update(i):
        nonlocal missile_artists, explosion_artists, next_mid
        snap = frames[i]
        t = snap.get("t", 0.0)
        fpos = snap.get("friend_pos", {})
        epos = snap.get("enemy_pos", {})
        hpmap = snap.get("hp", {})
        events = snap.get("events", [])

        for art in missile_artists + explosion_artists:
            try: art.remove()
            except Exception: pass
        missile_artists = []; explosion_artists = []

        fx, fy = [], []
        for fid in friend_trails.keys():
            p = fpos.get(fid)
            if p:
                fx.append(p[0]); fy.append(p[1])
                trail_hist[fid].append(tuple(p))
                if cfg.tail_len > 0: trail_hist[fid] = trail_hist[fid][-cfg.tail_len:]
        friend_scat.set_offsets(np.c_[fx, fy] if fx else np.empty((0,2)))
        for fid, line in friend_trails.items():
            tr = trail_hist[fid]
            if tr: line.set_data([p[0] for p in tr], [p[1] for p in tr])
            else:  line.set_data([], [])

        ap_ids = [u["id"] for u in ap_units]
        ap_x, ap_y = [], []
        for aid in ap_ids:
            p = epos.get(aid)
            if p: ap_x.append(p[0]); ap_y.append(p[1])
        ap_scat.set_offsets(np.c_[ap_x, ap_y] if ap_x else np.empty((0,2)))

        if cfg.show_ranges:
            for group_name, units in (("AAT", aat_units), ("MTR", mtr_units), ("AP", ap_units)):
                for u in units:
                    uid = u["id"]
                    circ = range_patches.get(uid)
                    if not circ:
                        r = get_unit_range(u, group_name, sim_params)
                        style = GROUP_STYLE[group_name]
                        pos = epos.get(uid, u.get("pos", [0, 0]))
                        circ = Circle(tuple(pos), r, facecolor=style["face"], edgecolor=style["edge"], lw=1.0, zorder=style["z"])
                        ax.add_patch(circ); range_patches[uid] = circ
                    if uid in epos: range_patches[uid].center = tuple(epos[uid])
                    alive = (hpmap.get(uid, 1.0) > 0.0)
                    range_patches[uid].set_visible(alive)

        for ev in events[-cfg.show_events_n:]:
            et = ev.get("type"); tgt = ev.get("target")
            p = epos.get(tgt) or fpos.get(tgt)
            if p and et in ("hit","enemy_hit","destroy","enemy_destroyed_friend"):
                art = ax.scatter([p[0]],[p[1]], marker="*" if "hit" in et else "X",
                                 s=220 if "hit" in et else 260, c="yellow" if "hit" in et else "black",
                                 edgecolors="orange" if "hit" in et else None)
                explosion_artists.append(art)

        lines = [f"t = {t:.1f}s"]
        for ev in events[-cfg.show_events_n:]:
            k = ev.get("type")
            if k == "launch":
                lines.append(f"{ev.get('actor')} launch -> {ev.get('target')} (arr={ev.get('arrive',0):.1f})")
            elif k == "hit":
                lines.append(f"HIT {ev.get('target')} -{int(ev.get('dmg',0))} -> {int(ev.get('hp_left',0))}")
            elif k == "destroy":
                lines.append(f"DESTROY {ev.get('target')}")
            elif k == "enemy_fire":
                lines.append(f"{ev.get('enemy')} fire -> {ev.get('target')} (p={ev.get('p',0):.2f})")
            elif k == "enemy_hit":
                lines.append(f"ENEMY HIT {ev.get('target')} -{int(ev.get('dmg',0))} -> {int(ev.get('hp_left',0))}")
            elif k == "enemy_destroyed_friend":
                lines.append(f"FRIEND LOST {ev.get('target')}")
        status_text.set_text("\n".join(lines))
        return [friend_scat, ap_scat] + list(friend_trails.values()) + list(range_patches.values()) + explosion_artists

    # ——保存逻辑：非交互后端也能导出
    def _save_still(path_png: str):
        update(0); fig.savefig(path_png, dpi=160); print(f"[VIZ] saved still image -> {path_png}")

    def _save_anim(anim_obj, outfile: str, fps: int) -> bool:
        try:
            if outfile.lower().endswith(".mp4"):
                writer = FFMpegWriter(fps=fps, metadata={"artist":"viz"})
                anim_obj.save(outfile, writer=writer, dpi=150); print(f"[VIZ] saved video -> {outfile}"); return True
            elif outfile.lower().endswith(".gif"):
                writer = PillowWriter(fps=fps)
                anim_obj.save(outfile, writer=writer, dpi=150); print(f"[VIZ] saved gif -> {outfile}"); return True
            elif outfile.lower().endswith(".png"): _save_still(outfile); return True
            else: _save_still(outfile + ".png"); return True
        except Exception as e:
            print("[VIZ] save failed:", e); return False

    fps = max(1, int(1000 / max(1, cfg.interval_ms)))

    if len(frames) <= 1:
        if cfg.save_as:
            if cfg.save_as.lower().endswith((".mp4",".gif")):
                repeat_frames = max(2, 2*fps)
                ani_obj = animation.FuncAnimation(fig, lambda j: update(0), frames=repeat_frames,
                                                  interval=cfg.interval_ms, blit=False, repeat=False)
                fig._ani = ani_obj; globals()["_ANI_HOLD"] = ani_obj
                if not _save_anim(ani_obj, cfg.save_as, fps=fps):
                    _save_still(cfg.save_as.rsplit(".",1)[0] + ".png")
            else:
                _save_still(cfg.save_as)
        else:
            update(0)
        return

    ani_obj = animation.FuncAnimation(fig, update, frames=len(frames),
                                      interval=cfg.interval_ms, blit=False, repeat=False)
    fig._ani = ani_obj; globals()["_ANI_HOLD"] = ani_obj

    if cfg.save_as:
        if not _save_anim(ani_obj, cfg.save_as, fps=fps):
            fallback = cfg.save_as.rsplit(".",1)[0] + ".gif"
            try:
                writer = PillowWriter(fps=fps)
                ani_obj.save(fallback, writer=writer, dpi=150)
                print(f"[VIZ] saved gif (fallback) -> {fallback}")
            except Exception as e:
                print("[VIZ] gif fallback failed:", e)
                _save_still(cfg.save_as.rsplit(".",1)[0] + ".png")

if __name__ == "__main__":
    cfg = VIZCFG()
    visualize(cfg)

    ### 这个是真实用的
