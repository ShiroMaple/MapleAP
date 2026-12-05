"""
MSAP Full Autonomous Patrol, Dynamic Hunting & Safety Closed-Loop Diagnostic Tool.
Connects:
- ScreenCapturer (Maplestory_Classic.exe, 1366x768)
- MinimapTracker (Minimap yellow diamond tracking)
- HealthBarReader (HP/MP bar monitor)
- OnnxYoloDetector (Real-time mob detection & dynamic hunting hook)
- Routine Navigation (Platform patrol) + Beginner CommandBook (Attack / Loot)
- Live HUD OpenCV Monitor with PiP Minimap
"""

from __future__ import annotations
import argparse
import ctypes
import logging
import math
import os
import sys
import threading
import time
from typing import List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_CACHE: dict[int, ImageFont.FreeTypeFont] = {}

def get_font(font_size: int) -> ImageFont.FreeTypeFont:
    global _FONT_CACHE
    if font_size not in _FONT_CACHE:
        font_path = "C:/Windows/Fonts/msyh.ttc"
        if not os.path.exists(font_path):
            font_path = "C:/Windows/Fonts/simhei.ttf"
        try:
            _FONT_CACHE[font_size] = ImageFont.truetype(font_path, font_size)
        except Exception:
            _FONT_CACHE[font_size] = ImageFont.load_default()
    return _FONT_CACHE[font_size]

# Ensure project root in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.capture.windows import WindowsCapturer
from src.combat.loader import CommandBookLoader
from src.core.config import config
from src.core.context import context, DetectionBox
from src.input.humanizer import Humanizer
from src.input.windows import WindowsDirectInput
from src.navigation.routine import Routine
from src.safety.focus_guard import FocusGuard
from src.vision.detector import OnnxYoloDetector
from src.vision.health import HealthBarReader
from src.vision.minimap import MinimapTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("MSAP.Test.HuntingLoop")

g_running = True
g_current_action = "初始化..."
g_fps = 0.0
g_frame_lock = threading.Lock()
g_latest_frame: Optional[np.ndarray] = None
g_latest_mobs: List[DetectionBox] = []
g_player_pos: Optional[Tuple[float, float]] = None
g_hp: float = 100.0
g_mp: float = 100.0


def activate_window(hwnd: int) -> bool:
    """Ensure target game window has foreground input focus."""
    if not hwnd or not ctypes.windll.user32.IsWindow(hwnd):
        return False
    user32 = ctypes.windll.user32
    try:
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, 9)
        cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
        target_tid = user32.GetWindowThreadProcessId(hwnd, None)
        if cur_tid != target_tid:
            user32.AttachThreadInput(cur_tid, target_tid, True)
            user32.SetForegroundWindow(hwnd)
            user32.SetFocus(hwnd)
            user32.AttachThreadInput(cur_tid, target_tid, False)
        else:
            user32.SetForegroundWindow(hwnd)
            user32.SetFocus(hwnd)
        return True
    except Exception as e:
        logger.debug(f"Focus error: {e}")
        return False


def vision_worker(capturer: WindowsCapturer, hwnd: int) -> None:
    """Continuous high-speed capture and perception pipeline."""
    global g_running, g_latest_frame, g_latest_mobs, g_player_pos, g_hp, g_mp, g_fps
    import mss

    rect = capturer.get_window_rect(hwnd)
    if not rect:
        logger.error("Could not obtain window client rect.")
        g_running = False
        return

    tracker = MinimapTracker()
    health_reader = HealthBarReader()
    detector = OnnxYoloDetector()

    frame_count = 0
    start_t = time.time()

    with mss.MSS() as sct:
        while g_running:
            loop_start = time.perf_counter()
            cur_rect = capturer.get_window_rect(hwnd)
            if cur_rect:
                rect = cur_rect

            try:
                screenshot = sct.grab(rect)
                frame = np.array(screenshot, dtype=np.uint8)
                bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

                # 1. Track Minimap Player Position
                pos, _ = tracker.update(bgr)

                # 2. Track Health Bars
                hp_val, mp_val, _ = health_reader.analyze(bgr)

                # 3. Detect Monsters (every 2 frames to save CPU)
                if frame_count % 2 == 0:
                    mobs = detector.detect(bgr)
                else:
                    mobs = g_latest_mobs

                with g_frame_lock:
                    g_latest_frame = bgr
                    g_player_pos = pos
                    g_hp = hp_val
                    g_mp = mp_val
                    g_latest_mobs = mobs

                frame_count += 1
                elapsed = time.time() - start_t
                if elapsed >= 1.0:
                    g_fps = frame_count / elapsed
                    frame_count = 0
                    start_t = time.time()

            except Exception as e:
                logger.error(f"Vision error: {e}")
                time.sleep(0.05)

            sleep_dur = 0.033 - (time.perf_counter() - loop_start)
            if sleep_dur > 0:
                time.sleep(sleep_dur)


def patrol_and_combat_worker(
    input_ctrl: WindowsDirectInput,
    hwnd: int,
    routine: Routine,
    cb: any,
    guard: FocusGuard,
    job_mode: str = "melee",
    attack_range: float = 75.0,
) -> None:
    """Autonomous navigation loop with dynamic hunting and health protection."""
    global g_running, g_current_action

    time.sleep(1.0)
    # Countdown 3s
    for sec in range(3, 0, -1):
        if not g_running or guard.is_terminated():
            return
        g_current_action = f"准备就绪 (倒计时 {sec} 秒，置顶游戏中...)"
        activate_window(hwnd)
        time.sleep(1.0)

    activate_window(hwnd)
    logger.info(f">>> 启动全自主巡航与动态打怪闭环 [模式: {job_mode}, 攻击射程: {attack_range:.0f}px] <<<")

    patrol_points = [38.0, 55.0]  # Left and right boundary X on minimap
    target_idx = 0
    last_px: Optional[float] = None
    stuck_ticks = 0

    while g_running and not guard.is_terminated():
        # Check if paused (either by user pressing F9 or by losing foreground focus)
        if guard.is_paused():
            input_ctrl.release_all()
            g_current_action = guard.get_status_text()
            time.sleep(0.1)
            continue

        activate_window(hwnd)

        # 1. Safety Check: Emergency HP Drink
        with g_frame_lock:
            cur_hp = g_hp
            cur_mobs = list(g_latest_mobs)
            cur_pos = g_player_pos

        if cur_hp < 70.0:
            input_ctrl.release_all()
            g_current_action = f"【安全守护】HP告急 ({cur_hp:.0f}%) -> 紧急补药 (PageDown)!"
            logger.warning(g_current_action)
            input_ctrl.press("page down", down_time=0.06)
            time.sleep(0.5)
            continue

        # 2. Dynamic Hunting Hook: Check if nearby mob detected
        screen_center_x = 683
        screen_center_y = 384
        valid_mobs = []

        for mob in cur_mobs:
            if mob.class_name == "mob" and mob.confidence >= 0.40:
                dx = mob.center[0] - screen_center_x
                dy = mob.center[1] - screen_center_y
                # If mob is on same vertical elevation (+/- 90px) and within radar reach (+/- 450px)
                if abs(dy) < 90 and abs(dx) < 450:
                    valid_mobs.append((mob, dx, dy))

        if valid_mobs:
            # Target the horizontally closest mob
            valid_mobs.sort(key=lambda x: abs(x[1]))
            mob_box, dx, dy = valid_mobs[0]
            attack_dir = "right" if dx > 0 else "left"
            opp_dir = "left" if dx > 0 else "right"

            # Check if within effective attack range
            if abs(dx) > attack_range:
                # Approach target: move closer
                g_current_action = f"【索敌逼近】目标 dx={dx:+.0f}px (超出射程 {attack_range:.0f}px) -> 向 {attack_dir} 走位"
                input_ctrl.key_up(opp_dir)
                input_ctrl.key_down(attack_dir)
                time.sleep(0.12)
                continue

            # Check if ranged class is too close (under min range, e.g. 50px)
            if job_mode == "ranged" and abs(dx) < 50.0:
                input_ctrl.release_all()
                g_current_action = f"【远程拉扯】目标贴脸 (dx={dx:+.0f}px < 50px) -> 反向拉开身位"
                logger.info(g_current_action)
                input_ctrl.press(opp_dir, down_time=0.08)
                time.sleep(0.12)
                continue

            # Within effective attack range: Execute attack combo!
            input_ctrl.release_all()
            g_current_action = f"【有效打击】进入射程 (dx={dx:+.0f}px <= {attack_range:.0f}px) -> 连招输出!"
            logger.info(g_current_action)

            # Turn towards monster
            input_ctrl.press(attack_dir, down_time=0.05)
            time.sleep(0.06)

            # Swing weapon / cast skill
            cb.execute("attack")
            time.sleep(0.32)
            cb.execute("attack")
            time.sleep(0.35)

            # Loot dropped items
            cb.execute("loot")
            time.sleep(0.15)
            continue

        # 3. Waypoint Navigation
        target_x = patrol_points[target_idx]
        if cur_pos is not None:
            px, py = cur_pos
            diff = target_x - px

            # Stuck/wall detection: if character hasn't moved horizontally
            if last_px is not None and abs(px - last_px) < 0.4:
                stuck_ticks += 1
            else:
                stuck_ticks = 0
            last_px = px

            # Reached waypoint or hit wall/corner (> 4 ticks ≈ 0.8s)
            if abs(diff) <= 3.0 or stuck_ticks >= 4:
                input_ctrl.release_all()
                if stuck_ticks >= 4:
                    g_current_action = f"【抵达边界/墙角】无法靠近 X={target_x:.1f}，原地转向"
                    logger.info(g_current_action)
                else:
                    g_current_action = f"【到达路点】达到 X={target_x:.1f}，挥刀清理并转向"
                    logger.info(g_current_action)

                cb.execute("attack")
                time.sleep(0.3)
                cb.execute("loot")
                time.sleep(0.2)
                target_idx = (target_idx + 1) % len(patrol_points)
                stuck_ticks = 0
                time.sleep(0.3)
                continue

            move_key = "right" if diff > 0 else "left"
            opp_key = "left" if diff > 0 else "right"
            g_current_action = f"【巡航走位】目标 X={target_x:.1f} (当前={px:.1f}) -> 向 {move_key} 移动"
            input_ctrl.key_up(opp_key)
            input_ctrl.key_down(move_key)
            time.sleep(0.2)
        else:
            # Fallback blind patrol if minimap dot momentarily masked
            move_key = "right" if target_idx == 1 else "left"
            opp_key = "left" if target_idx == 1 else "right"
            g_current_action = f"【盲巡航】向 {move_key} 匀速巡航"
            input_ctrl.key_up(opp_key)
            input_ctrl.key_down(move_key)
            time.sleep(0.6)
            input_ctrl.key_up(move_key)
            target_idx = (target_idx + 1) % len(patrol_points)
            time.sleep(0.3)

    input_ctrl.release_all()


def draw_live_hud(
    frame: np.ndarray,
    action_text: str,
    fps: float,
    player_pos: Optional[Tuple[float, float]],
    hp: float,
    mp: float,
    mobs: List[DetectionBox],
    guard: Optional[FocusGuard] = None,
    job_mode: str = "melee",
    attack_range: float = 75.0,
) -> np.ndarray:
    """Render rich monitor view with HUD, bounding boxes, and safety pause banners."""
    h, w = frame.shape[:2]
    disp_w = 1024
    disp_h = int(h * (disp_w / w))
    img = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
    scale = disp_w / w

    # Draw detected mobs
    for m in mobs:
        if m.class_name == "mob":
            color = (0, 255, 0)
        elif m.class_name == "npc":
            color = (255, 200, 0)
        else:
            color = (0, 200, 255)

        x1, y1, x2, y2 = [int(v * scale) for v in m.bbox]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{m.class_name} {m.confidence:.2f}"
        cv2.putText(img, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    # Top overlay banner
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (disp_w, 65), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.8, img, 0.2, 0, img)

    # Prominent Safety Pause Banner background (if paused or terminated)
    show_banner = False
    banner_msg = ""
    banner_color = (0, 255, 0)
    y1, y2 = 70, 118
    if guard is not None:
        show_banner, banner_msg, banner_color = guard.get_banner_info()
        if show_banner:
            banner_bg = img.copy()
            cv2.rectangle(banner_bg, (0, y1), (disp_w, y2), (12, 12, 18), -1)
            cv2.addWeighted(banner_bg, 0.88, img, 0.12, 0, img)
            cv2.rectangle(img, (0, y1), (disp_w, y2), banner_color, 3)

    # Render all HUD text cleanly via PIL with native Chinese font support
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    # 1. Header Title & Stats
    pos_str = f"({player_pos[0]:.1f}, {player_pos[1]:.1f})" if player_pos else "寻找中"
    mode_text = f"[{'近战贴身' if job_mode == 'melee' else '远程拉扯'} 射程:{attack_range:.0f}px]"
    draw.text((12, 10), f"🍁 MSAP 巡航打怪监视器 {mode_text}", font=get_font(16), fill=(0, 220, 255))
    stats_text = f"FPS: {fps:4.1f} | HP: {hp:3.0f}% | MP: {mp:3.0f}% | 坐标: {pos_str}"
    draw.text((disp_w - 460, 12), stats_text, font=get_font(14), fill=(0, 255, 128))

    # 2. Action Status
    act_color = (255, 255, 255)
    if "猎杀" in action_text:
        act_color = (0, 140, 255)
    elif "安全" in action_text:
        act_color = (0, 50, 255)
    elif "巡航" in action_text:
        act_color = (0, 255, 200)
    elif "PAUSED" in action_text or "暂停" in action_text:
        act_color = (0, 140, 255)

    act_rgb = (act_color[2], act_color[1], act_color[0])
    draw.text((12, 38), f"当前动作: {action_text}", font=get_font(15), fill=act_rgb)

    # 3. Banner text
    if show_banner:
        banner_rgb = (banner_color[2], banner_color[1], banner_color[0])
        draw.text((20, y1 + 10), banner_msg, font=get_font(21), fill=banner_rgb)

    # 4. Bottom hint
    draw.text((12, disp_h - 22), "全局安全热键: [F9] 暂停/恢复 | [F10] 紧急终止 | [q] 退出", font=get_font(13), fill=(180, 180, 180))

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def main() -> None:
    global g_running

    import argparse
    parser = argparse.ArgumentParser(description="MSAP Autonomous Patrol & Dynamic Hunting Closed-Loop Tool")
    parser.add_argument("--job-mode", choices=["melee", "ranged"], default="melee", help="职业战斗模式 (melee=近战贴身, ranged=远程远射)")
    parser.add_argument("--attack-range", type=float, default=None, help="有效攻击距离/像素 (近战默认 75px, 远程默认 260px)")
    args, _ = parser.parse_known_args()

    job_mode = args.job_mode
    if args.attack_range is not None:
        attack_range = args.attack_range
    else:
        attack_range = 75.0 if job_mode == "melee" else 260.0

    print("=" * 68)
    print("🍁 MSAP Autonomous Patrol & Dynamic Hunting Closed-Loop Tool")
    print(f"🎯 战斗策略配置: 职业模式={job_mode.upper()} | 有效攻击射程={attack_range:.0f}px")
    print("=" * 68)

    capturer = WindowsCapturer(target_title=config.get("window.title"), target_process=config.get("window.process"))
    hwnd = capturer.find_window(title_query=config.get("window.title"), process_query=config.get("window.process"))

    if not hwnd:
        print("❌ 未检测到游戏窗口！请确认游戏已打开。")
        sys.exit(1)

    print(f"✅ 已成功锁定目标窗口: HWND={hwnd}")

    input_ctrl = WindowsDirectInput()

    # Initialize Global Safety FocusGuard (F9 Pause/Resume, F10 Emergency Stop, Auto Pause on Focus Lost)
    guard = FocusGuard(
        target_hwnd=hwnd,
        release_keys_callback=input_ctrl.release_all,
        sound_feedback=config.get("safety.focus_guard.sound_feedback", True),
    )
    guard.start()
    print("🛡️ 全局安全看门狗已启动: [F9] 暂停/恢复 | [F10] 紧急终止 | 失焦自动安全释放并暂停")

    # Load Beginner CommandBook & Routine
    cb = CommandBookLoader.load("resources/command_books/beginner.py", input_controller=input_ctrl)
    if not cb:
        print("❌ 无法加载 beginner.py 技能书")
        guard.stop()
        sys.exit(1)

    routine = Routine("snail_hunting_ground")
    routine.load_csv("resources/routines/snail_hunting_ground.csv", cb)
    print(f"✅ 已加载技能书 '{cb.name}' 与巡航脚本 '{routine.name}' ({len(routine)} 指令)")

    # 1. Start Vision Pipeline Thread
    vis_thread = threading.Thread(target=vision_worker, args=(capturer, hwnd), name="VisThread", daemon=True)
    vis_thread.start()

    # Wait for initial frames
    print("正在连接视觉感知链路并加载 YOLOv8 检测模型...")
    for _ in range(50):
        with g_frame_lock:
            if g_latest_frame is not None:
                break
        time.sleep(0.1)

    print("✅ 视觉与小地图雷达已锁定，正在建立实机展示窗口...")

    # 2. Start Autonomous Patrol & Hunting Thread
    action_thread = threading.Thread(
        target=patrol_and_combat_worker,
        args=(input_ctrl, hwnd, routine, cb, guard, job_mode, attack_range),
        name="PatrolThread",
        daemon=True
    )
    action_thread.start()

    # 3. Main GUI OpenCV Mirror
    win_name = "MSAP Autonomous Patrol & Hunting Monitor"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    try:
        while g_running:
            if guard.is_terminated():
                print("\n[!] 触发全局 F10 紧急终止，正在安全退出...")
                break

            with g_frame_lock:
                frame = g_latest_frame.copy() if g_latest_frame is not None else None
                act = g_current_action
                fps = g_fps
                pos = g_player_pos
                hp = g_hp
                mp = g_mp
                mobs = list(g_latest_mobs)

            if frame is not None:
                disp = draw_live_hud(frame, act, fps, pos, hp, mp, mobs, guard=guard, job_mode=job_mode, attack_range=attack_range)
                cv2.imshow(win_name, disp)

            key = cv2.waitKey(20) & 0xFF
            if key in [ord("q"), ord("Q"), 27]:
                print("\n[!] 用户请求停止自治测试。")
                break

    except KeyboardInterrupt:
        print("\n[!] 中断信号退出。")
    finally:
        g_running = False
        guard.stop()
        input_ctrl.release_all()
        cv2.destroyAllWindows()
        print("\n[✓] 自治闭环测试已安全结束，所有按键已释放。")


if __name__ == "__main__":
    main()
