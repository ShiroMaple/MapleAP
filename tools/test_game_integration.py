"""
MSAP Game Integration Diagnostic Tool:
1. Target Process & Window Capture (Dual-mode: Maplestory_Classic.exe / 冒险岛怀旧服)
2. Real-time OpenCV Mirror View with FPS & Action HUD
3. Automated Demonstration Sequence: Move Right -> Move Left -> Jump x2 -> Attack (Ctrl) x3
"""

from __future__ import annotations
import argparse
import ctypes
from ctypes import wintypes
import logging
import os
import sys
import threading
import time
import cv2
import numpy as np

# Ensure project root in sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.capture.windows import WindowsCapturer
from src.input.windows import WindowsDirectInput
from src.input.humanizer import Humanizer
from src.core.config import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("MSAP.Test.Integration")

# Global flags for thread synchronization
g_running = True
g_current_action = "等待启动"
g_current_frame: np.ndarray | None = None
g_frame_lock = threading.Lock()
g_fps = 0.0


def activate_window(hwnd: int) -> bool:
    """Safely bring the target game window to the top foreground."""
    if not hwnd or not ctypes.windll.user32.IsWindow(hwnd):
        return False
    user32 = ctypes.windll.user32
    try:
        # If minimized, restore it
        SW_RESTORE = 9
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
        
        # Attach thread input to ensure SetForegroundWindow succeeds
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
        time.sleep(0.2)
        return True
    except Exception as e:
        logger.error(f"Failed to focus window: {e}")
        return False


def capture_worker(capturer: WindowsCapturer, hwnd: int) -> None:
    """Continuous high-frequency frame capture worker."""
    global g_running, g_current_frame, g_fps
    import mss

    rect = capturer.get_window_rect(hwnd)
    if not rect:
        logger.error("Could not obtain window client rect.")
        g_running = False
        return

    logger.info(f"Target capture viewport: {rect['width']}x{rect['height']} at screen ({rect['left']}, {rect['top']})")

    frame_count = 0
    start_time = time.time()
    
    with mss.mss() as sct:
        while g_running:
            loop_start = time.perf_counter()
            try:
                # Update rect in case window was moved
                cur_rect = capturer.get_window_rect(hwnd)
                if cur_rect:
                    rect = cur_rect

                sct_img = sct.grab(rect)
                frame = np.array(sct_img, dtype=np.uint8)
                bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

                with g_frame_lock:
                    g_current_frame = bgr

                frame_count += 1
                elapsed = time.time() - start_time
                if elapsed >= 1.0:
                    g_fps = frame_count / elapsed
                    frame_count = 0
                    start_time = time.time()

            except Exception as e:
                logger.error(f"Capture error: {e}")
                time.sleep(0.1)

            sleep_dur = 0.033 - (time.perf_counter() - loop_start)
            if sleep_dur > 0:
                time.sleep(sleep_dur)


def action_sequence_worker(input_ctrl: WindowsDirectInput, hwnd: int, jump_key: str = "alt") -> None:
    """Automated demonstration sequence executing Movement, Jump, and Attack."""
    global g_running, g_current_action
    
    time.sleep(1.0) # brief initial delay
    
    # 1. Countdown & Focus
    for sec in range(3, 0, -1):
        if not g_running:
            return
        g_current_action = f"准备开始 (倒计时 {sec} 秒，置顶游戏中...)"
        logger.info(g_current_action)
        activate_window(hwnd)
        time.sleep(1.0)

    activate_window(hwnd)
    logger.info(">>> 开始执行按键操作测试序列 <<<")

    # 2. Movement Right
    if g_running:
        g_current_action = "【移动测试】向右移动 (Right) 持续 1.5 秒"
        logger.info(g_current_action)
        input_ctrl.key_down("right")
        time.sleep(1.5)
        input_ctrl.key_up("right")
        time.sleep(0.3)

    # 3. Movement Left (Return)
    if g_running:
        g_current_action = "【移动测试】向左回位 (Left) 持续 1.5 秒"
        logger.info(g_current_action)
        input_ctrl.key_down("left")
        time.sleep(1.5)
        input_ctrl.key_up("left")
        time.sleep(0.5)

    # 4. Jump x2
    if g_running:
        for j in range(1, 3):
            if not g_running:
                break
            g_current_action = f"【跳跃测试】执行跳跃 #{j} ({jump_key})"
            logger.info(g_current_action)
            down_t = Humanizer.get_down_time()
            input_ctrl.press(jump_key, down_time=down_t)
            time.sleep(0.6)

    # 5. Attack (Ctrl) x3
    if g_running:
        for a in range(1, 4):
            if not g_running:
                break
            g_current_action = f"【攻击测试】执行普通攻击 #{a} (Ctrl)"
            logger.info(g_current_action)
            down_t = Humanizer.get_down_time()
            input_ctrl.press("ctrl", down_time=down_t)
            time.sleep(0.7)

    # 6. Complete
    if g_running:
        g_current_action = "✅ 测试完成！所有按键测试动作执行完毕。"
        logger.info(g_current_action)
        input_ctrl.release_all()


def draw_hud(frame: np.ndarray, action_text: str, fps: float) -> np.ndarray:
    """Render an informative cyberpunk HUD on the mirrored view."""
    h, w = frame.shape[:2]
    # Downscale for crisp and lightweight display if large
    display_w = 1024
    display_h = int(h * (display_w / w))
    img = cv2.resize(frame, (display_w, display_h), interpolation=cv2.INTER_LINEAR)

    # Top overlay bar
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (display_w, 60), (20, 24, 30), -1)
    cv2.addWeighted(overlay, 0.75, img, 0.25, 0, img)

    # Title & FPS
    cv2.putText(img, "MSAP Integration Live Monitor", (15, 24), cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(img, f"FPS: {fps:4.1f}", (display_w - 130, 24), cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 255, 128), 1, cv2.LINE_AA)

    # Action status text
    status_color = (255, 255, 255)
    if "完成" in action_text:
        status_color = (0, 255, 128)
    elif "攻击" in action_text:
        status_color = (0, 140, 255)
    elif "跳跃" in action_text:
        status_color = (255, 200, 50)
    elif "移动" in action_text:
        status_color = (100, 220, 255)

    cv2.putText(img, f"Action: {action_text}", (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 1, cv2.LINE_AA)

    # Bottom hint
    cv2.putText(img, "Press [q] or [ESC] to Exit", (display_w - 220, display_h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
    return img


def main() -> None:
    global g_running

    parser = argparse.ArgumentParser(description="MSAP Game Integration Live Diagnostic Tool")
    parser.add_argument("--process", type=str, default="Maplestory_Classic", help="Target executable process name")
    parser.add_argument("--title", type=str, default="冒险岛怀旧服", help="Target window title substring")
    parser.add_argument("--jump-key", type=str, default="alt", choices=["alt", "space"], help="Jump key mapping (default: alt)")
    args = parser.parse_args()

    print("=" * 65)
    print("🍁 MSAP Game Integration Diagnostic Tool")
    print("=" * 65)
    print(f"Target Process : {args.process}")
    print(f"Target Title   : {args.title}")
    print(f"Jump Key       : {args.jump_key}")
    print("=" * 65)

    capturer = WindowsCapturer(target_title=args.title, target_process=args.process)
    hwnd = capturer.find_window(title_query=args.title, process_query=args.process)

    if not hwnd:
        print(f"\n❌ 未能找到目标游戏窗口！请确认游戏已运行 (进程: {args.process}.exe 或 标题包含: {args.title})。")
        sys.exit(1)

    print(f"✅ 成功锁定目标窗口句柄 (HWND: {hwnd})")

    input_ctrl = WindowsDirectInput()

    # 1. Start Capture Thread
    cap_thread = threading.Thread(target=capture_worker, args=(capturer, hwnd), name="CapWorker", daemon=True)
    cap_thread.start()

    # Wait for first frame
    print("正在接收游戏初始画面帧...")
    for _ in range(50):
        with g_frame_lock:
            if g_current_frame is not None:
                break
        time.sleep(0.1)

    with g_frame_lock:
        if g_current_frame is None:
            print("❌ 无法抓取到游戏画面，请检查窗口是否被完全遮挡或已最小化。")
            g_running = False
            sys.exit(1)

    print("✅ 游戏画面流已建立，正在弹出实时显示窗口...")

    # 2. Start Automated Action Sequence Thread
    action_thread = threading.Thread(target=action_sequence_worker, args=(input_ctrl, hwnd, args.jump_key), name="ActionWorker", daemon=True)
    action_thread.start()

    # 3. Main GUI Event Loop (OpenCV Window)
    win_name = "MSAP Game Integration Live Mirror"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    try:
        while g_running:
            frame_to_show = None
            with g_frame_lock:
                if g_current_frame is not None:
                    frame_to_show = g_current_frame.copy()

            if frame_to_show is not None:
                display_img = draw_hud(frame_to_show, g_current_action, g_fps)
                cv2.imshow(win_name, display_img)

            key = cv2.waitKey(20) & 0xFF
            if key in [ord("q"), ord("Q"), 27]:  # 27 = ESC
                print("\n[!] 用户请求退出测试。")
                break

    except KeyboardInterrupt:
        print("\n[!] 中断信号退出。")
    finally:
        g_running = False
        input_ctrl.release_all()
        cv2.destroyAllWindows()
        print("\n[✓] 测试环境已安全清理，测试结束。")


if __name__ == "__main__":
    main()
