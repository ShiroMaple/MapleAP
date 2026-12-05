"""
MSCW (MapleStory Classic Worlds) Execution & Physics Calibration Probe.

Phase 1 Diagnostic & Calibration Sandbox:
1. Window/UIPI Privilege & Capture Mode Check (MSS vs PrintWindow)
2. Background PostMessage vs Foreground SendInput Connectivity Probe (safe minimap toggle)
3. Dual-Scale Kinematics Calibration (Minimap sub-pixel + Screen character tracking):
   - Walk speed (screen px/s & minimap px/s) & stopping inertia
   - Jump physics spectrum (vertical apex time, short-hop distance, full run-jump distance)
   - Down-jump crouch latency validation
   - Airborne rope/ladder grab timing test
Outputs calibrated `physics:` YAML block for config/profiles/*.yaml.
"""

from __future__ import annotations
import argparse
import ctypes
from ctypes import wintypes
import logging
import os
import sys
import time
from typing import Dict, Optional, Tuple
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.capture.windows import WindowsCapturer
from src.combat.physics import PhysicsController
from src.core.config import config
from src.input.windows import BackgroundWindowInput, WindowsDirectInput, precise_sleep
from src.vision.minimap import MinimapTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("MSAP.Probe.Physics")


def check_uipi_privilege(pid: int) -> Dict[str, bool]:
    """Check current admin level and whether target process can be queried/messaged."""
    is_admin = bool(ctypes.windll.shell32.IsUserAnAdmin())
    kernel32 = ctypes.windll.kernel32
    hproc = kernel32.OpenProcess(0x0400, False, pid)  # PROCESS_QUERY_INFORMATION
    err = kernel32.GetLastError() if not hproc else 0
    if hproc:
        kernel32.CloseHandle(hproc)
    return {
        "python_is_admin": is_admin,
        "can_query_target_process": bool(hproc),
        "last_error": err,
    }


def probe_capture_modes(capturer: WindowsCapturer, hwnd: int) -> None:
    """Compare MSS desktop capture vs PrintWindow offscreen/occluded capture."""
    import win32gui, win32ui

    rect = capturer.get_window_rect(hwnd)
    if not rect:
        logger.error("Failed to retrieve game client rect (is the window minimized?).")
        return

    capturer.hwnd = hwnd
    capturer.window_info = rect
    w, h = rect["width"], rect["height"]

    t0 = time.perf_counter()
    mss_frame = capturer.grab_frame()
    mss_ms = (time.perf_counter() - t0) * 1000.0

    # Test PrintWindow with PW_CLIENTONLY(1) | PW_RENDERFULLCONTENT(2)
    user32 = ctypes.windll.user32
    hdc_win = win32gui.GetWindowDC(hwnd)
    mfc_dc = win32ui.CreateDCFromHandle(hdc_win)
    save_dc = mfc_dc.CreateCompatibleDC()
    bmp = win32ui.CreateBitmap()
    bmp.CreateCompatibleBitmap(mfc_dc, w, h)
    save_dc.SelectObject(bmp)

    t1 = time.perf_counter()
    res_pw = user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), 3)
    pw_ms = (time.perf_counter() - t1) * 1000.0
    bits = bmp.GetBitmapBits(True)
    pw_frame = np.frombuffer(bits, dtype=np.uint8).reshape((h, w, 4))[:, :, :3]

    win32gui.DeleteObject(bmp.GetHandle())
    save_dc.DeleteDC()
    mfc_dc.DeleteDC()
    win32gui.ReleaseDC(hwnd, hdc_win)

    print("\n=== [1] 捕获与权限诊断 ===")
    print(f"  游戏客户区: {w}x{h} @ ({rect['left']}, {rect['top']})")
    if mss_frame is not None:
        print(f"  MSS 截屏   : 成功 ({mss_ms:.1f} ms) | 像素均值={mss_frame.mean():.1f}, 标准差={mss_frame.std():.1f}")
    else:
        print("  MSS 截屏   : 失败")

    pw_std = float(pw_frame.std())
    print(
        f"  PrintWindow: res={res_pw} ({pw_ms:.1f} ms) | 像素均值={pw_frame.mean():.1f}, 标准差={pw_std:.1f} "
        f"-> {'可用(支持遮挡抓取)' if res_pw and pw_std > 5.0 else '不可用(游戏需非遮挡前台/DXGI截屏)'}"
    )


def probe_background_input(capturer: WindowsCapturer, hwnd: int, tracker: MinimapTracker) -> bool:
    """
    Safely test whether MSCW responds to non-foreground PostMessageW using the minimap toggle key.
    Note: Requires game window to NOT be foreground during the test.
    """
    minimap_key = str(config.get("keybindings.minimap", "m"))
    print(f"\n=== [2] 非前台后台输入探测 (测试按键: '{minimap_key}' 切换小地图) ===")
    user32 = ctypes.windll.user32
    fg_hwnd = user32.GetForegroundWindow()
    if fg_hwnd == hwnd:
        print("  当前游戏窗口正在前台，请先保持控制台/其他窗口在前台再运行后台输入测试。")

    capturer.hwnd = hwnd
    capturer.window_info = capturer.get_window_rect(hwnd)
    before = capturer.grab_frame()
    if before is None:
        print("  无法获取测试基准画面。")
        return False

    tracker.locate_minimap(before)
    mx, my, mw, mh = tracker.minimap_rect or (10, 15, 320, 290)
    roi_before = before[my : my + mh, mx : mx + mw].astype(np.int16)

    bg_input = BackgroundWindowInput(hwnd)
    print(f"  正在向后台 HWND={hwnd} 发送 PostMessageW('{minimap_key}')...")
    bg_input.press(minimap_key, down_time=0.06, precise=True)
    time.sleep(0.35)

    after = capturer.grab_frame()
    if after is None:
        return False

    roi_after = after[my : my + mh, mx : mx + mw].astype(np.int16)
    diff = float(np.mean(np.abs(roi_after - roi_before)))
    print(f"  小地图区域像素平均变化量: {diff:.2f}")

    if diff > 3.5:
        print("  [结果] 游戏响应了后台 PostMessage 消息！恢复小地图状态...")
        time.sleep(0.2)
        bg_input.press(minimap_key, down_time=0.06, precise=True)
        return True
    else:
        print("  [结果] 后台 PostMessage 无响应 (游戏使用 RawInput/DirectInput 前台输入或受 UIPI 权限拦截)。")
        return False


def track_character_screen_shift(prev_gray: np.ndarray, curr_gray: np.ndarray, roi_box: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """
    Estimate character or camera shift between two grayscale frames using template matching
    around a static feature or nameplate patch.
    """
    x, y, w, h = roi_box
    patch = prev_gray[y : y + h, x : x + w]
    search_x1 = max(0, x - 200)
    search_y1 = max(0, y - 160)
    search_x2 = min(curr_gray.shape[1], x + w + 200)
    search_y2 = min(curr_gray.shape[0], y + h + 160)
    region = curr_gray[search_y1:search_y2, search_x1:search_x2]
    res = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    if max_val < 0.65:
        return 0.0, 0.0
    dx = (search_x1 + max_loc[0]) - x
    dy = (search_y1 + max_loc[1]) - y
    return float(dx), float(dy)


def _sample_minimap_pos(capturer: WindowsCapturer, tracker: MinimapTracker) -> Optional[Tuple[float, float]]:
    frame = capturer.grab_frame()
    if frame is None:
        return None
    pos, _ = tracker.update(frame)
    return pos


def _execute_and_trace_jump(
    capturer: WindowsCapturer,
    tracker: MinimapTracker,
    action_fn,
    watch_ms: float = 820.0,
    pre_run_ms: float = 0.0,
) -> Dict[str, float]:
    """
    Run a jump action while sampling ONLY the minimap ROI via MSS (~60 Hz)
    to measure high-resolution apex height, airtime, and horizontal displacement.
    """
    import threading
    import mss

    p0 = _sample_minimap_pos(capturer, tracker)
    if p0 is None or not tracker.minimap_rect or not capturer.window_info:
        action_fn()
        time.sleep(watch_ms / 1000.0)
        return {"dx": 0.0, "takeoff_dx": 0.0, "air_dx": 0.0, "peak_dy": 0.0, "apex_ms": 0.0, "fps": 0.0}

    mx, my, mw, mh = tracker.minimap_rect
    win_l, win_t = capturer.window_info["left"], capturer.window_info["top"]
    mm_region = {"left": win_l + mx, "top": win_t + my, "width": mw, "height": mh}

    samples = []
    t_start = time.perf_counter()

    def _run_action() -> None:
        action_fn()

    worker = threading.Thread(target=_run_action, daemon=True)
    worker.start()

    with mss.MSS() as sct:
        while (time.perf_counter() - t_start) * 1000.0 < watch_ms:
            ts = (time.perf_counter() - t_start) * 1000.0
            raw = sct.grab(mm_region)
            mm_bgr = np.ascontiguousarray(np.array(raw, dtype=np.uint8)[:, :, :3])
            p = tracker._track_player(mm_bgr)
            if p is not None:
                samples.append((ts, p[0], p[1]))
            precise_sleep(0.002)

    worker.join(timeout=1.0)
    p1 = _sample_minimap_pos(capturer, tracker) or (samples[-1][1:] if samples else p0)

    dx = abs(p1[0] - p0[0])
    peak_dy = 0.0
    apex_ms = 0.0
    takeoff_x = p0[0]

    for ts, px, py in samples:
        if ts <= pre_run_ms + 25.0:
            takeoff_x = px
        rise = p0[1] - py  # Y decreases when going up
        if rise > peak_dy:
            peak_dy = rise
            apex_ms = ts

    takeoff_dx = abs(takeoff_x - p0[0])
    air_dx = abs(p1[0] - takeoff_x)
    duration_s = max(0.1, watch_ms / 1000.0)
    sample_fps = len(samples) / duration_s

    return {
        "dx": dx,
        "takeoff_dx": takeoff_dx,
        "air_dx": air_dx,
        "peak_dy": peak_dy,
        "apex_ms": max(0.0, apex_ms - pre_run_ms),
        "fps": sample_fps,
    }


def run_kinematics_law_probe(
    capturer: WindowsCapturer,
    hwnd: int,
    tracker: MinimapTracker,
    ctrl: WindowsDirectInput,
    physics: PhysicsController,
    direction: str = "right",
) -> None:
    """
    High-FPS (60Hz) quantitative experiment uncovering:
    A) Pre-run takeoff velocity ramp (0ms -> 250ms pre-run, immediate release on jump)
    B) Mid-air reverse braking efficiency (how much span reduction per ms of reverse hold)
    """
    print("\n=== [6] MSCW 运动学完整公式实测 (60Hz 高速小地图轨迹采样) ===")
    print("警告: 请确认角色站在平坦开阔平台中央（左右各有至少大半屏平地，无主动攻击怪）。")
    print("3 秒后激活窗口并依次测量“助跑初速度递增曲线”与“空中反向刹车曲线”...")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1.0)

    capturer.focus_window(hwnd)
    time.sleep(0.3)

    opp = "left" if direction == "right" else "right"
    dir_key = physics._key(direction, direction)
    opp_key = physics._key(opp, opp)
    jump_key = physics._key("jump", "alt")

    def _return_home(moved_dx: float) -> None:
        if moved_dx > 0.8:
            est_ms = min(750.0, max(60.0, (moved_dx / 14.0) * 1000.0))
            physics.walk(opp, duration_ms=est_ms)
            time.sleep(0.35)

    # --- Part A: Pre-run initial horizontal velocity ramp ---
    print("\n--- 实验 A: 助跑初速增长曲线 (助跑 T ms -> 按跳 45ms -> 空中完全松手纯滑翔) ---")
    for pre_ms in (0.0, 25.0, 50.0, 100.0, 160.0, 250.0):
        def _jump_pre(ms=pre_ms):
            ctrl.key_down(dir_key)
            if ms > 0:
                precise_sleep(ms / 1000.0)
            ctrl.key_down(jump_key)
            precise_sleep(0.045)
            ctrl.key_up(jump_key)
            ctrl.key_up(dir_key)

        res = _execute_and_trace_jump(capturer, tracker, _jump_pre, watch_ms=850.0 + pre_ms, pre_run_ms=pre_ms)
        print(
            f"  [pre_run={pre_ms:5.0f}ms] 总ΔX={res['dx']:5.2f}px (助跑={res['takeoff_dx']:4.2f} + 空中={res['air_dx']:4.2f}) | "
            f"峰值ΔY={res['peak_dy']:4.2f}px @ {res['apex_ms']:3.0f}ms | 采样={res['fps']:.1f}Hz"
        )
        _return_home(res["dx"])

    # --- Part B: Mid-air reverse braking spectrum ---
    print("\n--- 实验 B1: 0ms短跳后空中反拉刹车曲线 (先同按跳45ms -> 延迟30ms -> 反方向按住 T ms) ---")
    for brake_ms in (0.0, 120.0, 250.0, 420.0):
        def _jump_brake_zero(b_ms=brake_ms):
            ctrl.key_down(dir_key)
            ctrl.key_down(jump_key)
            precise_sleep(0.045)
            ctrl.key_up(jump_key)
            ctrl.key_up(dir_key)
            if b_ms > 0:
                precise_sleep(0.030)
                ctrl.key_down(opp_key)
                precise_sleep(b_ms / 1000.0)
                ctrl.key_up(opp_key)

        res = _execute_and_trace_jump(capturer, tracker, _jump_brake_zero, watch_ms=850.0, pre_run_ms=0.0)
        print(
            f"  [短跳 + 反拉={brake_ms:4.0f}ms] 总ΔX={res['dx']:5.2f}px | 峰值ΔY={res['peak_dy']:4.2f}px @ {res['apex_ms']:3.0f}ms | 采样={res['fps']:.1f}Hz"
        )
        _return_home(res["dx"])

    print("\n--- 实验 B2: 100ms助跑跳后空中反拉刹车曲线 (100ms助跑 + 跳 -> 反方向按住 T ms) ---")
    for brake_ms in (0.0, 150.0, 320.0):
        def _jump_brake_run(b_ms=brake_ms):
            ctrl.key_down(dir_key)
            precise_sleep(0.100)
            ctrl.key_down(jump_key)
            precise_sleep(0.045)
            ctrl.key_up(jump_key)
            ctrl.key_up(dir_key)
            if b_ms > 0:
                precise_sleep(0.030)
                ctrl.key_down(opp_key)
                precise_sleep(b_ms / 1000.0)
                ctrl.key_up(opp_key)

        res = _execute_and_trace_jump(capturer, tracker, _jump_brake_run, watch_ms=920.0, pre_run_ms=100.0)
        print(
            f"  [100ms助跑 + 反拉={brake_ms:4.0f}ms] 总ΔX={res['dx']:5.2f}px | 峰值ΔY={res['peak_dy']:4.2f}px @ {res['apex_ms']:3.0f}ms | 采样={res['fps']:.1f}Hz"
        )
        _return_home(res["dx"])

    ctrl.release_all()
    print("\n完整运动学公式实测完成。")


def run_turnaround_probe(
    capturer: WindowsCapturer,
    hwnd: int,
    tracker: MinimapTracker,
    ctrl: WindowsDirectInput,
    physics: PhysicsController,
    direction: str = "right",
) -> None:
    """
    Quantify exact turnaround penalty when starting a jump facing the opposite direction
    vs already facing the target direction across pre_run_ms steps (30, 60, 100, 150ms).
    """
    print("\n=== [7] 转身耗时与起跳延迟实测 (同向起跳 vs 反向转身起跳) ===")
    print("警告: 请确认角色站在平坦开阔平台中央。3秒后开始测试...")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1.0)

    capturer.focus_window(hwnd)
    time.sleep(0.3)

    opp = "left" if direction == "right" else "right"
    dir_key = physics._key(direction, direction)
    opp_key = physics._key(opp, opp)
    jump_key = physics._key("jump", "alt")

    for pre_ms in (30.0, 60.0, 100.0, 150.0):
        # 1. Pre-face SAME direction cleanly
        ctrl.press(dir_key, down_time=0.05)
        time.sleep(0.25)

        def _jump_same(ms=pre_ms):
            ctrl.key_down(dir_key)
            precise_sleep(ms / 1000.0)
            ctrl.key_down(jump_key)
            precise_sleep(0.045)
            ctrl.key_up(jump_key)
            ctrl.key_up(dir_key)

        res_same = _execute_and_trace_jump(capturer, tracker, _jump_same, watch_ms=850.0 + pre_ms, pre_run_ms=pre_ms)
        if res_same["dx"] > 0.8:
            physics.walk(opp, duration_ms=min(750.0, max(80.0, (res_same["dx"] / 14.0) * 1000.0)))
            time.sleep(0.3)

        # 2. Pre-face OPPOSITE direction cleanly before jump
        ctrl.press(opp_key, down_time=0.05)
        time.sleep(0.25)

        res_opp = _execute_and_trace_jump(capturer, tracker, _jump_same, watch_ms=850.0 + pre_ms, pre_run_ms=pre_ms)
        if res_opp["dx"] > 0.8:
            physics.walk(opp, duration_ms=min(750.0, max(80.0, (res_opp["dx"] / 14.0) * 1000.0)))
            time.sleep(0.3)

        print(
            f"  [pre_run={pre_ms:4.0f}ms] 同向起跳 ΔX={res_same['dx']:5.2f}px  VS  反向转身起跳 ΔX={res_opp['dx']:5.2f}px "
            f"(差值={res_same['dx'] - res_opp['dx']:+.2f}px)"
        )

    ctrl.release_all()
    print("\n转身损耗实测完成。")


def run_jump_curves_probe(
    capturer: WindowsCapturer,
    hwnd: int,
    tracker: MinimapTracker,
    ctrl: WindowsDirectInput,
    physics: PhysicsController,
    direction: str = "right",
) -> None:
    """
    Probe the 5 fundamental MapleStory jump timing regimes to uncover true air-control
    and horizontal velocity laws in MSCW.
    """
    print("\n=== [4] MSCW 跳跃物理曲线光谱实测 ===")
    print("警告: 请确认角色站在平坦开阔平台中央（左右各有至少大半屏平地，无主动攻击怪）。")
    print("3 秒后激活窗口并依次执行 5 组对比跳跃测试...")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1.0)

    capturer.focus_window(hwnd)
    time.sleep(0.3)

    opp = "left" if direction == "right" else "right"
    dir_key = physics._key(direction, direction)
    jump_key = physics._key("jump", "alt")

    def _case1():
        # Jump straight first, then hold direction in mid-air
        physics.air_nudge_jump(direction, air_delay_ms=60.0, air_hold_ms=420.0)

    def _case2():
        # Near-simultaneous dir+jump, release dir quickly (0ms pre + 45ms overlap)
        physics.short_hop(direction, overlap_ms=45.0)

    def _case3():
        # Short pre-run (40ms) + jump + short air hold (120ms)
        physics.directional_jump(direction, pre_run_ms=40.0, air_hold_ms=120.0)

    def _case4():
        # Full pre-run (150ms) + jump + RELEASE direction immediately at takeoff (test air inertia vs air drag)
        ctrl.key_down(dir_key)
        precise_sleep(0.150)
        ctrl.key_down(jump_key)
        precise_sleep(0.050)
        ctrl.key_up(jump_key)
        ctrl.key_up(dir_key)

    def _case5():
        # Full pre-run (150ms) + jump + hold direction throughout flight (420ms)
        physics.directional_jump(direction, pre_run_ms=150.0, air_hold_ms=420.0)

    cases = [
        ("Case 1 [原地先跳 + 空中按住方向420ms]", _case1),
        ("Case 2 [零助跑瞬时同按跳 + 45ms即松方向]", _case2),
        ("Case 3 [微助跑40ms + 起跳保持120ms]", _case3),
        ("Case 4 [助跑150ms + 起跳即松方向(测惯性/刹车)]", _case4),
        ("Case 5 [助跑150ms + 起跳全程保持420ms]", _case5),
    ]

    for idx, (title, fn) in enumerate(cases):
        res = _execute_and_trace_jump(capturer, tracker, fn, watch_ms=800.0)
        print(f"  {title}: 小地图 ΔX = {res['dx']:.2f} px | 峰值高度 ΔY = {res['peak_dy']:.2f} px (约 {res['apex_ms']:.0f}ms 达最高点)")
        # Return roughly back after alternating steps so we stay on safe platform
        if res["dx"] > 1.0:
            est_return_ms = min(650.0, max(100.0, (res["dx"] / 14.0) * 1000.0))
            physics.walk(opp, duration_ms=est_return_ms)
            time.sleep(0.35)

    ctrl.release_all()
    print("\n跳跃光谱实测完成。")


def run_rope_grab_probe(
    capturer: WindowsCapturer,
    hwnd: int,
    tracker: MinimapTracker,
    ctrl: WindowsDirectInput,
    physics: PhysicsController,
) -> None:
    """
    Test airborne rope/ladder grab right at the user's standing spot.
    User should place character directly under (or 1 step away from) a rope/ladder.
    """
    print("\n=== [5] 空中跳抓绳索/梯子闭环测试 ===")
    print("请确认角色正站在一条可攀爬的绳索/梯子正下方（或紧邻其底端）。3秒后测试原地跳抓绳...")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1.0)

    capturer.focus_window(hwnd)
    time.sleep(0.25)

    def _get_y() -> Optional[float]:
        pos = _sample_minimap_pos(capturer, tracker)
        return pos[1] if pos is not None else None

    y0 = _get_y()
    grabbed = physics.jump_grab_rope(
        direction=None,
        air_drift_ms=0.0,
        up_hold_ms=850.0,
        y_sampler=_get_y,
    )
    y1 = _get_y()
    dy = (y0 - y1) if (y0 is not None and y1 is not None) else 0.0
    print(f"  [抓绳测试结果] grabbed={grabbed} | Y变化: start={y0}, end={y1} (净爬升 {dy:+.2f} px)")
    ctrl.release_all()


def run_kinematics_benchmark(
    capturer: WindowsCapturer,
    hwnd: int,
    tracker: MinimapTracker,
    ctrl: WindowsDirectInput,
    physics: PhysicsController,
    direction: str = "right",
) -> None:
    """
    Interactive kinematics test suite on a flat safe map area.
    Measures movement speed, short-hop span, long-jump span, down-jump, and rope grab.
    """
    print("\n=== [3] 物理手感标定测试 ===")
    print("警告: 请确认角色站在安全空旷平台（左右有至少半屏平地，无主动攻击强怪）。")
    print("3 秒后将前置激活游戏窗口并开始轻量化动作标定（按 Ctrl+C 随时停止）...")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1.0)

    capturer.focus_window(hwnd)
    time.sleep(0.3)

    opp = "left" if direction == "right" else "right"

    # A. Walk speed calibration
    p0 = _sample_minimap_pos(capturer, tracker)
    physics.walk(direction, duration_ms=500.0)
    time.sleep(0.25)
    p1 = _sample_minimap_pos(capturer, tracker)
    time.sleep(0.1)
    # Return back to roughly original spot
    physics.walk(opp, duration_ms=500.0)
    time.sleep(0.25)

    if p0 and p1:
        walk_dx = abs(p1[0] - p0[0])
        minimap_speed = walk_dx / 0.5
        print(f"  [行走测速] 500ms 移动小地图 ΔX = {walk_dx:.2f} px (约 {minimap_speed:.2f} 小地图像素/秒)")
    else:
        print("  [行走测速] 未检测到小地图黄点，请先确保小地图处于展开可见状态并提取模板。")

    # B. Air nudge & Short hop calibration
    p_an0 = _sample_minimap_pos(capturer, tracker)
    physics.air_nudge_jump(direction)
    time.sleep(0.8)
    p_an1 = _sample_minimap_pos(capturer, tracker)
    if p_an0 and p_an1:
        print(f"  [微跳测距 Air-Nudge] ΔX = {abs(p_an1[0] - p_an0[0]):.2f} px")

    p_sh0 = _sample_minimap_pos(capturer, tracker)
    physics.short_hop(direction)
    time.sleep(0.8)
    p_sh1 = _sample_minimap_pos(capturer, tracker)
    if p_sh0 and p_sh1:
        print(f"  [短跳测距 Short-Hop] ΔX = {abs(p_sh1[0] - p_sh0[0]):.2f} px")

    # Return
    physics.walk(opp, duration_ms=160.0)
    time.sleep(0.25)

    # C. Full run directional jump calibration
    p_lj0 = _sample_minimap_pos(capturer, tracker)
    physics.directional_jump(direction, pre_run_ms=110.0, air_hold_ms=260.0)
    time.sleep(0.75)
    p_lj1 = _sample_minimap_pos(capturer, tracker)
    if p_lj0 and p_lj1:
        print(f"  [远跳测距 Long-Jump] ΔX = {abs(p_lj1[0] - p_lj0[0]):.2f} px")

    # D. Down jump test
    p_dj0 = _sample_minimap_pos(capturer, tracker)
    physics.down_jump(pre_crouch_ms=65.0)
    time.sleep(0.6)
    p_dj1 = _sample_minimap_pos(capturer, tracker)
    if p_dj0 and p_dj1:
        dy = p_dj1[1] - p_dj0[1]
        print(f"  [下跳检测 Down-Jump] ΔY = {dy:+.2f} px -> {'下跳成功(已在下方平台)' if dy > 1.5 else '高度无显著变化(可能已在底层平台)'}")

    ctrl.release_all()
    print("\n探针测量完成。")


def main() -> None:
    parser = argparse.ArgumentParser(description="MSCW Connectivity & Physics Calibration Probe")
    parser.add_argument("--profile", type=str, default="mscw_modern", help="Profile to test (e.g. mscw_modern, mscw_classic)")
    parser.add_argument("--test-bg", action="store_true", help="Test background PostMessage input")
    parser.add_argument("--calibrate-motion", action="store_true", help="Run live walk/jump kinematics calibration on current map")
    parser.add_argument("--probe-jump-curves", action="store_true", help="Test 5 jump timing curves to measure air control and span")
    parser.add_argument("--probe-kinematics-law", action="store_true", help="High-FPS probe for pre-run ramp and mid-air reverse braking laws")
    parser.add_argument("--probe-turnaround", action="store_true", help="Measure turnaround penalty (same-facing vs opposite-facing jump)")
    parser.add_argument("--probe-rope", action="store_true", help="Test airborne rope grab right above standing spot")
    parser.add_argument("--direction", type=str, default="right", choices=["left", "right"], help="Initial safe direction for calibration")
    args = parser.parse_args()

    config.switch_profile(args.profile, persist=False)
    capturer = WindowsCapturer(
        target_title=config.get("window.title", "MapleStory"),
        target_process=config.get("window.process", "MapleStory"),
    )
    hwnd = capturer.find_window()
    if not hwnd:
        logger.error("未找到目标游戏窗口 (MapleStory.exe)。请先启动游戏。")
        sys.exit(1)

    pid_val = ctypes.c_ulong()
    ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_val))

    priv = check_uipi_privilege(pid_val.value)
    print(f"\n发现游戏窗口 HWND={hwnd}, PID={pid_val.value}")
    print(f"权限状态: Python管理员={priv['python_is_admin']} | 句柄读取权限={priv['can_query_target_process']} (Err={priv['last_error']})")
    if not priv["can_query_target_process"] and not priv["python_is_admin"]:
        print("[提示] 目标进程处于高权限或驱动保护状态，若前/后台模拟按键无反应，请以管理员权限启动终端运行 MSAP！")

    probe_capture_modes(capturer, hwnd)

    tracker = MinimapTracker()
    frame = capturer.grab_frame()
    if frame is not None:
        pos, strangers = tracker.update(frame)
        print(f"  小地图识别 : rect={tracker.minimap_rect}, player_pos={pos}, strangers={len(strangers)}")

    if args.test_bg:
        probe_background_input(capturer, hwnd, tracker)

    if args.calibrate_motion or args.probe_jump_curves or args.probe_kinematics_law or args.probe_turnaround or args.probe_rope:
        ctrl = WindowsDirectInput()
        physics = PhysicsController(ctrl)
        try:
            if args.calibrate_motion:
                run_kinematics_benchmark(capturer, hwnd, tracker, ctrl, physics, direction=args.direction)
            if args.probe_jump_curves:
                run_jump_curves_probe(capturer, hwnd, tracker, ctrl, physics, direction=args.direction)
            if args.probe_kinematics_law:
                run_kinematics_law_probe(capturer, hwnd, tracker, ctrl, physics, direction=args.direction)
            if args.probe_turnaround:
                run_turnaround_probe(capturer, hwnd, tracker, ctrl, physics, direction=args.direction)
            if args.probe_rope:
                run_rope_grab_probe(capturer, hwnd, tracker, ctrl, physics)
        finally:
            ctrl.release_all()


if __name__ == "__main__":
    main()
