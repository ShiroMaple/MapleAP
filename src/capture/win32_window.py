"""
Lightweight native Win32 (ctypes-only) window enumeration and game HWND lookup.
Avoids pulling OpenCV/NumPy/MSS/pywin32 when imported by standalone utilities.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import os
import sys
from typing import List, Optional, Set, Tuple

logger = logging.getLogger("MSAP.Capture.Win32Window")

_TH32CS_SNAPPROCESS = 0x00000002


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


class _WINDOWPLACEMENT(ctypes.Structure):
    _fields_ = [
        ("length", wintypes.UINT),
        ("flags", wintypes.UINT),
        ("showCmd", wintypes.UINT),
        ("ptMinPosition", wintypes.POINT),
        ("ptMaxPosition", wintypes.POINT),
        ("rcNormalPosition", wintypes.RECT),
    ]


_ENUM_WINDOWS_PROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


def attach_default_desktop() -> None:
    """Ensure the calling thread is attached to the interactive Default desktop on Windows."""
    if sys.platform != "win32":
        return
    try:
        user32 = ctypes.windll.user32
        hdesk = user32.OpenDesktopW("Default", 0, False, 0x10000000)
        if hdesk:
            try:
                user32.SetThreadDesktop(hdesk)
            finally:
                user32.CloseDesktop(hdesk)
    except Exception:
        pass


def get_pids_by_name(target_proc_lower: str) -> Set[int]:
    """Enumerate matching PIDs using native Toolhelp32 snapshot (zero subprocess overhead)."""
    pids: Set[int] = set()
    if sys.platform != "win32":
        return pids
    kernel32 = ctypes.windll.kernel32
    snap = kernel32.CreateToolhelp32Snapshot(_TH32CS_SNAPPROCESS, 0)
    if snap == ctypes.c_void_p(-1).value or snap == -1:
        return pids
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if kernel32.Process32FirstW(snap, ctypes.byref(entry)):
            while True:
                exe_name = entry.szExeFile.lower()
                exe_stem = exe_name[:-4] if exe_name.endswith(".exe") else exe_name
                if exe_stem == target_proc_lower or target_proc_lower in exe_stem:
                    pids.add(int(entry.th32ProcessID))
                if not kernel32.Process32NextW(snap, ctypes.byref(entry)):
                    break
    finally:
        kernel32.CloseHandle(snap)
    return pids


def safe_enum_windows() -> List[Tuple[int, int, str]]:
    """Safely enumerate all visible top-level windows using ctypes without pywin32 pipe errors."""
    if sys.platform != "win32":
        return []
    user32 = ctypes.windll.user32
    results: List[Tuple[int, int, str]] = []

    def callback(hwnd: int, _lparam: int) -> bool:
        try:
            if not user32.IsWindowVisible(hwnd):
                return True
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            length = user32.GetWindowTextLengthW(hwnd)
            title = ""
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value
            results.append((int(hwnd), int(pid.value), title))
        except Exception:
            pass
        return True

    user32.EnumWindows(_ENUM_WINDOWS_PROC(callback), 0)
    return results


def is_msap_own_title(title: str) -> bool:
    return title.startswith("🍁 MSAP") or title.startswith("⏱ MSAP") or title.startswith("MASP_Buffer")


def compute_window_area(hwnd: int) -> int:
    """Compute client area (or restored placement area if minimized) via native Win32 API."""
    if sys.platform != "win32" or not hwnd:
        return 0
    user32 = ctypes.windll.user32
    try:
        if user32.IsIconic(int(hwnd)):
            wp = _WINDOWPLACEMENT()
            wp.length = ctypes.sizeof(_WINDOWPLACEMENT)
            if user32.GetWindowPlacement(int(hwnd), ctypes.byref(wp)):
                rc = wp.rcNormalPosition
                return max(1, (rc.right - rc.left) * (rc.bottom - rc.top))
            return 1
        rc = wintypes.RECT()
        if user32.GetClientRect(int(hwnd), ctypes.byref(rc)):
            return max(0, (rc.right - rc.left) * (rc.bottom - rc.top))
        return 0
    except Exception:
        return 0


def find_game_window_hwnd(title_query: str = "", process_query: str = "") -> Optional[int]:
    """
    Lightweight native Win32 game HWND lookup shared by WindowsCapturer and standalone helpers.
    Does not import OpenCV, NumPy, MSS, or pywin32.
    """
    if sys.platform != "win32":
        return None
    attach_default_desktop()
    query_title = (title_query or "").strip()
    query_proc = (process_query or "").strip().lower()
    if query_proc.endswith(".exe"):
        query_proc = query_proc[:-4]

    current_pid = os.getpid()
    visible_windows = safe_enum_windows()
    user32 = ctypes.windll.user32

    if query_proc:
        pids = get_pids_by_name(query_proc)
        if pids:
            proc_candidates = []
            for hwnd, pid, title in visible_windows:
                if pid == current_pid or pid not in pids or is_msap_own_title(title):
                    continue
                area = compute_window_area(hwnd)
                if area > 40000 or user32.IsIconic(hwnd):
                    proc_candidates.append((hwnd, title, area))

            if proc_candidates:
                proc_candidates.sort(key=lambda x: x[2], reverse=True)
                best_hwnd, best_title, _ = proc_candidates[0]
                logger.info(f"Attached to process '{query_proc}' window: '{best_title}' (HWND: {best_hwnd})")
                return best_hwnd

    if query_title:
        title_candidates = []
        q_lower = query_title.lower()
        for hwnd, pid, title in visible_windows:
            if pid == current_pid or not title or is_msap_own_title(title):
                continue
            if q_lower in title.lower():
                area = compute_window_area(hwnd)
                title_candidates.append((hwnd, title, area))

        if title_candidates:
            title_candidates.sort(key=lambda x: x[2], reverse=True)
            hwnd, title, _ = title_candidates[0]
            logger.info(f"Attached to title '{query_title}' window: '{title}' (HWND: {hwnd})")
            return hwnd

    logger.debug(f"No window found matching title='{query_title}', process='{query_proc}'")
    return None
