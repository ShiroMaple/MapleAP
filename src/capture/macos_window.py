"""Identify visible macOS windows and verify exact foreground ownership."""

from __future__ import annotations

from dataclasses import dataclass

from AppKit import NSRunningApplication, NSWorkspace
# Bind PyObjC's lazy symbols before the engine and the focus watchdog can first
# resolve the same symbol concurrently.
from ApplicationServices import (
    AXUIElementCopyAttributeValue,
    AXUIElementCopyMultipleAttributeValues,
    AXUIElementCreateApplication,
    AXUIElementSetMessagingTimeout,
    AXValueGetValue,
    kAXCopyMultipleAttributeOptionStopOnError,
    kAXFocusedWindowAttribute,
    kAXPositionAttribute,
    kAXSizeAttribute,
    kAXValueCGPointType,
    kAXValueCGSizeType,
)
from Quartz import (
    CGWindowListCopyWindowInfo,
    kCGNullWindowID,
    kCGWindowAlpha,
    kCGWindowBounds,
    kCGWindowLayer,
    kCGWindowListExcludeDesktopElements,
    kCGWindowListOptionOnScreenOnly,
    kCGWindowName,
    kCGWindowNumber,
    kCGWindowOwnerPID,
)


@dataclass(frozen=True)
class MacWindow:
    window_id: int
    pid: int
    title: str
    left: int
    top: int
    width: int
    height: int
    layer: int = 0

    def rect(self) -> dict[str, int]:
        return {"left": self.left, "top": self.top, "width": self.width, "height": self.height}


def visible_windows() -> list[MacWindow]:
    entries = CGWindowListCopyWindowInfo(
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
        kCGNullWindowID,
    )
    windows = []
    for entry in entries or ():
        if entry.get(kCGWindowAlpha, 0) <= 0:
            continue
        bounds = entry.get(kCGWindowBounds) or {}
        width, height = round(bounds.get("Width", 0)), round(bounds.get("Height", 0))
        if width <= 0 or height <= 0:
            continue
        windows.append(MacWindow(
            int(entry[kCGWindowNumber]),
            int(entry[kCGWindowOwnerPID]),
            str(entry.get(kCGWindowName) or ""),
            round(bounds["X"]), round(bounds["Y"]), width, height,
            int(entry[kCGWindowLayer]),
        ))
    return windows


def find_visible_window(title: str, bundle_id: str = "", match_mode: str = "contains") -> MacWindow | None:
    """Match one window. A bundle ID can identify a single untitled window."""
    query = title.strip().casefold()
    bundle_id = bundle_id.strip()
    if not query and not bundle_id:
        return None

    windows = visible_windows()
    if bundle_id:
        apps = NSRunningApplication.runningApplicationsWithBundleIdentifier_(bundle_id)
        pids = {app.processIdentifier() for app in apps}
        windows = [window for window in windows if window.pid in pids]
    else:
        windows = [window for window in windows if window.layer == 0]

    def matches(candidate: str) -> bool:
        name = candidate.strip().casefold()
        return bool(query and (name == query if match_mode == "exact" else query in name))

    title_matches = [window for window in windows if matches(window.title)]
    if title_matches:
        return title_matches[0] if len(title_matches) == 1 else None

    if bundle_id:
        return windows[0] if len(windows) == 1 and (not query or not windows[0].title) else None
    # Some native clients publish an application name but omit the window title.
    named_windows = []
    for window in windows:
        if window.title:
            continue
        app = NSRunningApplication.runningApplicationWithProcessIdentifier_(window.pid)
        if app is not None and matches(app.localizedName() or ""):
            named_windows.append(window)
    return named_windows[0] if len(named_windows) == 1 else None


def window_by_id(window_id: int) -> MacWindow | None:
    return next((window for window in visible_windows() if window.window_id == window_id), None)


def _accessibility_focused_bounds(pid: int) -> tuple[int, int, int, int] | None:
    """Read the actual focused window when an application-owned overlay is above it."""
    app = AXUIElementCreateApplication(pid)
    AXUIElementSetMessagingTimeout(app, 0.05)
    error, focused = AXUIElementCopyAttributeValue(app, kAXFocusedWindowAttribute, None)
    if error or focused is None:
        return None
    AXUIElementSetMessagingTimeout(focused, 0.05)
    error, values = AXUIElementCopyMultipleAttributeValues(
        focused, [kAXPositionAttribute, kAXSizeAttribute], kAXCopyMultipleAttributeOptionStopOnError, None,
    )
    if error or values is None or len(values) != 2:
        return None
    have_position, position = AXValueGetValue(values[0], kAXValueCGPointType, None)
    have_size, size = AXValueGetValue(values[1], kAXValueCGSizeType, None)
    if not (have_position and have_size):
        return None
    return (round(position.x), round(position.y), round(size.width), round(size.height))


def is_window_focused(window_id: int, owner_pid: int = 0, *,
                      detail: dict[str, int | str] | None = None) -> bool:
    """Optionally report the exact probe that rejected focus without querying AppKit twice."""
    def reject(cause: str) -> bool:
        if detail is not None:
            detail["focus_cause"] = cause
        return False

    frontmost = NSWorkspace.sharedWorkspace().frontmostApplication()
    if frontmost is None:
        return reject("front_app_missing")
    pid = int(frontmost.processIdentifier())
    if detail is not None:
        detail["front_pid"] = pid
    if owner_pid and owner_pid != pid:
        return reject("front_pid_mismatch")
    visible = visible_windows()
    windows = [window for window in visible if window.pid == pid]
    if not any(window.window_id == window_id for window in windows):
        same_id = any(window.window_id == window_id for window in visible)
        return reject("target_pid_mismatch" if same_id else "target_missing")
    if detail is not None:
        detail["front_window"] = windows[0].window_id
    if windows[0].window_id == window_id:
        return True
    bounds = _accessibility_focused_bounds(pid)
    if bounds is None:
        return reject("ax_focus_unavailable")
    matching_ids = [
        window.window_id for window in windows
        if (window.left, window.top, window.width, window.height) == bounds
    ]
    if detail is not None and len(matching_ids) == 1:
        detail["front_window"] = matching_ids[0]
    if matching_ids != [window_id]:
        return reject("owner_window_mismatch")
    return True


def activate_window(window_id: int) -> bool:
    window = window_by_id(window_id)
    if window is None:
        return False
    app = NSRunningApplication.runningApplicationWithProcessIdentifier_(window.pid)
    if app is None:
        return False
    if not app.isActive():
        app.activateWithOptions_(0)
    return is_window_focused(window.window_id, window.pid)
