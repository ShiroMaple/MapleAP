"""Optional, local-only session accounting. No inputs, windows, or control API."""
from src.core.game_profiles import calibration_id, game_version, layout_for

HUD_SELECTIONS = frozenset(("mscw", "mscw_classic", "mscw_modern", "classic_cn"))


def earnings_config(selection, profile):
    """Only a profile's own reviewed HUD can feed the meter or the wallet."""
    if not isinstance(profile, dict) or not isinstance(selection, str) or selection not in HUD_SELECTIONS:
        return None
    from .reader import calibrated_layout
    cfg = profile.get("earnings")
    layout = profile.get("keyboard_layout")
    if (not calibrated_layout(cfg) or cfg["calibration"] != calibration_id(selection)
            or profile.get("profile_name") != cfg["calibration"]
            or profile.get("game_version") != game_version(selection)
            or layout_for(selection) not in (None, layout)
            or not isinstance(cfg.get("key_presets", []), list)
            or layout not in cfg.get("key_presets", [cfg["keyboard_layout"]])):
        return None
    if layout != cfg["keyboard_layout"]:
        # The overlay supplies its own preset. Active character overrides may
        # subsequently change these keys without changing any HUD pixels.
        bindings = profile.get("character_bindings")
        if (not isinstance(bindings, dict) or set(bindings) != {"attack", "jump"}
                or any(not isinstance(value, str) or not value.strip() for value in bindings.values())):
            return None
    if selection == "classic_cn":
        vision = profile.get("vision")
        anchors = vision.get("player_identity") if isinstance(vision, dict) else None
        if (isinstance(anchors, dict) and anchors.get("frame_size") == cfg.get("frame_size")
                and anchors.get("native_window_size") and anchors.get("client_offset")):
            # The desktop may capture the whole native window. Reuse the CN
            # client offsets without changing the shared profile or resizing.
            cfg = dict(cfg, window=anchors["native_window_size"], offset=anchors["client_offset"])
    return cfg
