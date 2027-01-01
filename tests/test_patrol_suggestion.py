"""Offline single-platform previews. All generated surfaces are synthetic."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.decision.patrol_bounds import MiniSample, validate_bounds
from src.vision.patrol_suggestion import Suggestion, suggest_patrol_bounds


PROFILES = Path(__file__).resolve().parents[1] / "config" / "profiles"
PROFILE = "mscw_classic"


@pytest.fixture(scope="module")
def cfg():
    profile = yaml.safe_load((PROFILES / "mscw.yaml").read_text(encoding="utf8"))
    result = profile["patrol_suggestion"]
    assert result["calibration"] == profile["profile_name"] == PROFILE
    assert result["keyboard_layout"] == profile["keyboard_layout"]
    return result


@pytest.fixture(scope="module")
def options():
    profile = yaml.safe_load((PROFILES / "mscw.yaml").read_text(encoding="utf8"))
    job = yaml.safe_load((PROFILES / PROFILE / "jobs" / "assassin.yaml").read_text(encoding="utf8"))
    return dict(job["patrol_bounds"], pixels_per_minimap_px=profile["vision"]["camera"]["pixels_per_minimap_px"])


def _marker(crop, x, y, cfg):
    r = cfg["core_radius"]
    crop[y-r:y+r+1, x-r:x+r+1] = cfg["core_bgr_max"]


def _scene(cfg, *, where=75, rise=0, gap=None, high=False, fill=0):
    crop = np.full((175, 160, 3), fill, np.uint8)
    y = cfg["header_height"] + 30
    _marker(crop, where, y, cfg)
    base = y + cfg["foot_offsets"][0]
    # Only the ledge rises. A vertical cliff has no connecting columns.
    for x in range(25, 126):
        row = base + (rise if high and x >= 95 else 0)
        if not high:
            row += int(np.sign(rise)) * min(abs(rise), max(0, x - 95))
        if x != gap:
            crop[row, x] = 100
    return MiniSample(crop, (where + 0.5, y + 0.5), np.ones((5, 5), dtype=np.float32))


def test_preview_is_read_only_and_excludes_markers_and_scenery(cfg, options):
    first = _scene(cfg, where=65)
    shifted = _scene(cfg, where=87)
    # A moving camera alters the scenery visible through the minimap.
    shifted.crop[:cfg["header_height"]] = 194
    shifted.crop[-20:] = 194
    shifted.crop[shifted.crop == 0] = 6
    initial = first.crop.copy()
    before = deepcopy((cfg, options))
    first.crop.flags.writeable = False
    a = suggest_patrol_bounds(PROFILE, first, options, cfg)
    b = suggest_patrol_bounds(PROFILE, shifted, options, cfg)
    assert a == b and a.reason == "suggested"
    assert (cfg, options) == before and np.array_equal(first.crop, initial)
    bounds = a.bounds
    assert bounds.left == a.path[0][0] == 25.5 + cfg["inset_each_side"]
    assert bounds.right == a.path[-1][0] == 125.5 - cfg["inset_each_side"]
    assert bounds.left < bounds.patrol_left < bounds.patrol_right < bounds.right
    assert bounds.y == first.xy[1] < a.path[0][1]
    assert bounds.height_tolerance == options["same_layer_y_px"]
    assert bounds.tolerance == options["default_tolerance_px"]
    validate_bounds(first, bounds, options)
    validate_bounds(shifted, bounds, options)


@pytest.mark.parametrize("rise", [-4, 3])
def test_visible_ramp_is_contiguous_in_both_directions(cfg, options, rise):
    s = _scene(cfg, rise=rise)
    result = suggest_patrol_bounds(PROFILE, s, options, cfg)
    assert result.reason == "suggested"
    assert result.path[-1][1] - result.path[0][1] == rise
    for (x, y), (u, v) in zip(result.path, result.path[1:]):
        assert u == x + 1
        assert abs(v - y) <= cfg["max_vertical_step"]
    validate_bounds(s, result.bounds, options)


def test_never_bridge_a_one_pixel_gap_a_vertical_cliff_or_excessive_rise(cfg, options):
    for s in (_scene(cfg, gap=94), _scene(cfg, rise=4, high=True)):
        result = suggest_patrol_bounds(PROFILE, s, options, cfg)
        assert result.reason == "suggested"
        assert all(x < 95 for x, _ in result.path)
        assert result.bounds.right < 95
    tall = _scene(cfg, rise=12)
    result = suggest_patrol_bounds(PROFILE, tall, options, cfg)
    assert result.reason == "suggested"
    assert result.bounds.right < 107
    assert result.bounds.height_tolerance == options["same_layer_y_px"]
    assert max(y for _, y in result.path) - result.path[0][1] <= options["same_layer_y_px"]


def test_weak_and_occluded_edges_never_extend_the_path(cfg, options):
    sample = _scene(cfg)
    row = int(sample.xy[1]) + cfg["foot_offsets"][0]
    sample.crop[row, 96:103] = cfg["lip_range"][0]
    sample.crop[row, 42:51] = 255
    preview = suggest_patrol_bounds(PROFILE, sample, options, cfg)
    assert preview.reason == "suggested"
    assert preview.bounds.left > 50 and preview.bounds.right < 96


@pytest.mark.parametrize("problem,reason", [
    ("gap", "no_support"), ("bright", "no_support"), ("blank", "no_support"),
    ("above", "no_support"), ("near_gap", "too_narrow"), ("low", "ambiguous_support"),
    ("moved", "marker_uncertain"), ("duplicate", "marker_uncertain"),
    ("edge", "marker_uncertain"), ("missing", "marker_uncertain"),
    ("signature", "invalid_sample"), ("coords", "invalid_sample"), ("format", "invalid_sample"),
])
def test_ambiguity_and_missing_evidence_never_fall_back_to_whole_map(cfg, options, problem, reason):
    sample = _scene(cfg, where=cfg["border_width"] if problem == "edge" else 75,
                    gap={"gap": 75, "near_gap": 78}.get(problem),
                    fill=105 if problem == "bright" else 0)
    x, y = map(int, sample.xy)
    if problem == "blank":
        sample.crop[y+cfg["foot_offsets"][0]:] = 0
    elif problem == "above":
        sample.crop[y+cfg["foot_offsets"][0]:] = 0
        sample.crop[y+cfg["foot_offsets"][1]+6, 25:126] = 100
    elif problem == "low":
        sample.crop[y+cfg["foot_offsets"][1]+cfg["ambiguous_below_px"], 25:126] = 100
    elif problem == "moved":
        sample.xy = (x+10.5, y+0.5)
    elif problem == "duplicate":
        _marker(sample.crop, x+21, y, cfg)
    elif problem == "missing":
        sample.crop[y, x] = 0
    elif problem == "signature":
        sample.signature.fill(0)
    elif problem == "coords":
        sample.xy = (float("nan"), y)
    elif problem == "format":
        sample.crop = sample.crop.astype(np.float64)
    assert suggest_patrol_bounds(PROFILE, sample, options, cfg) == Suggestion(reason)


def test_profile_and_bounds_settings_are_never_substituted(cfg, options):
    sample = _scene(cfg)
    cn = yaml.safe_load((PROFILES / "classic_cn.yaml").read_text(encoding="utf8"))
    for profile, conf in (
        ("classic_cn", cn.get("patrol_suggestion")), ("classic_cn", cfg),
        ("mscw_modern", cfg), (PROFILE, None), (PROFILE, {}), (PROFILE, dict(cfg, keyboard_layout="modern")),
        (PROFILE, dict(cfg, calibration="classic_cn")), (PROFILE, dict(cfg, underside_rows=[0, 0])),
        (PROFILE, dict(cfg, marker_radius=0)), (PROFILE, dict(cfg, foot_offsets=[float("inf"), 3])),
    ):
        assert suggest_patrol_bounds(profile, sample, options, conf) == Suggestion("unsupported_profile")
    for bad in (None, {}, dict(options, same_layer_y_px=float("nan")),
                dict(options, default_tolerance_px=options["max_tolerance_px"]+1),
                dict(options, max_height_tolerance_px=0)):
        assert suggest_patrol_bounds(PROFILE, sample, bad, cfg) == Suggestion("bounds_invalid")

def test_editor_suggestion_is_separate_from_initial_and_saved_bounds(monkeypatch, cfg, options):
    from tools import patrol_bounds_editor as editor
    from src.decision.patrol_bounds import Bounds

    image = _scene(cfg)
    saved = Bounds(39., 92., image.xy[1], 2.)
    monkeypatch.setattr(editor, "load_bounds", lambda *args: saved)
    settings = dict(options, editor_suggestion=cfg)
    session = editor.PatrolBoundsEditorSession(PROFILE, "example", image, settings)
    data = session._build_state_payload()
    assert data["suggestion"]["bounds"]["left"] < data["initial_bounds"]["left"] == saved.left
    assert data["suggestion"]["path"] and data["suggestion"]["reason"] == "suggested"
    assert session._saved_bounds is None and session._saved_path is None
    assert "editor_suggestion" not in session.settings and "editor_suggestion" not in data["settings"]
    base = editor.PatrolBoundsEditorSession(PROFILE, "example", image, options)
    assert base._build_state_payload()["suggestion"] is None


def test_only_calibrated_single_platform_editor_gets_suggestions(cfg):
    from tools.patrol_setup import route_settings, PatrolSetup

    base = yaml.safe_load((PROFILES / "mscw.yaml").read_text(encoding="utf8"))
    job = yaml.safe_load((PROFILES / PROFILE / "jobs" / "assassin.yaml").read_text(encoding="utf8"))
    base["loadout"] = {"job": job}
    options = route_settings(base, "same")
    assert options["editor_suggestion"] == cfg
    setup = PatrolSetup(PROFILE, "example", options)
    assert "editor_suggestion" not in setup.options and setup.suggestion == cfg
    for alternative in (dict(base, keyboard_layout="modern"), dict(base, game_version="classic_cn"),
                        dict(base, profile_name="unknown")):
        assert "editor_suggestion" not in route_settings(alternative, "same")
    assert "editor_suggestion" not in route_settings(base, "paired")
    assert route_settings(base, "same", stationary=True) is None


def _editor_session(monkeypatch, cfg, options, *, saved=False, gap=False, preview=True):
    from tools import patrol_bounds_editor as editor
    from src.decision.patrol_bounds import Bounds

    image = _scene(cfg, gap=75 if gap else None)
    previous = Bounds(39.125, 92., image.xy[1] - 1, 2.) if saved else None
    monkeypatch.setattr(editor, "load_bounds", lambda *args: previous)
    stored = []

    def save(profile, character, sample, bounds, settings, *, replace_current):
        assert replace_current and sample is image and "editor_suggestion" not in settings
        stored.append(bounds)
        return Path("not-written.json")

    monkeypatch.setattr(editor, "save_bounds", save)
    settings = dict(options, editor_suggestion=cfg) if preview else options
    session = editor.PatrolBoundsEditorSession(PROFILE, "fixture", image, settings)
    return session, stored


def _submit(session, payload):
    class Handler:
        def _send_json(self, status, body):
            self.result = (status, body)

    handler = Handler()
    session._handle_save(handler, payload)
    return handler.result


def _review(state, payload, source):
    return dict(id=state["review_id"], y=payload["y"], **{
        key: {"value": payload[key], "source": source} for key in ("left", "right")
    })


@pytest.mark.parametrize("preview", [False, True])
def test_draft_needs_two_explicit_choices_even_when_geometrically_valid(monkeypatch, cfg, options, preview):
    session, stored = _editor_session(monkeypatch, cfg, options, gap=True, preview=preview)
    data = session._build_state_payload()
    if preview:
        assert data["suggestion"]["bounds"] is None
    payload = dict(data["draft"], y=data["player"]["y"], tolerance=2)
    assert _submit(session, payload)[0] == 400
    assert _submit(session, dict(payload, left=payload["left"] - 1))[0] == 400
    checked = _review(data, payload, "manual")
    for invalid in (
        None, {}, dict(checked, id="previous-session"), dict(checked, y=0),
        dict(checked, left=None), dict(checked, right={"value": False, "source": "manual"}),
        dict(checked, left=dict(checked["left"], value=payload["left"] - 1)),
        dict(checked, left=dict(checked["left"], source="unknown")),
        dict(checked, right=dict(checked["right"], source="suggestion")),
        dict(checked, left=dict(checked["left"], source="saved")),
    ):
        assert _submit(session, dict(payload, review=invalid))[0] == 400
    assert _submit(session, dict(payload, left=10**700))[0] == 400
    assert not stored and session._saved_bounds is None
    assert _submit(session, dict(payload, review=checked))[0] == 200
    assert len(stored) == 1 and session.wait(0) == stored[0]
    assert _submit(session, dict(payload, review=checked))[0] == 409
    assert len(stored) == 1


def test_suggestion_source_cannot_be_used_for_other_coordinates_or_sessions(monkeypatch, cfg, options):
    old, _ = _editor_session(monkeypatch, cfg, options)
    session, stored = _editor_session(monkeypatch, cfg, options)
    data = session._build_state_payload()
    payload = data["suggestion"]["bounds"]
    assert _submit(session, payload)[0] == 400
    assert _submit(session, dict(payload, review=_review(old._build_state_payload(), payload, "suggestion")))[0] == 400
    changed = dict(payload, left=payload["left"] - 1)
    checked = _review(data, changed, "suggestion")
    assert _submit(session, dict(changed, review=checked))[0] == 400
    assert not stored and session._saved_bounds is None
    checked["left"]["source"] = "manual"
    assert _submit(session, dict(changed, review=checked))[0] == 200
    assert session.wait(0).left == changed["left"]


def test_saved_source_must_match_original_height_and_exact_values(monkeypatch, cfg, options):
    session, stored = _editor_session(monkeypatch, cfg, options, saved=True)
    data = session._build_state_payload()
    assert data["draft"] is None
    before = data["initial_bounds"]
    for wrong in (dict(before, left=39.12), dict(before, y=data["player"]["y"])):
        assert _submit(session, dict(wrong, review=_review(data, wrong, "saved")))[0] == 400
    assert not stored
    assert _submit(session, dict(before, review=_review(data, before, "saved")))[0] == 200
    assert stored == [session.initial_bounds]


# Execute the editor's actual inline script without a browser, DOM library, network,
# user profiles or client process. Only /api/save requests are returned to Python.
_EDITOR_JS = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const {page, data, scenario, language} = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const script = page.split("<script>")[1].split("</script>")[0];
const saved = [];
const noOp = () => {};
const canvas = new Proxy({}, {get(t,k) {return t[k] ?? noOp;}});
const nodes = {};
function element(id, dataset = {}) {
  const events = {};
  return {id, dataset, style: {}, value: "", classList: {toggle: noOp},
    addEventListener(k, cb) {events[k] = cb;},
    emit(type, extra = {}) {
      return events[type]({type, target: this, preventDefault: noOp, ...extra});
    },
    getContext() {return canvas;},
    getBoundingClientRect() {return {top:0,left:0,width:700,height:650};},
    setPointerCapture: noOp, releasePointerCapture: noOp};
}
for (const [tag, id] of page.split("<script>")[0].matchAll(/<[^>]*\bid="([^"]+)"[^>]*>/g)) {
  nodes[id] = Object.assign(element(id), {disabled:/\bdisabled\b/.test(tag), checked:/\bchecked\b/.test(tag)});
}
const $ = id => {assert.ok(nodes[id], id); return nodes[id];};
const loading = {nodeValue:"新建标定"};
const document = {
  title:"单平台巡航边界标定", documentElement: {}, body: {},
  getElementById:$,
  querySelectorAll(q) {
    if (q === "[data-nudge]") return [nudge];
    return [];
  },
  createTreeWalker() {
    const rest = [loading];
    return {nextNode: () => rest.pop()};
  },
};
const nudge = element("nudge", {nudge:"left:-1"});
const window = Object.assign(element("window"), {location:{search:"?token=fixture"}});
let image;
class Image {
  constructor() {image = this; this.naturalWidth = data.width; this.naturalHeight = data.height;}
}
const fetch = async (url, options) => {
  if (url === "/api/state") return {ok:true,json:async () => data};
  if (url === "/api/cancel") return {ok:true};
  assert.equal(url, "/api/save");
  saved.push(JSON.parse(options.body));
  return {ok:true,json:async () => ({ok:true,bounds:saved.at(-1)})};
};
function shortcut() {
  let prevented = false;
  window.emit("keydown",{ctrlKey:true,key:"s",preventDefault:() => {prevented = true;}});
  assert.ok(prevented);
}
function blocked() {
  assert.equal($("saveBtn").disabled, true);
  shortcut();
  $("saveBtn").emit("click");
  assert.equal(saved.length, 0);
}
function check(id, checked = true) {
  const node = $(id);
  assert.ok(!node.disabled);
  node.checked = checked;
  node.emit("change");
}
function input(id, value) {
  $(id).value = value;
  $(id).emit("input");
}
const tick = () => new Promise(resolve => setImmediate(resolve));
(async () => {
  data.language = language;
  vm.runInNewContext(script, {URLSearchParams, document, window, fetch, Image, NodeFilter:{SHOW_TEXT:4}});
  shortcut(); // Before /api/state resolves.
  await tick();
  assert.ok(image);
  assert.ok($("useSuggestion").disabled);
  blocked();  // Response arrived but image is not decoded.
  if (scenario === "wrongSize") image.naturalWidth++;
  image.onload();
  if (scenario === "wrongSize") {
    blocked();
    return;
  }
  assert.equal(document.documentElement.lang, language.replace("_","-"));
  assert.equal(loading.nodeValue, {zh_CN:"新建标定",zh_TW:"新增標定",en_US:"New bounds"}[language]);
  if (scenario === "saved") {
    assert.equal($("saveBtn").disabled, false);
    assert.equal(Number($("inputLeft").value), data.initial_bounds.left);
    check("rebaseY");
    blocked();
    $("useSuggestion").emit("click");
    assert.equal(Number($("inputLeft").value), data.suggestion.bounds.left);
    check("rebaseY", false);
    blocked();
    $("resetBtn").emit("click");
    assert.equal(Number($("inputLeft").value), data.initial_bounds.left);
  } else {
    blocked();
    const note = $("selectionNote").textContent;
    assert.ok(note.includes({zh_CN:"分别勾选", zh_TW:"分別勾選", en_US:"tick its box"}[language]),note);
    if (scenario === "suggested") {
      assert.equal(Number($("inputLeft").value), data.draft.left);
      assert.ok(!$("useSuggestion").disabled);
      $("useSuggestion").emit("click");
      assert.equal(saved.length, 0);
      assert.equal(Number($("inputLeft").value), data.suggestion.bounds.left);
      $("resetBtn").emit("click");
      blocked();
      $("useSuggestion").emit("click");
      nudge.emit("click");
    } else {
      assert.ok($("useSuggestion").disabled);
      $("useSuggestion").emit("click");
      $("restoreDefaultBtn").emit("click");
      blocked();
      check("confirmLeft");
      blocked();
      check("confirmRight");
      assert.equal($("saveBtn").disabled, false);
      check("confirmRight", false);
      blocked();
      $("resetBtn").emit("click");
      blocked();
      assert.equal($("confirmLeft").checked,false);
      input("inputRight", "110");
      blocked();
      if (scenario === "drag") {
        const c = $("minimapCanvas");
        const pointer = {button:0,pointerId:5,clientX:41*c.width/data.width,clientY:20};
        c.emit("pointerdown", pointer);
        blocked();
        c.emit("pointercancel",pointer);
        blocked();
        c.emit("pointerdown",{...pointer,clientX:pointer.clientX-8});
        c.emit("pointerup",pointer);
      } else {
        check("confirmLeft");
      }
      assert.equal($("saveBtn").disabled, false);
      input("inputPatrolRight", $("inputPatrolLeft").value);
      blocked();
      $("restoreDefaultBtn").emit("click");
      assert.equal($("saveBtn").disabled, false);
      input("inputTol", "");
      blocked();
      input("inputRight", "111");
      assert.equal($("inputTol").value, "");
      blocked();
      input("inputTol", "2");
      input("inputRight", "");
      blocked();
      input("inputRight", "112");
    }
  }
  assert.equal(saved.length, 0);
  assert.equal($("saveBtn").disabled, false);
  if (scenario === "cancelled") {
    await $("cancelBtn").emit("click");
    blocked();
    return;
  }
  shortcut();
  shortcut();
  await tick();
  shortcut();
  assert.equal(saved.length, 1);
  assert.equal($("saveBtn").disabled, true);
})().then(() => process.stdout.write(JSON.stringify(saved))).catch(err => {
  console.error(err);process.exitCode = 1;
});
"""


@pytest.mark.parametrize(("scenario", "language"), [
    ("manual", "zh_CN"), ("drag", "zh_TW"), ("suggested", "en_US"),
    ("saved", "en_US"), ("cancelled", "zh_CN"), ("wrongSize", "zh_TW"),
])
def test_real_editor_script_only_posts_reviewed_bounds(monkeypatch, cfg, options, scenario, language):
    import json
    import shutil
    import subprocess

    from tools.patrol_bounds_editor import _HTML_PATH

    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js required to simulate the inline editor")
    session, stored = _editor_session(
        monkeypatch, cfg, options, saved=scenario == "saved", gap=scenario not in ("saved", "suggested"),
        preview=scenario != "drag",
    )
    data = session._build_state_payload()
    script_input = dict(page=_HTML_PATH.read_text(encoding="utf8"), data=data, scenario=scenario, language=language)
    result = subprocess.run([node, "-e", _EDITOR_JS], input=json.dumps(script_input),
                            text=True, encoding="utf8", capture_output=True, timeout=10)
    assert result.returncode == 0, result.stderr
    saved = json.loads(result.stdout)
    if scenario in ("cancelled", "wrongSize"):
        assert not saved and not stored
        return
    payload, = saved
    assert _submit(session, payload)[0] == 200
    assert stored == [session.wait(0)]
    if scenario == "saved":
        assert stored[0].left == 39.125 and stored[0].y == data["initial_bounds"]["y"]
    elif scenario == "suggested":
        assert stored[0].left == data["suggestion"]["bounds"]["left"] - 1
        assert stored[0].right == data["suggestion"]["bounds"]["right"]
    else:
        assert stored[0].right == 112
