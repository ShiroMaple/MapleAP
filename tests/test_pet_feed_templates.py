"""Pet selection, client isolation and both offline consumption paths."""
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.core.config import config
from src.core.template_library import PET_HUNGRY, TemplateLibrary
from src.decision import runtime_bindings as bindings
from src.decision.loadout import resolve
from src.decision.patrol_options import apply_support_options
from tests.test_patrol_support_flags import _combat_row, _make_executor


@pytest.fixture
def library(tmp_path, monkeypatch):
    lib = TemplateLibrary(root=tmp_path / "release", user_root=tmp_path / "local")
    monkeypatch.setattr(bindings, "TemplateLibrary", lambda: lib)
    return lib


def _profile(selection="mscw_classic", job="assassin"):
    profile = config.profile_data(selection)
    attack = "jump+" + profile["keybindings"]["attack"] if job == "assassin" else None
    return resolve(profile, job, None, execute=True, attack_key=attack)


def _pose(library, client="mscw", shape=(18, 16)):
    image = np.random.default_rng(9).integers(0, 256, shape, dtype=np.uint8)
    ok, data = cv2.imencode(".png", image)
    assert ok
    row = library.add_pose(client, PET_HUNGRY, "pet", "hungry.png", data.tobytes(), source="simulated")
    return image, row["poses"][0]


def _activate(library, client="mscw", **kwargs):
    image, pose = _pose(library, client, **kwargs)
    library.set_status(client, PET_HUNGRY, "pet", "verified", evidence="simulated")
    library.set_active_pet_hunger(client, "pet", pose["sha256"])
    return image, pose


def test_only_explicit_activation_in_same_client_can_replace_builtin(library):
    base = _profile()
    modern = _profile("mscw_modern")
    _activate(library, "classic_cn")
    assert bindings.pet_template_source(base) == "builtin"
    _, pose = _pose(library)
    assert bindings.pet_template_source(base) == "builtin"
    library.set_status("mscw", PET_HUNGRY, "pet", "verified", evidence="simulated")
    assert bindings.pet_template_source(base) == "builtin"
    library.set_active_pet_hunger("mscw", "pet", pose["sha256"])
    assert bindings.pet_template_source(base) == bindings.pet_template_source(modern) == "local"
    assert bindings.pet_template_source(dict(base, game_version="classic_cn")) == "none"
    library.set_active_pet_hunger("mscw", "pet", None)
    assert bindings.pet_template_source(base) == "builtin"


@pytest.mark.parametrize("stationary", [False, True])
def test_local_pet_is_loaded_once_and_feeds_via_the_real_pipeline(library, monkeypatch, stationary):
    image, _ = _activate(library)
    base = _profile()
    saved = deepcopy(base)
    configured = bindings.apply_runtime_bindings(base, pet_food_key="6")
    pipeline, actuator, keys, _ = _make_executor(configured, stationary=stationary)
    assert base == saved
    monkeypatch.setattr(library, "active_pet_hunger", lambda *_: pytest.fail("per-frame disk read"))
    assert not pipeline.pet.observe(image, 9.5)
    assert not pipeline.pet.observe(image, 9.51)
    assert pipeline.pet.observe(image[:, ::-1], 10.)
    row = _combat_row(hungry=pipeline.pet.pending(10.))
    actuator.latest = row
    assert actuator.apply(row, 10., 90.) == "pet_food"
    assert keys.down == keys.up == ["6"]
    pipeline.pet.sent(10.)
    assert not pipeline.pet.observe(image, 11.)


def test_profile_shared_pet_requires_explicit_run_binding(library):
    image, _ = _activate(library)
    base = _profile(job="magician")
    assert bindings.pet_template_source(base) == "local"
    assert "pet_food" not in base["keybindings"]
    with pytest.raises(ValueError, match="disabled"):
        bindings.load_pet_feed(base)
    shared = bindings.apply_runtime_bindings(base, pet_food_key=bindings.desktop_pet(base)["key"])
    feed = bindings.load_pet_feed(shared)
    assert not feed.observe(image, 0.)
    assert feed.observe(image, 1.)


@pytest.mark.parametrize("fault", ["digest", "oversize"])
def test_invalid_activation_never_silently_feeds_using_another_pet(library, fault):
    base = _profile()
    radius, _ = bindings.configured_pet(base)["radius"]
    _, pose = _activate(library, shape=(10, 2 * radius + 1 if fault == "oversize" else 20))
    if fault == "digest":
        Path(pose["path"]).write_bytes(b"bad")
    assert bindings.pet_template_source(base) == "none"
    assert not bindings.desktop_pet(base)
    assert bindings.configured_pet(base)["key"]
    with pytest.raises(ValueError, match="饥饿模板"):
        bindings.load_pet_feed(base)
    with pytest.raises(ValueError, match="饥饿模板"):
        bindings.apply_runtime_bindings(base, pet_food_key="6")
    pipeline, *_ = _make_executor(apply_support_options(base, no_pet_food=True))
    assert pipeline.food is None and not hasattr(pipeline, "pet")


def test_local_activation_works_when_builtin_image_is_missing(library, monkeypatch, tmp_path):
    profile = _profile()
    monkeypatch.setattr(bindings, "pet_template", lambda *_: tmp_path / "missing.png")
    assert bindings.pet_template_source(profile) == "none"
    assert bindings.configured_pet(profile)
    _activate(library)
    assert bindings.pet_template_source(profile) == "local"

def test_packaged_pet_is_a_local_candidate_and_preserves_selection(library):
    _activate(library)
    before = library.active_pet_hunger("mscw")
    library.import_pet_candidates("classic_cn")
    assert not library.entries("classic_cn")
    library.import_pet_candidates("mscw")
    row = next(e for e in library.entries("mscw") if e["id"] == "little_white_yeti")
    assert row["status"] == "candidate" and len(row["poses"]) == 1
    library.set_status("mscw", PET_HUNGRY, row["id"], "disabled")
    library.import_pet_candidates("mscw")
    current = next(e for e in library.entries("mscw") if e["id"] == row["id"])
    assert current["status"] == "disabled" and current["poses"] == row["poses"]
    assert library.active_pet_hunger("mscw") == before
