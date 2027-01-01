"""CN attack parity, from the common desktop through guarded synthetic key-downs."""
from types import SimpleNamespace

import pytest

from src.vision.classic_player import PlayerPosition
from tests.test_classic_actuator import _make_actuator, _merged_profile, _wait_until
from tests.test_classic_modes import _args, TARGET, SPAN
from tests.test_classic_patrol import _make_cn_client
from tools import classic_session as session


def test_shared_controls_choose_direct_jump_takeover_and_layout(qapp, monkeypatch, tmp_path):
    from tests.test_classic_panel_v19 import _make_panel, _identity, _target
    host, panel, profile = _make_panel(qapp, monkeypatch, tmp_path)
    try:
        who = _identity("thief", job_text="飞侠")
        p = host.panel
        p.set_identity(who)
        assert panel.identify_job(who)
        p.job_picker.job_selected.emit("assassin")
        assert panel.identify_job(who)
        p.radio_execute.setChecked(True)
        cb = p._job_widgets["assassin"].cb_jump_basic
        assert cb.isChecked() and not cb.isHidden()

        def opts():
            argv = panel.build_args("execute", _target(), who)
            assert argv.count("--attack") == argv.count("--jump-key") == 1
            return session.validate_options(argv[1:], profile)[0]

        armed = opts()
        assert armed.skill_job == "assassin" and armed.jump_throw
        assert armed.low_trigger and armed.high_trigger and not armed.manual
        cb.click()
        direct = opts()
        assert not direct.jump_throw and direct.low_trigger == armed.low_trigger
        assert direct.attack == armed.attack
        panel.change_layout("modern")
        assert opts().attack == "q" and opts().jump_key == "space"
        panel.change_layout("classic")
        assert not opts().jump_throw
        cb.click()
        panel.manual = True
        assert opts().manual and not opts().jump_throw and opts().high_trigger
    finally:
        host.close()


@pytest.mark.parametrize("flags", [
    ("--manual", "--jump-throw"),
    ("--combat", "timed", "--attack", "a", "--jump-throw"),
    (*TARGET, "--jump-throw", "--jump-key", "f12"),
    (*TARGET, "--jump-throw", "--low-trigger", "v", "--high-trigger", "v"),
])
def test_invalid_jump_requests_rejected_before_capture(flags):
    with pytest.raises(ValueError):
        session.validate_options(_args(*flags), _merged_profile())


def _battle(monkeypatch, *, execute=True, jump=True, stationary=False):
    opts = [*TARGET, "--skip-aligned-turn", "--hp-key", "shift", "--hp-pct", "50"]
    if jump:
        opts.append("--jump-throw")
    if execute:
        opts.extend(["--low-trigger", "c", "--high-trigger", "v"])
    if stationary:
        opts.append("--stationary")
    else:
        opts.extend(["--predict-attacks", "--one-shot"])
    args, profile = session.validate_options(_args(*opts, execute=execute), _merged_profile())
    frame = _make_cn_client(profile)
    player = PlayerPosition(500, 400, .99)
    hits = [dict(species="slime", score=.95, box=[540, 335, 580, 400])]
    state = SimpleNamespace(hits=hits, point=SimpleNamespace(xy=(72, 60)), focused=True,
                            held=set(), fix="confirmed", player=player, facing="right")
    monkeypatch.setattr(session, "ClassicScene", lambda *_: SimpleNamespace(
        read=lambda _: (state.player, state.hits)))
    monkeypatch.setattr(session, "ClassicFacing", lambda *_: SimpleNamespace(
        read=lambda *_: state.facing, available=True))
    policy = session._RunPolicy(args, profile, "assassin", frame, None)
    act, obs, clock, keys = _make_actuator(
        profile=profile, execute=execute, hotkey_probe=lambda key: key in state.held,
        front_probe=lambda *_: state.focused)
    state.act, state.obs, state.keys, state.clock, state.policy = act, obs, keys, clock, policy
    assert act.step(frame, clock(), "wait", 90., 80.) == ("wait_ocr", None)
    assert _wait_until(lambda: act.warning_confirmed)
    assert not act.manual_trigger()
    state.rows = []

    def run(dt, *, hp=90., route=None, before_step=None):
        action, reason = route or (("wait", "stationary") if stationary else ("right", "patrol_right"))
        at = clock.advance(dt)
        row = {"frame": len(state.rows) + 1, "target": None}
        state.rows.append(row)
        policy.position_fusion.last = at
        policy.position_fusion.fix = SimpleNamespace(
            state=state.fix, located=True, visual=False, can_patrol=True, can_transfer=True)
        policy.measured = frame, state.player, state.hits
        action, reason = policy.choose(action, reason, hp, 80., at, frame, state.point,
                                       SPAN, row, trigger=act.manual_trigger())
        if before_step:
            before_step()
        token, stop = act.step(frame, at, action, hp, 80., valid_until=policy.macro_deadline)
        policy.feedback(token, act.last_tap[2] if act.last_tap else at)
        row.update(action=action, reason=reason, sent=token, stop=stop)
        return token
    state.run = run
    return state


@pytest.mark.parametrize("height,dy,delay", [("low", 0, .09), ("high", -20, .25)])
def test_automatic_jump_uses_feet_and_receipts(monkeypatch, height, dy, delay):
    b = _battle(monkeypatch)
    with b.act:
        b.hits[0]["box"][3] += dy
        assert b.run(.05) == "jump_" + height
        assert b.rows[-1]["throw_owner"] == "auto"
        assert b.policy.prediction.attacked == set()
        assert b.run(.03) == "wait"
        assert b.run(delay) == "attack"
        assert b.rows[-1]["throw_frame"] == b.rows[0]["frame"]
        assert b.policy.prediction.attacked == {1}
        assert b.run(.1) == "wait"
        assert [k for event, k in b.keys.events if event == "down"] == ["alt", "a"]
        assert not b.keys.held


@pytest.mark.parametrize("cancel", ["supply", "focus", "stop", "lost", "edge", "transfer", "late"])
def test_interrupt_aborts_jump_no_queued_attack(monkeypatch, cancel):
    b = _battle(monkeypatch)
    with b.act:
        assert b.run(.06) == "jump_low"
        if cancel == "supply":
            assert b.run(.09, hp=40.) == "potion_hp"
        elif cancel == "focus":
            b.focused = False
            assert b.run(.09) == "stop" and b.act.stop_reason == "focus"
        elif cancel == "stop":
            b.obs.set_reason("global_stop")
            assert b.run(.09) == "stop" and b.act.stop_reason == "global_stop"
        elif cancel == "transfer":
            assert b.run(.09, route=("wait", "transfer_settle")) == "wait"
        elif cancel == "late":
            assert b.run(.09, before_step=lambda: b.clock.advance(.38)) == "macro_expired"
        else:
            if cancel == "lost":
                b.fix = "map"
            else:
                b.point.xy = (SPAN.patrol_left, SPAN.y)
            assert b.run(.09) == "wait"
        assert not b.policy.throws.pending
        assert ("down", "a") not in b.keys.events and not b.keys.held


def test_direct_attack_still_accepts_physical_takeover(monkeypatch):
    b = _battle(monkeypatch, jump=False)
    with b.act:
        assert b.run(.06) == "attack"
        b.held.add("v")
        assert b.run(.1) == "wait"
        assert b.run(.73) == "jump_high"
        assert b.rows[-1]["throw_owner"] == "manual"
        assert b.run(.25) == "attack"
        assert [k for event, k in b.keys.events if event == "down"] == ["a", "alt", "a"]


def test_prediction_and_edge_do_not_authorize_takeoff(monkeypatch):
    b = _battle(monkeypatch)
    with b.act:
        b.point.xy = (SPAN.patrol_left, SPAN.y)
        assert b.run(.06) == "attack"
        for _ in range(3):
            assert b.run(.2) == "wait"
        b.hits = []
        assert b.run(.1) == "right"
        assert not any(k == "alt" for _, k in b.keys.events)


def test_read_only_two_phase_proposal_never_requires_input(monkeypatch):
    b = _battle(monkeypatch, execute=False, stationary=True)
    with b.act:
        assert b.run(.08) == "dry_jump_low"
        assert b.run(.09) == "dry_attack"
        assert b.keys is None and b.act.last_tap is None


def test_manual_held_low_repeats_from_actual_attack_then_release_resets(monkeypatch):
    args, profile = session.validate_options(
        _args("--manual", "--attack", "a", "--low-trigger", "c", "--high-trigger", "v"), _merged_profile())
    frame = _make_cn_client(profile)
    held = set()
    act, _, clock, keys = _make_actuator(profile=profile, hotkey_probe=lambda key: key in held)
    policy = session._RunPolicy(args, profile, "assassin", frame, None)
    # Only the warning scanner's periodic resampling is stubbed after startup.
    with act:
        assert act.step(frame, clock(), "wait", 90., 80.) == ("wait_ocr", None)
        assert _wait_until(lambda: act.warning_confirmed)
        monkeypatch.setattr(act._warning, "poll", lambda *_: (True, None))
        assert not act.manual_trigger()
        held.add("c")

        def step(dt):
            at = clock.advance(dt)
            action, _ = policy.choose("wait", "manual", 90., 80., at, frame, None, None, {},
                                       trigger=act.manual_trigger())
            token, stop = act.step(frame, at, action, 90., 80., valid_until=policy.macro_deadline)
            assert stop is None
            policy.feedback(token, act.last_tap[2] if act.last_tap else at)
            return token
        jumps, attacks = [], []
        for i in range(10):
            assert step(.625001 if i else .02) == "jump_low"
            jumps.append(act.last_tap[2])
            assert step(.075001) == "attack"
            attacks.append(act.last_tap[2])
        assert (jumps[-1] - jumps[0])/9 == pytest.approx(.70, abs=.00001)
        assert min(b-a for a, b in zip(attacks, attacks[1:])) >= .70
        held.clear()
        assert step(.1) == "wait"
        held.add("c")
        assert step(.53) == "wait"
        assert step(.18) == "jump_low"
        assert not keys.held
