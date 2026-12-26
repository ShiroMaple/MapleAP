"""Unified patrol and stationary CLI. Keep the existing module name for saved commands."""
from src.decision.patrol_options import apply_support_options, configure_run
from src.version import __version__
from tools import trial_v111 as runner
from tools.patrol_handoff import StartupHandoff
from tools.patrol_macros import AssistedInput
from tools.trial_v14 import (
    DEFAULT_SECONDS,
    PriorityExecutor,
    StationaryExecutor as BaseStationaryExecutor,
    StationaryPlatform as BaseStationaryPlatform,
    stationary_variant as base_stationary_variant,
    variant as base_variant,
)
from tools.trial_v141 import MemoryPlatform


class _RunOptions:
    """Apply the CLI defaults to offline consumers of either factory as well."""
    version = __version__
    _stationary_run = False

    def __init__(self, profile, *args, **kwargs):
        opts = profile.get("loadout", {})
        prepared = configure_run(
            profile,
            predict_attacks=opts.get("predict_attacks", False),
            one_shot=opts.get("one_shot", False),
            stationary=self._stationary_run,
        )
        prepared = apply_support_options(
            prepared,
            disabled_buffs=opts.get("disabled_buffs", ()),
            no_pet_food=opts.get("no_pet_food", False),
        )
        if prepared["loadout"]["no_pet_food"]:
            prepared["loadout"]["character"].pop("pet_food", None)
        super().__init__(prepared, *args, **kwargs)


class Platform(_RunOptions, MemoryPlatform):
    pass


class StationaryPlatform(_RunOptions, BaseStationaryPlatform):
    _stationary_run = True


class PatrolExecutor(AssistedInput, PriorityExecutor):
    pass


class StationaryExecutor(AssistedInput, BaseStationaryExecutor):
    pass


def variant(platform_class=Platform):
    return base_variant(platform_class, executor_class=PatrolExecutor)


def stationary_variant(platform_class=StationaryPlatform):
    return base_stationary_variant(platform_class, executor_class=StationaryExecutor)


def main(*, observer=None):
    extra = {} if observer is None else {"observer": observer}
    try:
        runner.main(
            variant=variant(),
            stationary_variant=stationary_variant(),
            description=__doc__,
            custom_trial=True,
            floor_strategy=True,
            default_seconds=DEFAULT_SECONDS,
            integrated=True,
            **extra,
        )
    except StartupHandoff as transition:
        if observer is None:
            raise
        reason = observer.stop_reason() or transition.reason
        observer.event("stopping", reason=reason)
        observer.event("final", reason=reason, elapsed=0, support=transition.support)


if __name__ == "__main__":
    main()
