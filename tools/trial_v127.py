"""V0.12.7 bundled monster poses, with V0.12.6 crowd combat unchanged."""
from functools import partial
from queue import SimpleQueue

from tools.trial_v126 import CrowdExecutor, CrowdPlatform, TailImages, main


class BundledPlatform(CrowdPlatform):
    version = "0.12.7"


def variant():
    strikes = SimpleQueue()
    return partial(BundledPlatform, strikes=strikes), partial(CrowdExecutor, strikes=strikes), TailImages


if __name__ == "__main__":
    main(variant=variant(), description=__doc__)
