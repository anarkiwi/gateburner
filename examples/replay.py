"""Profile Syncsummoner refits with python -m examples.replay ARCHIVE PROFILE."""

import argparse
from functools import partial
from pathlib import Path

import cv2
from syncsummoner import aesthetics
from syncsummoner.probe.archive import FrameArchive
from syncsummoner.probe.replay import replay
from threadpoolctl import threadpool_limits

from gateburner import ProcessPoolExecutor


def _initialize():
    cv2.setNumThreads(1)  # pylint: disable=no-member
    threadpool_limits(1)


def profiled(profile_dir):
    """Executor factory for replay's (archive, program) tasks."""
    return partial(
        ProcessPoolExecutor,
        profile_dir=profile_dir,
        initializer=_initialize,
        label=lambda _fn, args, _kwargs: args[1],
    )


def main():
    """Replay all committed programs, reporting the measurement count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--holds", type=Path)
    args = parser.parse_args()
    results = replay(
        FrameArchive(args.archive),
        analyzer=aesthetics,
        executor=profiled(args.profile),
        jobs=args.jobs,
        holds=args.holds,
        log=print,
    )
    for program, result in results.items():
        print(program, len(result.records))


if __name__ == "__main__":
    main()
