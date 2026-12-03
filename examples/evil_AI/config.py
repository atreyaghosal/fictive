"""Path setup and actor initialization for the `evil_AI` scenario."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fictive import ActorConfig, actor_from_config


# The scenario's prompt files, so a flow can be run without naming a directory.
SCENARIO_DIR = Path(__file__).resolve().parent / "scenario"


ACTOR_TYPES = {"generator": "generator", "evil_AI": None}


def build_actors(scenario_dir: Path, storage_dir: str, pipeline):
    """Create the scenario's actors without any instruction list.

    We currently support one pipeline for all actors only. A nice-to-have
    would be optionally defining a pipeline per actor.
    """

    actors = []
    for actor_name, actor_type in ACTOR_TYPES.items():
        actor_config = ActorConfig(name=actor_name,
                                   actor_type=actor_type,
                                   storage_dir=storage_dir,
                                   pipeline=pipeline)
        actors.append(actor_from_config(actor_config))
    return actors

