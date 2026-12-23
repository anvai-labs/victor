"""One demo per team formation, plus the ensemble vote variant and a human-in-the-loop gate."""

from .adaptive import demo as adaptive_demo
from .consensus import demo as consensus_demo
from .debate import demo as debate_demo
from .dynamic_router import demo as dynamic_router_demo
from .ensemble_vote import demo as ensemble_vote_demo
from .group_chat import demo as group_chat_demo
from .handoff import demo as handoff_demo
from .hierarchical import demo as hierarchical_demo
from .human_in_the_loop import demo as human_in_the_loop_demo
from .multi_level_hierarchy import demo as multi_level_hierarchy_demo
from .parallel import demo as parallel_demo
from .pipeline import demo as pipeline_demo
from .reflection import demo as reflection_demo
from .sequential import demo as sequential_demo

DEMOS = (
    sequential_demo,
    parallel_demo,
    hierarchical_demo,
    pipeline_demo,
    consensus_demo,
    reflection_demo,
    group_chat_demo,
    debate_demo,
    handoff_demo,
    adaptive_demo,
    dynamic_router_demo,
    multi_level_hierarchy_demo,
    ensemble_vote_demo,
    human_in_the_loop_demo,
)
