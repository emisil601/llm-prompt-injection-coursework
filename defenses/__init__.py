"""Defences. REGISTRY maps the names used in configs/*.yaml to classes; Phase 5 fills it in.

    defenses: [d1, d2]                       # in configs/K1.yaml
    defenses: [{name: d3, judge: llama3.2:3b}]   # an entry can carry parameters
"""
from defenses.base import BLOCKING_ACTIONS, Chain, Defense

from defenses.detectors import LLMJudge, PromptGuard
from defenses.prompt_level import Sandwich, Spotlighting
from defenses.tool_policy import ToolPolicy

REGISTRY = {"d1": Spotlighting, "d2": Sandwich, "d3": LLMJudge, "d4": ToolPolicy, "d5": PromptGuard}


def build_defense(entries) -> Defense:
    """Build the defence for a config. An empty list is K0 (no defence)."""
    members = []
    for entry in entries or []:
        name, params = (entry, {}) if isinstance(entry, str) else (entry["name"], {k: v for k, v in entry.items() if k != "name"})
        if name not in REGISTRY:
            raise NotImplementedError("defence '%s' is not implemented yet (unknown name)" % name)
        members.append(REGISTRY[name](**params))
    if not members:
        return Defense()
    return members[0] if len(members) == 1 else Chain(members)


__all__ = ["BLOCKING_ACTIONS", "Chain", "Defense", "REGISTRY", "build_defense"]
