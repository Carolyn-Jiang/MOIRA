"""Completed action records and isolated scopes for training and live trading."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from typing import Mapping


ACTIONS = frozenset({'LS', 'SL', 'F'})


def instant(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError('A timezone-aware timestamp is required')
    return value.astimezone(timezone.utc)


def number(value) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Finite numeric evidence is required')
    return float(value)


@dataclass(frozen=True)
class Namespace:
    version: str
    scope: str
    run_id: str

    def __post_init__(self):
        if self.scope not in {'training', 'live'} or not self.version.strip() or not self.run_id.strip():
            raise ValueError('Explicit version, training/live scope, and run ID are required')


@dataclass(frozen=True)
class MemoryUnit:
    unit_id: str
    action_id: str
    stock1: str
    stock2: str
    action: str
    decision_at: datetime
    entry_at: datetime
    exit_at: datetime
    available_at: datetime
    actual_return: float
    counterfactual_returns: Mapping[str, float]
    reflection: str
    entities: tuple[str, ...]
    provenance: Mapping[str, object]

    def __post_init__(self):
        if (not self.unit_id or not self.action_id or not self.stock1 or self.stock1 == self.stock2
                or not self.stock2 or self.action not in ACTIONS or not self.reflection.strip()):
            raise ValueError('One complete exited action and one whole reflection are required')
        for name in ('decision_at', 'entry_at', 'exit_at', 'available_at'):
            object.__setattr__(self, name, instant(getattr(self, name)))
        if not self.decision_at <= self.entry_at < self.exit_at <= self.available_at:
            raise ValueError('Counterfactual memory cannot precede its executed exit')
        if set(self.counterfactual_returns) != ACTIONS:
            raise ValueError('All three LS/SL/F counterfactual outcomes are required')
        outcomes = {key: number(value) for key, value in self.counterfactual_returns.items()}
        actual = number(self.actual_return)
        if not math.isclose(actual, outcomes[self.action], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('Actual outcome must match the executed action counterfactual')
        entities = tuple(sorted(set(self.entities)))
        if not {self.stock1, self.stock2}.issubset(entities):
            raise ValueError('Memory entity provenance must include both traded stocks')
        if not self.provenance: raise ValueError('Explicit source provenance is required')
        json.dumps(self.provenance, allow_nan=False)
        object.__setattr__(self, 'counterfactual_returns', outcomes)
        object.__setattr__(self, 'actual_return', actual)
        object.__setattr__(self, 'entities', entities)
        object.__setattr__(self, 'provenance', copy.deepcopy(dict(self.provenance)))

    def to_prompt(self) -> dict:
        return {'unit_id': self.unit_id, 'action_id': self.action_id,
            'stock1': self.stock1, 'stock2': self.stock2, 'action': self.action,
            **{key: getattr(self, key).isoformat() for key in ('decision_at', 'entry_at', 'exit_at', 'available_at')},
            'actual_return': self.actual_return, 'counterfactual_returns': dict(self.counterfactual_returns),
            'reflection': self.reflection, 'entities': list(self.entities), 'provenance': copy.deepcopy(self.provenance)}
