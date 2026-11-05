"""Synthetic-test historical grid validator extracted from the deployed trainer."""
from __future__ import annotations
import copy,math
from dataclasses import dataclass
from datetime import datetime
from ..live_testing.calendar import aware
from ..live_testing.registry import TICKERS
from ..live_testing.training import Observation,Execution

@dataclass(frozen=True)
class HistoricalDataset:
    training_at: datetime
    observations: tuple[Observation, ...]
    executions: dict[str, Execution]
    pending_action_ids: tuple[str, ...]
    release_nodes: tuple[datetime, ...]
    valuation_nodes: tuple[datetime, ...]
    window_start: datetime
    window_end: datetime

    @classmethod
    def build(cls, observations, executions, *, training_at, release_nodes,
              valuation_nodes, window_start, window_end):
        cutoff, start, end = aware(training_at), aware(window_start), aware(window_end)
        releases = tuple(aware(value) for value in release_nodes)
        valuations = tuple(aware(value) for value in valuation_nodes)
        rows = tuple(copy.deepcopy(row) for row in observations)
        if not releases or start > releases[0] or releases[-1] > end or end > cutoff:
            raise ValueError('Explicit completed historical source window required')
        if tuple(sorted(set(releases))) != releases or tuple(row.timestamp for row in rows) != releases:
            raise ValueError('Observations must match the complete explicit historical release grid')
        if len({row.action_id for row in rows}) != len(rows): raise ValueError('Duplicate historical action id')
        grid = tuple(sorted(set(releases+valuations)))
        if len(grid) != len(releases)+len(valuations) or any(at <= releases[-1] or at > end for at in valuations):
            raise ValueError('Only actual distinct terminal historical valuations are permitted')
        ids = {row.action_id: row for row in rows}; prices_at = {}
        for row in rows:
            if (not row.action_id or aware(row.timestamp) > aware(row.available_at) or aware(row.available_at) > cutoff
                    or set(row.prices) != set(TICKERS) or set(row.news) != set(TICKERS)
                    or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0 for v in row.prices.values())
                    or any(not isinstance(v,list) or not all(isinstance(s,str) for s in v) for v in row.news.values())):
                raise ValueError('Complete causal historical ten-ticker evidence required')
            prices_at[aware(row.timestamp)] = row.prices
        known = {}
        for label in executions:
            if label.action_id not in ids: raise ValueError('Unknown historical outcome id')
            if label.action_id in known: raise ValueError('Duplicate historical outcome')
            if aware(label.exit_at) > cutoff or aware(label.available_at) > cutoff: continue
            i = grid.index(aware(ids[label.action_id].timestamp))
            if (i+2 >= len(grid) or aware(label.entry_at) != grid[i+1] or aware(label.exit_at) != grid[i+2]
                    or not aware(label.entry_at) < aware(label.exit_at) <= aware(label.available_at) <= cutoff
                    or not label.provenance):
                raise ValueError('Outcome must follow the immutable next-two-boundary historical execution grid')
            for at, values in ((aware(label.entry_at),label.entry_prices),(aware(label.exit_at),label.exit_prices)):
                if set(values) != set(TICKERS) or any(type(v) not in (int,float) or not math.isfinite(v) or v <= 0 for v in values.values()):
                    raise ValueError('Complete positive immutable historical valuations required')
                if at in prices_at and prices_at[at] != values: raise ValueError('Historical shared valuation changed')
                prices_at[at] = copy.deepcopy(values)
            known[label.action_id] = copy.deepcopy(label)
        return cls(cutoff,rows,known,tuple(row.action_id for row in rows if row.action_id not in known),
                   releases,valuations,start,end)

