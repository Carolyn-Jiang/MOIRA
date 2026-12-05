"""Offline tests for historical action records and separate execution scopes."""
from datetime import datetime, timedelta, timezone
import unittest
from zoneinfo import ZoneInfo

from ..live_testing.memory import MemoryUnit, Namespace

NY = ZoneInfo('America/New_York')
BASE = datetime(2026, 11, 25, 12, 30, tzinfo=NY)


def unit(key='a', *, exit_at=BASE, available_at=None, stock1='NVDA', stock2='GOOG', **changes):
    values = dict(unit_id=key, action_id='action-'+key, stock1=stock1, stock2=stock2, action='LS',
        decision_at=exit_at-timedelta(hours=2), entry_at=exit_at-timedelta(hours=1),
        exit_at=exit_at, available_at=available_at or exit_at+timedelta(minutes=1), actual_return=.02,
        counterfactual_returns={'LS': .02, 'SL': -.02, 'F': 0.}, reflection='One whole actual and counterfactual reflection.',
        entities=(stock1, stock2), provenance={'source_kind': 'synthetic-finalized-price-pair'})
    values.update(changes)
    return MemoryUnit(**values)


class MemoryTests(unittest.TestCase):
    def test_seed_requires_complete_settled_counterfactuals(self):
        with self.assertRaises(ValueError):
            unit(counterfactual_returns={'LS': .02})
        with self.assertRaises(ValueError):
            unit(actual_return=.03)
        with self.assertRaises(ValueError):
            unit(available_at=BASE-timedelta(minutes=1))
        self.assertEqual(unit().to_prompt()['exit_at'], BASE.astimezone(timezone.utc).isoformat())

    def test_training_and_live_scopes_are_explicit(self):
        for scope in ('live', 'training'):
            self.assertEqual(Namespace('moira', scope, 'test').scope, scope)
        with self.assertRaises(ValueError):
            Namespace('moira', '', 'test')


if __name__ == '__main__':
    unittest.main()
