"""Agent-level lifecycle subset; deployment-controller tests remain upstream."""
import copy,unittest
from datetime import timedelta,timezone
from ..live_testing.accounting import new_book,record_decision
from ..live_testing.calendar import DEFAULT_CALENDAR as C
from ..live_testing.pair_lifecycle import (MOIRA_MODELS,PairLifecycleViolation,
    validate_pair_lifecycle,validate_book_pair_lifecycle,validate_next_pair)
from ..live_testing.registry import MODEL_IDS,TICKERS

def action(pair=('NVDA','GOOG'),label='LS'):return {'stock1':pair[0],'stock2':pair[1],'action':label}
def row(at,pair=('NVDA','GOOG'),label='LS'):return {'release_at':at.isoformat(),'action':action(pair,label)}

class PairLifecycleTests(unittest.TestCase):
    def test_each_moira_version_allows_first_choice_and_blocks_every_other_ordered_change_before_1530(self):
        for model in MOIRA_MODELS:
            first,second=C.release_nodes[:2];rows={first.isoformat():row(first)}
            self.assertEqual(validate_pair_lifecycle(model,rows)['checked_decisions'],1)
            for pair in [('META','MSFT'),('GOOG','NVDA')]:
                for label in ('LS','SL','F'):
                    candidate={**rows,second.isoformat():row(second,pair,label)};before=copy.deepcopy(candidate)
                    with self.subTest(model=model,pair=pair,label=label),self.assertRaises(PairLifecycleViolation):
                        validate_pair_lifecycle(model,candidate)
                    self.assertEqual(candidate,before)
            same={**rows,second.isoformat():row(second,label='SL')}
            self.assertEqual(validate_pair_lifecycle(model,same)['pair_changes'],0)

    def test_change_is_allowed_only_at_a_real_new_york_1530_release(self):
        first=C.release_nodes[0];last=C.release_nodes[5];rows={first.isoformat():row(first)}
        changed={**rows,last.isoformat():row(last,('META','MSFT'))}
        report=validate_pair_lifecycle('moira',changed)
        self.assertEqual(report['change_releases'],[last.isoformat()]);self.assertEqual(report['pair_changes'],1)
        # UTC 20:30 is the same authorized November NY 15:30 boundary.
        utc=last.astimezone(timezone.utc);changed={**rows,utc.isoformat():row(utc,('META','MSFT'))}
        self.assertEqual(validate_pair_lifecycle('moira',changed)['pair_changes'],1)
        for stamp in [last+timedelta(days=5),last+timedelta(seconds=1),C.valuation_nodes[-2],
                      next(at for at in C.release_nodes if at.date().isoformat()=='2026-11-27')+timedelta(hours=6)]:
            with self.subTest(stamp=stamp),self.assertRaises(PairLifecycleViolation):
                validate_pair_lifecycle('moira',{**rows,stamp.isoformat():row(stamp,('META','MSFT'))})

    def test_chronology_and_day_boundaries_cannot_hide_an_illegal_change(self):
        first=C.release_nodes[0];last=C.release_nodes[5];next_day=C.release_nodes[6]
        rows={next_day.isoformat():row(next_day,('AAPL','AMZN')),last.isoformat():row(last,('META','MSFT')),
              first.isoformat():row(first)}
        with self.assertRaises(PairLifecycleViolation):validate_pair_lifecycle('moira',rows)
        duplicate={first.isoformat():row(first),first.astimezone(timezone.utc).isoformat():row(first)}
        with self.assertRaises(PairLifecycleViolation):validate_pair_lifecycle('moira',duplicate)
        with self.assertRaises(PairLifecycleViolation):validate_pair_lifecycle('moira',{'bad':{'action':action()}})
        self.assertEqual(validate_pair_lifecycle('moira',{})['checked_decisions'],0)

    def test_book_guard_excludes_other_models_and_next_candidate_does_not_mutate_history(self):
        book=new_book(MODEL_IDS,TICKERS);first,second=C.release_nodes[:2]
        for at,pair in zip((first,second),[('NVDA','GOOG'),('META','MSFT')]):
            record_decision(book,'codex',at,action(pair),generated_at=at+timedelta(minutes=1),input_asof=at)
        report=validate_book_pair_lifecycle(book);self.assertEqual(set(report),set(MOIRA_MODELS))
        rows={first.isoformat():row(first)};before=copy.deepcopy(rows)
        with self.assertRaises(PairLifecycleViolation):validate_next_pair('moira',rows,second,action(('META','MSFT')))
        self.assertEqual(rows,before)
