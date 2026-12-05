import copy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from .. import api
from ..live_testing import belief_review
from ..live_testing.storage import digest


class ExportAPITests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.model=api.MODEL_IDS[0]
        self.directory=self.root/'models'/self.model
        self.gateway=Mock();self.gateway.budget=SimpleNamespace(root=self.root)
        self.gateway.scoped.return_value=self.gateway
        text='Synthetic frozen instruction, never a real trained checkpoint.'
        self.checkpoint={'status':'ready','model':'gpt-4.1-mini','model_id':self.model,
            'prompt_memory':{'active_prompt':text},'frozen_prompt_sha256':hashlib.sha256(text.encode()).hexdigest()}
        if api.MEMORY_PROTOCOL:self.checkpoint['memory_policy_protocol']=api.MEMORY_PROTOCOL

    def test_actual_source_and_export_adapter_hashes_are_verified(self):
        result=api.verify_sources()
        self.assertEqual(len(result['source_manifest_sha256']),64)
        self.assertGreater(result['verified_files'],15)

    def test_foreign_cached_paper_namespace_is_rejected_before_native_import(self):
        wrong=SimpleNamespace(__file__='/synthetic-other-project/llm/__init__.py')
        with patch.dict(sys.modules,{'llm':wrong}),patch.object(api.native_source,'verify_native_root') as native:
            with self.assertRaisesRegex(RuntimeError,'fresh process'):api.check_native()
        native.assert_not_called()

    def test_foreign_model_checkpoint_and_private_directory_are_rejected(self):
        with self.assertRaises(ValueError):api._route('finmem')
        changed=copy.deepcopy(self.checkpoint);changed['frozen_prompt_sha256']='0'*64
        with self.assertRaises(ValueError):api._checkpoint(changed,self.model)
        with self.assertRaises(ValueError):api._private_directory(api.ROOT/'private')
        with self.assertRaises(ValueError):api._model_directory(self.root/'unconnected',self.gateway,self.model)

    def test_late_decision_never_calls_a_native_model_or_replays_an_action(self):
        native=Mock()
        class Later(datetime):
            @classmethod
            def now(cls,tz=None):return datetime(2026,11,2,20,tzinfo=timezone.utc)
        observation={'timestamp':'2026-11-02T09:30:00-05:00','round_id':'synthetic-action'}
        with patch.object(api,'_route',return_value=native),patch.object(api,'read_json',return_value=self.checkpoint),patch.object(api,'datetime',Later):
            with self.assertRaisesRegex(ValueError,'not backfilled'):
                api.decide(observation,{},self.directory,self.gateway,model_id=self.model)
        native.decide.assert_not_called();self.gateway.scoped.assert_not_called()

    def test_review_is_verified_before_training_and_never_installs_live_state(self):
        order=[];native=Mock()
        reviewed={'status':'complete','checkpoint':self.checkpoint,'checkpoint_sha256':digest(self.checkpoint)}
        def review(*args,**kwargs):order.append('review');return copy.deepcopy(reviewed)
        native.train_week.side_effect=lambda *a,**kw:(order.append('train') or {'checkpoint':copy.deepcopy(self.checkpoint)})
        data=SimpleNamespace(training_at=datetime(2026,11,9,13,tzinfo=timezone.utc))
        with patch.object(api,'_route',return_value=native),patch.object(belief_review,'review_weekly_beliefs',side_effect=review):
            result=api.review_and_train(data,self.checkpoint,{},self.root/'training',self.gateway,
                live_state={},live_decisions={},model_id=self.model,max_cycles=8)
        self.assertEqual(order,['review','train'])
        self.assertTrue(result['belief_review']['completed_before_training'])
        self.assertEqual(native.train_week.call_args.kwargs['max_cycles'],8)
        self.assertFalse(self.directory.exists())

    def test_incomplete_review_and_excess_cycles_never_start_training(self):
        data=SimpleNamespace(training_at=datetime(2026,11,9,13,tzinfo=timezone.utc));native=Mock()
        with patch.object(api,'_route',return_value=native),patch.object(belief_review,'review_weekly_beliefs',return_value={'status':'pending'}):
            with self.assertRaises(RuntimeError):api.review_and_train(data,self.checkpoint,{},self.root/'training',self.gateway,live_state={},live_decisions={},model_id=self.model)
        native.train_week.assert_not_called()
        with patch.object(api,'_route') as route:
            with self.assertRaises(ValueError):api.review_and_train(data,self.checkpoint,{},self.root/'training',self.gateway,live_state={},live_decisions={},model_id=self.model,max_cycles=9)
        route.assert_not_called()


if __name__=='__main__':unittest.main()
