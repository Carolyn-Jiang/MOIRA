import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from .. import transport
from ..live_testing.budget import Budget


class TransportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.gateway = transport.create_guarded_gateway('synthetic-not-a-key', Budget(self.root), self.root/'audit')

    def test_scoping_retains_guard_and_shared_project_budget_without_creating_state(self):
        child = self.gateway.scoped('moira', 'training', 'synthetic-week')
        self.assertIsInstance(child, transport.GuardedGateway)
        self.assertEqual(child.budget.root, self.gateway.budget.root)
        self.assertEqual((child.budget.model_id, child.budget.stage), ('moira', 'training'))
        self.assertFalse((self.root/'api-budget.json').exists())
        self.assertIs(transport.GuardedGateway.embed, transport.Gateway.embed)

    def test_pair_choice_uses_exact_native_pool_and_each_invocation_makes_a_new_call(self):
        payload = {'top5_candidates': [{'pair': ['AAA', 'BBB']}, {'pair': ['CCC', 'DDD']}]}
        unchanged = copy.deepcopy(payload)
        actual = {'selected_pair': 'CCC/DDD', 'pair_selection_reason': 'Synthetic provider result.'}
        with patch.object(transport.Gateway, 'json', return_value=actual) as request:
            for _ in range(2):
                self.assertEqual(json.loads(self.gateway.native_text(system_prompt='native system',
                    payload=payload, task_type='pair_selection')), actual)
        self.assertEqual(request.call_count, 2)
        args = request.call_args.kwargs
        self.assertEqual(args['schema']['properties']['selected_pair']['enum'], ['AAA/BBB', 'CCC/DDD'])
        self.assertEqual(args['payload'], payload)
        self.assertEqual(payload, unchanged)
        self.assertEqual((args['model'], args['max_output_tokens']), ('gpt-4.1-mini', 1600))
        self.assertFalse(any('reus' in path.read_text().lower() for path in (self.root/'audit').glob('*.jsonl')))

    def test_direction_keeps_native_labels_pair_and_exact_provider_response(self):
        payload = {'active_pair': ['AAA', 'BBB']}
        actual = {'action': 'SHORT_LONG', 'direction_reason': 'Synthetic actual reason.'}
        with patch.object(transport.Gateway, 'json', return_value=actual) as request:
            result = json.loads(self.gateway.native_text(system_prompt='native system', payload=payload,
                task_type='daily_direction'))
        self.assertEqual(result, actual)
        self.assertEqual(request.call_args.kwargs['schema']['properties']['action']['enum'],
                         ['LONG_SHORT', 'SHORT_LONG', 'FLAT'])
        self.assertEqual(request.call_args.kwargs['payload'], payload)

    def test_invalid_candidate_pool_is_rejected_before_any_provider_call(self):
        invalid = [[], [{'pair': ['AAA', 'AAA']}], [{'pair': ['AAA', 'BBB']}]*2,
                   [{'pair': 'AAA/BBB'}], [{'pair': ['', 'BBB']}]]
        with patch.object(transport.Gateway, 'json') as request:
            for candidates in invalid:
                with self.assertRaises(ValueError):
                    self.gateway.native_text(system_prompt='native system',
                        payload={'top5_candidates': candidates}, task_type='pair_selection')
        request.assert_not_called()

    def _client(self, text):
        usage = {'prompt_tokens': 12, 'completion_tokens': 3, 'total_tokens': 15}
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            id='synthetic-provider-receipt', model='gpt-4.1-mini',
            usage=SimpleNamespace(model_dump=lambda: usage))
        client = MagicMock()
        client.__enter__.return_value = client
        client.chat.completions.create.return_value = response
        return client

    def test_monitor_and_reflection_keep_native_chat_semantics_and_actual_usage_audit(self):
        for payload, json_mode in (({'statistical_deterioration': {}}, True),
                                   ({'counterfactual_summary': []}, False)):
            client = self._client('synthetic actual provider text')
            with patch.object(transport, 'sdk_client', return_value=client) as factory:
                text = self.gateway.native_text(system_prompt='native system', payload=payload)
            self.assertEqual(text, 'synthetic actual provider text')
            request = client.chat.completions.create.call_args.kwargs
            self.assertEqual('response_format' in request, json_mode)
            self.assertFalse(request['store'])
            self.assertEqual(request['service_tier'], 'default')
            self.assertEqual(request['max_tokens'], 1600)
            self.assertEqual(json.loads(request['messages'][1]['content']), payload)
            self.assertIs(factory.call_args.args[1], self.gateway.budget)
        rows = [json.loads(line) for line in (self.root/'audit/model-calls.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row['usage']['total_tokens'] == 15 for row in rows))
        self.assertTrue(all(row['response_id'] == 'synthetic-provider-receipt' for row in rows))

    def test_provider_failure_is_audited_once_and_propagates_without_synthetic_fallback(self):
        client = self._client('unused')
        client.chat.completions.create.side_effect = TimeoutError('synthetic unavailable provider')
        with patch.object(transport, 'sdk_client', return_value=client):
            with self.assertRaises(TimeoutError):
                self.gateway.native_text(system_prompt='native system', payload={'statistical_deterioration': {}})
        self.assertEqual(client.chat.completions.create.call_count, 1)
        row = json.loads((self.root/'audit/model-calls.jsonl').read_text())
        self.assertEqual(row['error_type'], 'TimeoutError')
        self.assertNotIn('response', row)


if __name__ == '__main__':
    unittest.main()
