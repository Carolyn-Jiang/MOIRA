"""Portable, budgeted native Moira transport with no saved-response replay.

This public adapter extracts only the new-request branch of the production
native output guard. Strategy, memory and training remain in ``live_testing``.
Importing this module never reads a key, constructs a client or makes a request.
"""
from __future__ import annotations

import json

from .live_testing.llm import Gateway, sdk_client
from .live_testing.storage import append_private, digest, now

MODEL = 'gpt-4.1-mini'


def enum_selection_schema(payload):
    candidates = payload.get('top5_candidates')
    if not isinstance(candidates, list) or not candidates:
        raise ValueError('Exact nonempty native candidate pool required')
    pairs = []
    for row in candidates:
        pair = row.get('pair') if isinstance(row, dict) else None
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(not isinstance(leg, str) or not leg.strip() for leg in pair)
                or pair[0] == pair[1]):
            raise ValueError('Each native candidate needs two distinct named legs')
        pairs.append('/'.join(pair))
    if len(set(pairs)) != len(pairs):
        raise ValueError('Exact nonempty native candidate pool required')
    return {'type': 'object', 'properties': {
        'selected_pair': {'type': 'string', 'enum': pairs},
        'pair_selection_reason': {'type': 'string'}},
        'required': ['selected_pair', 'pair_selection_reason'], 'additionalProperties': False}


def enum_direction_schema():
    return {'type': 'object', 'properties': {
        'action': {'type': 'string', 'enum': ['LONG_SHORT', 'SHORT_LONG', 'FLAT']},
        'direction_reason': {'type': 'string'}},
        'required': ['action', 'direction_reason'], 'additionalProperties': False}


class GuardedGateway(Gateway):
    """One genuine budgeted request per invocation; no implicit retries/fallback."""

    def scoped(self, model_id, stage='inference', event_id=None):
        return type(self)(self.key, self.budget.scoped(model_id, stage, event_id), self.audit_dir)

    def native_text(self, *, system_prompt, payload, task_type=None):
        if task_type == 'pair_selection':
            result = super().json(model=MODEL, payload=payload,
                instructions=system_prompt+'\nMANDATORY STRUCTURAL CONSTRAINT: Choose exactly ONE of the candidate pair strings supplied in top5_candidates. The response schema enumerates the only permitted pairs. Never select another pair or a previously held pair omitted from this pool. This changes output validation only; use the same supplied evidence.',
                schema=enum_selection_schema(payload), name='native_pair_selection_exact_candidates',
                max_output_tokens=1600)
            append_private(self.audit_dir/'native-guard.jsonl', {
                'mode': 'new_real_enum_constrained_native_selection',
                'payload_sha256': digest(payload), 'actual_returned_at': now(), 'model': MODEL})
            return json.dumps(result)
        if task_type == 'daily_direction':
            result = super().json(model=MODEL, payload=payload,
                instructions=system_prompt+'\nMANDATORY STRUCTURAL CONSTRAINT: Return exactly one native action label LONG_SHORT, SHORT_LONG or FLAT as enumerated in the schema. Keep the supplied active pair fixed. No synonyms or alternative action names are permitted.',
                schema=enum_direction_schema(), name='native_direction_exact_actions', max_output_tokens=1600)
            append_private(self.audit_dir/'native-guard.jsonl', {
                'mode': 'new_real_enum_constrained_native_direction',
                'payload_sha256': digest(payload), 'actual_returned_at': now(), 'model': MODEL})
            return json.dumps(result)
        started = now()
        audit = {'started_at': started, 'model_id': self.budget.model_id, 'stage': self.budget.stage,
            'event_id': self.budget.event_id, 'requested_model': MODEL, 'payload': payload,
            'payload_sha256': digest(payload), 'instructions': system_prompt, 'task_type': task_type}
        try:
            request = {'model': MODEL, 'store': False, 'service_tier': 'default', 'max_tokens': 1600,
                'messages': [{'role': 'system', 'content': system_prompt},
                             {'role': 'user', 'content': json.dumps(payload)}]}
            if 'counterfactual_summary' not in payload:
                request['response_format'] = {'type': 'json_object'}
            with sdk_client(self.key, self.budget, 'native_monitor_or_reflection') as client:
                response = client.chat.completions.create(**request)
            text = response.choices[0].message.content
            audit.update(generated_at=now(), response_id=response.id, response_model=response.model,
                usage=response.usage.model_dump() if response.usage else None, response=text)
            return text
        except Exception as error:
            audit.update(generated_at=now(), error_type=type(error).__name__)
            raise
        finally:
            append_private(self.audit_dir/'model-calls.jsonl', audit)


def create_guarded_gateway(key, budget, audit_dir):
    return GuardedGateway(key, budget, audit_dir)
