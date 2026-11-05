"""Portable entry points around the unchanged live-agent source snapshot.

No import starts collection, training, inference, or a scheduler. Callers supply
their own private, verified inputs and use a fresh process per variant.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import sys

from .live_testing import moira_native as agent
from .live_testing import native_source
from .live_testing.budget import Budget
from .live_testing.calendar import DEFAULT_CALENDAR, aware
from .live_testing.registry import TICKERS
from .live_testing.storage import digest, file_hash, read_json, write_private
from .transport import create_guarded_gateway

MODEL_IDS = ('moira2-top1','moira2-top3','moira2-top5')
MODEL_MODULE = 'moira_v2_native'
from .live_testing.memory_v2 import PROTOCOL_VERSION
MEMORY_PROTOCOL = PROTOCOL_VERSION
ROOT = Path(__file__).resolve().parent


def verify_sources():
    """Verify exported file bytes, without reading credentials or the network."""
    manifest = read_json(ROOT/'source_manifest.json')
    if manifest.get('schema') != 'moira.live-trading-source-export/1':
        raise RuntimeError('A valid exported source manifest is required')
    checked = 0
    for name, item in manifest['files'].items():
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or path.is_symlink() or file_hash(path) != item['sha256']:
            raise RuntimeError('An exported source file differs from its recorded version')
        checked += 1
    for name, expected in manifest.get('adapters_sha256', {}).items():
        path = (ROOT/name).resolve()
        if not path.is_relative_to(ROOT) or path.is_symlink() or file_hash(path) != expected:
            raise RuntimeError('An export adapter differs from its recorded version')
        checked += 1
    return {'source_commit':manifest['source_commit'], 'verified_files':checked}


def _check_loaded_namespaces(framework):
    for name, module in tuple(sys.modules.items()):
        if not any(name == prefix or name.startswith(prefix+'.') for prefix in ('llm','utils','strategies')):
            continue
        origins = [getattr(module, '__file__', None)]
        origins += list(getattr(module, '__path__', ()))
        origins = [Path(value).resolve() for value in origins if value]
        if not origins or any(not path.is_relative_to(framework) for path in origins):
            raise RuntimeError('A different llm/utils/strategies namespace is already loaded; use a fresh process for this export')


def check_native():
    """Reject a cached paper-experiment import instead of silently mixing code."""
    proof = verify_sources()
    framework = Path(os.environ.get('PAIR_TRADING_FIX_ROOT', str(ROOT/'frameworks/pair-trading-fix'))).resolve()
    _check_loaded_namespaces(framework)
    native_source.verify_native_root(framework)
    types = agent.native_types()
    _check_loaded_namespaces(framework)
    for component in (types.PolicyAgent, types.PairTradingLLM, types.StatArbPair):
        if not Path(inspect.getfile(component)).resolve().is_relative_to(framework):
            raise RuntimeError('A native class was imported from a different source checkout')
    return {**proof, 'native_commit':native_source.NATIVE_SHA, 'model_ids':list(MODEL_IDS)}


def _route(model_id):
    if model_id not in MODEL_IDS:
        raise ValueError('Use a model ID registered for this exported variant')
    check_native()
    return importlib.import_module('.live_testing.'+MODEL_MODULE, __package__)


def _checkpoint(prepared, model_id):
    if (prepared.get('status') != 'ready' or prepared.get('model') != 'gpt-4.1-mini'
            or prepared.get('model_id', model_id) != model_id
            or prepared.get('memory_policy_protocol') != MEMORY_PROTOCOL):
        raise ValueError('A genuine ready checkpoint for this model and memory protocol is required')
    prompt = prepared.get('prompt_memory', {}).get('active_prompt')
    if not isinstance(prompt, str) or hashlib.sha256(prompt.encode()).hexdigest() != prepared.get('frozen_prompt_sha256'):
        raise ValueError('The supplied frozen prompt failed its recorded hash')


def _private_directory(directory):
    path = Path(directory).resolve()
    repository = ROOT.parents[1]
    if path == repository or path.is_relative_to(repository):
        raise ValueError('Keep runtime inputs, prompts, checkpoints and credentials outside this source checkout')
    return path


def create_gateway(key, private_root):
    """Construct an explicit budgeted transport; construction makes no request."""
    root = _private_directory(private_root)
    return create_guarded_gateway(key, Budget(root), root/'api-audit')


def _model_directory(directory, gateway, model_id):
    target = _private_directory(directory)
    expected = Path(gateway.budget.root).resolve()/'models'/model_id
    if target != expected:
        raise ValueError('Live model state must use private_root/models/model_id to keep actual audit evidence connected')
    return target


def initialize(prepared, bundle, directory, gateway, *, model_id='moira2-top1', training_memory=None,
               training_completed_at=None, checkpoint_sha256=None):
    native = _route(model_id); _checkpoint(prepared, model_id)
    target = _model_directory(directory, gateway, model_id)
    scoped = gateway.scoped(model_id, 'inference', 'initialize')
    if MEMORY_PROTOCOL is None:
        return native.initialize(prepared, bundle, target, training_memory or (), scoped,
            model_id=model_id, scope='live')
    return native.initialize(prepared, bundle, target, training_bank=training_memory,
        gateway=scoped, model_id=model_id, scope='live',
        training_completed_at=training_completed_at, checkpoint_sha256=checkpoint_sha256)


def decide(observation, bundle, directory, gateway, *, model_id='moira2-top1'):
    """Only a reached release's 25-minute live window; no historical replay."""
    native = _route(model_id); target = _model_directory(directory, gateway, model_id)
    _checkpoint(read_json(target/'prepared.json', {}), model_id)
    at = aware(observation['timestamp']); instant = datetime.now(timezone.utc)
    DEFAULT_CALENDAR.action_window(at)
    if not at <= instant <= at+timedelta(minutes=25):
        raise ValueError('Outside this actual live release window; historical actions are not backfilled')
    return native.decide(observation, model_id, target, bundle,
        gateway.scoped(model_id, 'inference', observation['round_id']), asof=instant, replay=False)


def apply_feedback(record, bundle, directory, gateway, *, model_id='moira2-top1'):
    native = _route(model_id); target = _model_directory(directory, gateway, model_id)
    window = DEFAULT_CALENDAR.action_window(aware(record['release_at']))
    if (aware(record['entry_at']) != window.entry_at or aware(record['exit_at']) != window.exit_at
            or set(record['entry_prices']) != set(TICKERS) or set(record['exit_prices']) != set(TICKERS)):
        raise ValueError('Complete immutable valuations on the canonical next-two-node grid are required')
    scoped = gateway.scoped(model_id, 'inference', 'feedback:'+record['release_at'])
    if MEMORY_PROTOCOL is None:
        return native.apply_feedback(record, target, bundle, scoped, model_id)
    return native.apply_feedback(record, target, bundle, scoped, model_id, source_cutoff=window.exit_at)


def review_and_train(dataset, prepared, bundle, directory, gateway, *, live_state,
                     live_decisions, model_id='moira2-top1', max_cycles=8):
    """Produce isolated reviewed training artifacts; never install a live model.

    The production coordinator separately requires all four versions to pass
    before an atomic installation and subsequent operating-context refresh.
    """
    if type(max_cycles) is not int or not 1 <= max_cycles <= 8:
        raise ValueError('Each training invocation permits at most eight cycles')
    native = _route(model_id); _checkpoint(prepared, model_id)
    target = _private_directory(directory)
    from .live_testing.belief_review import review_weekly_beliefs
    scoped = gateway.scoped(model_id, 'training', 'weekly:'+dataset.training_at.isoformat())
    reviewed = review_weekly_beliefs(dataset, prepared, bundle, target/'belief-review', scoped,
        model_id, live_state=live_state, live_decisions=live_decisions)
    if (reviewed.get('status') != 'complete'
            or reviewed.get('checkpoint_sha256') != digest(reviewed.get('checkpoint'))):
        raise RuntimeError('Training requires a completed and verified belief review')
    result = native.train_week(dataset, reviewed['checkpoint'], bundle, target/'training',
        scoped, model_id, max_cycles=max_cycles)
    result['belief_review'] = {'report_sha256':digest(reviewed),
        'checkpoint_sha256':digest(reviewed['checkpoint']), 'completed_before_training':True}
    write_private(target/'training-result.json', result)
    return result
