"""Replay only the GRPO training batches through the selected checkpoint. No training or test data access."""
import json
import random
import sys
from collections import Counter
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from part3.common import read, rows
from part3.rl_env import ACTIONS
from part3.simulator import starts, observe, transition


def normalize(returns):
    """Preserve the legacy calculation used to train rl_v1 and rl_v2."""
    spread = returns.std(dim=-1, keepdim=True, unbiased=False)
    return (returns - returns.mean(dim=-1, keepdim=True)) / spread.clamp_min(1.e-6)


def audit(folder):
    config = read(folder / 'grpo_config.json')
    last = read(folder / 'grpo_best.json')['step']
    batches = rows(folder / 'rollouts.jsonl')[:last]
    assert len(batches) == last
    states = list(starts('train'))
    random.Random(config['seed']).shuffle(states)
    n, g = config['prompts'], config['group']
    counts = {key: Counter() for key in ('first_explore_in_vague_or_blocked', 'early_step', 'path_with_early_step')}
    sample, flat_nonzero = [], []
    flat_count = 0
    for i, batch in enumerate(batches):
        rewards = torch.tensor(batch['returns'], dtype=torch.float32)
        advantages = normalize(rewards)
        for j, group in enumerate(batch['returns']):
            initial = states[n * i + j]
            assert observe(initial) == batch['initial'][j] and len(group) == g
            if len(set(group)) == 1:
                flat_count += 1
                if advantages[j].abs().max().item() > 0:
                    flat_nonzero.append(dict(batch=i + 1, group=j + 1, reward=group[0],
                                             advantage=advantages[j, 0].item()))
            for k, ret in enumerate(group):
                adv = advantages[j, k].item()
                sign = 'negative' if adv < -1e-6 else 'positive' if adv > 1e-6 else 'zero'
                actions = batch['actions'][j * g + k]
                state, total, early = initial, 0., 0
                for t, a in enumerate(actions):
                    state, reward, info = transition(state, a)
                    total += (config['gamma'] ** t) * reward
                    early += info['early']
                assert state.done and abs(total - ret) < 1e-5
                if initial.mode in ('blocked', 'vague') and ACTIONS[actions[0]] == 'explore':
                    counts['first_explore_in_vague_or_blocked'][sign] += 1
                if early:
                    counts['early_step'][sign] += early
                    counts['path_with_early_step'][sign] += 1
                if i == j == 0:
                    sample.append(dict(path=k + 1, actions=[ACTIONS[a] for a in actions],
                                       discounted_return=round(ret, 4), advantage=round(adv, 4), early_actions=early))
    return dict(checkpoint_batch=last, trajectories=last * n * g, counts=counts,
                flat_groups=flat_count, flat_nonzero=flat_nonzero, first_group=sample)


if __name__ == '__main__':
    print(json.dumps({v: audit(ROOT / 'results' / v) for v in ('rl_v1', 'rl_v2')}, indent=2))
