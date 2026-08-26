# PPO repaired-terrain reference policy

This directory contains one curated state-observation PPO checkpoint from the
completed `repaired_terrain` 1.1.1 lap-time run. It is a reproducible example
policy, not a safety guarantee or an all-track performance claim.

The checkpoint at update 1,950 was selected instead of the final update 2,000
because it had the highest periodic deterministic return and a slightly lower
mean completed-lap time in a fresh replay. Only this pair is tracked; periodic
checkpoint history, W&B runtime files, and rollout chunks remain local artifacts.

## Files and compatibility

- `parameters.msgpack` contains the Flax actor/critic parameters.
- `parameters.msgpack.json` contains the required architecture, evaluation and
  environment configuration, plus all 88 observation-normalization moments.
- Both files are required. Omitting the JSON normalization state produces an
  invalid inference policy.
- Use the repository revision and `uv.lock` committed alongside this directory.
- The checkpoint is distributed under the repository's MIT license.

The checkpoint uses normalized two-dimensional steering/target-speed actions,
state observations, separate 128×128 actor and critic trunks, and deterministic
tanh-mean inference.

## Provenance

- Algorithm: PPO, update 1,950 of 2,000
- Training seed: 7; deterministic evaluation seed: 8
- Training transitions at this checkpoint: 63,897,600
- Track: `repaired_terrain` 1.1.1
- Track asset hash:
  `f795673e36520e8d1506861984d4d9bd6d6d526b424d1da4a4687a301a56bd76`
- Reward preset: lap-time focused with `speed_tracking=0`
- Source W&B run: `xlab-upenn/roboracer-sim/56zp5mkd`
- Fresh replay run: `run-20260825T230240729941-02b50af8`

Fresh deterministic 120-second evaluation:

- 7 completed laps; time-limit termination
- Return: 366.2654
- Credited reference progress: 442.938 m
- Distance traveled: 456.344 m
- Completed lap times: 18.48, 15.26, 15.10, 15.16, 15.42, 15.26, 15.20 s
- Mean completed-lap time: 15.697 s; best lap: 15.100 s
- 0 collisions, 0 rollovers, and 60 off-road frames out of 6,001

The final update-2,000 policy achieved a slightly faster single lap of 14.94 s,
but its mean completed-lap time was 15.717 s and its return was lower. This
selection favors repeatable full-session performance over one fastest lap.

## Evaluate and replay

Run from the repository root:

```bash
uv run --locked --extra training --extra viewer \
  python examples/evaluate_ppo_checkpoint.py \
  --checkpoint examples/pretrained/ppo_repaired_terrain_v1_1_1_laptime_seed7 \
  --replay-root artifacts/pretrained_policy_rollouts \
  --max-steps 6000 \
  --seed 8 \
  --policy-name ppo-repaired-terrain-v1.1.1-best

uv run --locked --extra viewer roboracer-viewer \
  --root artifacts/pretrained_policy_rollouts
```

## Integrity

```text
81ed369c7ab262ba94fe3170a56d9a267b308eee716e52999aefa9c9d36c915f  parameters.msgpack
4a81f5ac4b3aee968b43cb4ad68ff5ce6ccb5bb97186eda2e672937e6314962c  parameters.msgpack.json
```
