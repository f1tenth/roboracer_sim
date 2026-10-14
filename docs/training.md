# State-policy training

The PPO and SAC examples use the functional MJX state environment. PPO collects
one rollout from every world with `lax.scan`, then optimizes shuffled
minibatches. Environment worlds remain independent through `vmap`.

## PPO conditioning

PPO maintains running mean and population variance for every observation
feature. A single frozen snapshot of those moments is used throughout each
rollout, including terminal-observation bootstrapping; the snapshot is updated
only after collection. This avoids changing the policy input transform midway
through an on-policy batch. Deterministic evaluation uses the final training
moments.

The main msgpack checkpoint remains a parameter-only Flax checkpoint for
compatibility with `load_checkpoint`. Its neighboring JSON metadata file stores
the normalization count, mean, variance, epsilon, and clipping threshold. Use
`load_ppo_checkpoint` when restoring a PPO policy so inference cannot silently
omit its observation transform:

```python
from roboracer_sim.training import load_ppo_checkpoint, normalize_observation

restored = load_ppo_checkpoint("artifacts/ppo/parameters.msgpack", target_params)
observation = normalize_observation(
    observation,
    restored.observation_normalization,
    epsilon=restored.observation_normalization_epsilon,
    clip=restored.observation_clip,
)
action_mean, _, value = model.apply({"params": restored.params}, observation)
```

The actor and critic use separate trunks by default. `initial_log_std` controls
the initial tanh-Gaussian exploration scale. Both choices are configurable;
`--shared-actor-critic` is useful only for compact comparisons.

## Training and evaluation resets

PPO uses separate static environment instances for rollout collection and
evaluation. Training defaults to `road_randomized` resets: every autoreset
samples a continuous reference-line phase, a bounded usable-corridor lateral
offset, and a bounded road-frame heading error. Periodic evaluation, final
evaluation, and replay export instead use authored spawn index zero with XY and
yaw noise disabled. Consequently, evaluation always begins at the same start
pose even while the training batch covers the full circuit.

The two environments must have matching observation and action sizes, normalized
action mode, control timestep, and track identity/version/hash. PPO validates
these invariants before compiling. Checkpoint metadata retains the training
configuration under the backwards-compatible `environment` key and records both
roles under `environments.training` and `environments.evaluation`.

Programmatic callers can supply the fixed environment explicitly:

```python
result = train_ppo(
    training_env,
    training_config,
    evaluation_env=evaluation_env,
    checkpoint_path="artifacts/ppo",
    replay_root="artifacts/rollouts",
)
```

## Pure-pursuit replay baseline

The deterministic Rock Garden V2 control baseline follows the map's connected
boulder-avoidance path, chooses the smoother side of the loose-rock climb, and
uses physical steering-angle/target-speed actions. It runs the same MJX vehicle,
surface physics, ordered checkpoints, lap counter, and replay recorder as a
learned state policy:

```bash
env CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  uv run --locked --no-sync python examples/run_pure_pursuit.py \
  --replay-root artifacts/rollouts
uv run --locked --no-sync roboracer-viewer \
  --root artifacts/rollouts --host 0.0.0.0 --port 8765
```

This is a controller and replay sanity baseline only. Its state-aware actions
are marked `training_data=false` in the rollout manifest and are not consumed
by PPO, behavior cloning, demonstrations, or a scripted-policy training path.

## Repaired-terrain run

For a real run, select a horizon appropriate to 50 Hz control. The following is
a reasonable first tuning run, not a guarantee of convergence:

```bash
env CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  uv run --locked --extra cuda --extra training --extra viewer --extra wandb \
  python examples/train_ppo.py \
  --track repaired_terrain \
  --reset-mode road_randomized \
  --reset-reference-fraction-start 0 \
  --reset-reference-fraction-span 1 \
  --reset-lateral-offset-fraction-range -0.35 0.35 \
  --reset-heading-error-range -0.20 0.20 \
  --minimum-target-speed 0 \
  --maximum-target-speed 6 \
  --reward-preset laptime \
  --seed 7 \
  --num-envs 256 \
  --rollout-steps 128 \
  --updates 2000 \
  --update-epochs 4 \
  --num-minibatches 8 \
  --learning-rate 3e-4 \
  --value-coefficient 0.2 \
  --gamma 0.999 \
  --gae-lambda 0.97 \
  --initial-log-std -0.8 \
  --evaluation-steps 6000 \
  --evaluate-every 50 \
  --progress-every 5 \
  --wandb-project roboracer-sim \
  --wandb-run-name repaired-terrain-ppo \
  --checkpoint artifacts/ppo_repaired \
  --replay-root artifacts/rollouts
```

Use a smaller number of updates for a pipeline smoke test. Lap convergence
should be judged with full-session deterministic evaluations over several
independent training seeds, not rollout mean reward alone.

Use `--reset-mode authored` for a training-reset ablation. This does not alter
evaluation: it remains pinned to authored spawn zero with no pose noise.

The `repaired_terrain` 1.1.1 reference profile ranges from about 3.19 m/s in
the tightest bend to 5.47 m/s on the fastest sections. Target speed is part of
the state observation and lookahead profile. The general-purpose `default`
reward also penalizes deviation from it. The explicit `laptime` preset used
above sets `speed_tracking=0`: the profile remains available as context, but it
does not become a reward-imposed pace ceiling. Valid faster laps, forward
reference progress, and the safety terms determine the return instead.

A vehicle maximum below the map's minimum still flattens the observed profile
and hard-limits the commanded speed: for example, a 3 m/s cap makes every target
exactly 3 m/s and is useful only for a short dynamics or pipeline smoke test.
The 6 m/s setting above keeps the complete map profile representable without
placing its 5.47 m/s peak at the tanh action boundary. This is pure RL
configuration; it does not use demonstrations or a scripted policy. The PPO
CLI keeps `--reward-preset default` as its backward-compatible default, so use
`--reward-preset laptime` explicitly for lap-time optimization runs.

## Live metrics

The progress callback and W&B receive a record after every update. It includes
policy/value losses, entropy, approximate KL, PPO clip fraction, action
saturation and per-control action means, rollout reward and done fraction,
value explained variance, credited progress, road speed and reference errors,
lap completions, safety-event rates, every decomposed reward term, environment
steps, elapsed time, and the current learning rate. Periodic evaluation adds
deterministic return, completed laps, episode steps, signed distance along the
reference line, final absolute lateral and heading errors, and a numeric
termination-reason code. The console renders that code as its reason label.
Negative evaluation distance deliberately remains visible when motion is
backward. W&B is disabled unless `--wandb-project` is provided; when enabled,
one run stays open and logs throughout training.

Learning-rate annealing is enabled by default and reaches
`final_learning_rate_fraction` at the end of all optimizer steps. Disable it
with `--no-anneal-learning-rate`. Observation normalization can similarly be
disabled for ablation with `--no-normalize-observations`.

## Curated reference checkpoint

The repository includes one deliberately small checkpoint pair at
[`examples/pretrained/ppo_repaired_terrain_v1_1_1_laptime_seed7`](../examples/pretrained/ppo_repaired_terrain_v1_1_1_laptime_seed7/README.md).
It is update 1,950 from the completed configuration above, selected by
full-session deterministic return and mean lap time. Its model card records the
track hash, training and evaluation seeds, normalization state, replay metrics,
integrity hashes, and the command needed to reproduce a browser replay.

Do not commit an entire training directory: periodic checkpoints, local W&B
state, and rollout chunks belong under ignored `artifacts/` and `wandb/` paths.
