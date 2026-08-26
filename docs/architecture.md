# Architecture and test matrix

## Runtime boundary

One frozen `EnvConfig` fixes backend, model structure, observation shapes,
track, control rate, and episode/reward semantics before compilation.

```text
EnvConfig + TrackSpec
        |
      make()
       / \
MJX state  Warp vision
jit(vmap)  native nworld
       \   /
 EnvState / StepInfo / reward and lap semantics
        |
optional atomic RolloutWriter -> local FastAPI + Three.js replay
```

`MjxRacingEnv` is functional: its object contains static model/track data while
each lane's mutable `mjx.Data` and task counters live in `EnvState`. `reset(key)`
and `step(key, state, action)` can therefore be closed over by `jit`, `vmap`, and
`lax.scan`. There is no implicit reset. `AutoResetWrapper` is a training adapter
that returns a fresh state only after exposing the terminal observation, state,
step telemetry, and lap summary in `AutoResetInfo`.

`WarpVisionBatchEnv` is intentionally imperative. MuJoCo-Warp allocates all
worlds together with `nworld=batch_size`; its state and observations have a
leading batch dimension and actions must be `(batch_size, 2)`. Wrapping it in
`jax.vmap` would create the wrong abstraction and is unsupported.

## Model and task invariants

- MuJoCo angle units are radians and physics advances at 2 ms.
- Contact uses pyramidal friction cones across native MuJoCo, MJX, and Warp.
  This avoids the undefined zero-norm JVP in MJX's inactive elliptic-contact
  constraint rows and keeps grounded action-to-observation/reward tangents
  finite.
- Visual cylindrical wheels do not contact terrain in MJX. Capsule proxies are
  the backend-safe collision geometry; the visual wheel mesh remains unchanged.
- The vehicle scene is generated around one reusable vehicle definition and one
  static `TrackSpec`.
- Surface labels are sampled under each wheel. Their traction scale changes the
  corresponding wheel collision friction while rolling resistance applies a
  force at that wheel; split surfaces can therefore produce asymmetric grip,
  drag, and yaw moments. MJX builds a per-step dynamic friction model and Warp
  uses its native per-world model-parameter rows. The same labels drive
  off-track telemetry, reward, and grace-period termination.
- The physical heightfield is the sole terrain collision geometry. A closely
  aligned, non-colliding UV mesh carries albedo into native and Warp cameras,
  since Warp heightfield ray hits do not expose usable texture coordinates.
- Reference projection uses terrain-aligned tangent/lateral/up frames and a
  continuity-constrained wrapped local segment window. A failed continuity
  check cannot commit a new branch, and finite motion beyond the configured
  plausible-step bound is terminal rather than reward-bearing.
- Checkpoints and the start line are finite directed gates. Only the next ordered
  checkpoint can advance. Reverse crossings and start-line oscillation cannot
  increment a lap; a premature forward start crossing starts a fresh attempt.
- Default episodes are 120-second timed sessions and can contain multiple laps.
  Lap-time reward is emitted only for a valid completion. Collision and rollover
  penalties dominate the largest one-step progress/lap shaping combination.

## Observation and telemetry contract

With the default five lookahead distances the state observation has 88 float
elements:

| Group | Shape | Frame/meaning |
| --- | ---: | --- |
| Linear velocity | 3 | vehicle body frame |
| Angular velocity | 3 | vehicle body frame |
| Gravity direction | 3 | vehicle body frame |
| Bounded joint positions | 7 | steering command, steering, suspension |
| Joint rates | 11 | steering command, steering, suspension, wheel angular rates |
| Previous action | 2 | canonical normalized controls, independent of input mode |
| Reference features | 14 | periodic phase, road-frame pose/velocity errors, reachable target speed, projection validity |
| 3D lookahead | `3 × len(distances)` | reference points relative to the body |
| Lookahead profile | `6 × len(distances)` | curvature, grade, bank, left/right widths, reachable target speed |

World position and orientation are state variables but are not part of the
default policy observation. `StepInfo` is fixed-shape and includes separate
termination/truncation flags and reason codes, safety events, surface state,
projected/physical/credited progress, continuity validity, road-frame errors,
track/target speed, off-road wheel fraction, slip, lap count and
current/last/best lap times, plus all signed reward components. Authored target
speeds are clipped to the configured vehicle command limit before observation
and reward calculation, so speed-tracking error is always reachable.

Warp observations use `VisionObservation`: optional `(B,H,W,3)` RGB `uint8`,
optional `(B,H,W,1)` metric depth `float32`, and optional `(B,15)`
proprioception. Rendering uses the configured first-person camera.

## Test matrix

The default Python 3.13 CPU workflow validates packaging, lint, native MuJoCo,
MJX conversion, track bundles, deterministic reset, scalar versus
`jit(vmap(...))`, independent lanes/actions, functional autoreset, lap gates,
reward safety, rollout atomicity/schema, replay HTTP endpoints, a locked
TypeScript/Vite frontend build, browser control contracts, real headless
Chromium playback acceptance, and short training
updates. Expensive batch/scan and learning-curve checks use the `slow` marker.
The smooth action mapping and a real grounded MJX action-to-observation/reward
step have finite, non-zero forward-mode JVP coverage; task rewards also have
component-level checks. Full-step reverse-mode differentiation remains outside
the public contract because JAX's dynamic solver loop is not reverse-mode
differentiable.

The `NVIDIA CUDA 13` workflow is manual because GitHub-hosted Linux runners do
not expose a suitable GPU. A labeled self-hosted runner validates MuJoCo-Warp
multiworld isolation and RGB/depth/RGB-D rendering at 64 and 128 pixels. An
optional workflow input also runs MJX at 256 and 1,024 lanes. These checks assert
shape, isolation, completion, and finite outputs—not hardware-specific timing.
