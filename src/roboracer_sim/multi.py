"""Several cars on one track in one physics world, so they can collide.

:class:`MultiCarWorld` steps every car together in MuJoCo's native engine, in
a scene holding the track and one copy of the vehicle per car. Each car also
keeps the ordinary single-car :class:`~roboracer_sim.envs.mjx.MjxEnv` state
(laps, checkpoints, off-track time, termination, reward, observation),
computed by that car's own environment from its slice of the shared world.
So every agent sees exactly the state and observation a single-car run gives
it, and any single-car controller (pure pursuit, a PPO policy, the keyboard)
can drive any car unchanged.

Cars push, block, and bump each other physically. A bump is reported
(``CarStep.car_contact``); with ``car_contact_is_collision`` it is also a
collision for both cars, ending their runs like striking a wall. A car whose
run ends is put back on the nearest free starting-grid slot while the others
keep racing.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["CarStep", "MultiCarWorld", "grid_slots"]


def _prefix(index: int) -> str:
    return "" if index == 0 else f"car{index}_"


@dataclass
class CarStep:
    """One car's result for one control interval, as ``env.step`` returns it."""

    observation: Any
    state: Any
    reward: Any
    done: bool
    info: Any
    car_contact: bool


def grid_slots(
    env: Any,
    count: int,
    *,
    spacing: float = 0.9,
    lanes: Sequence[float] | None = None,
    order: Sequence[int] | None = None,
) -> list[tuple[float, float, float]]:
    """Starting-grid poses ``(x, y, yaw)`` behind the start line, one per car.

    Each car starts on its lane (metres left of the track's line; by default
    alternating left and right by a third of the half-width, at most 0.35 m)
    so it never has to cut across another to reach it. A car shares a row
    only with cars at least 0.5 m to either side; otherwise it starts
    ``spacing`` metres further back. ``order`` lists the cars front to back
    (default: car 0 on pole); each keeps its own lane whatever its place.
    """

    import jax

    if lanes is None:
        lanes = [None] * count  # type: ignore[list-item]
    # Only the spawn point is needed: read it without running (and, eagerly,
    # compiling op by op) a whole physics reset, which took most of a race's
    # start-up.
    if hasattr(env, "reset_pose"):
        position, _ = jax.jit(env.reset_pose)(jax.random.PRNGKey(0))
        start = np.asarray(jax.device_get(position))[:2]
    else:
        _, state = jax.jit(env.reset)(jax.random.PRNGKey(0))
        start = np.asarray(jax.device_get(state.data.qpos))[:2]
    reference = env.track_spec.reference_line
    points = np.asarray(reference.points)[:, :2]
    tangents = np.asarray(reference.tangents)[:, :2]
    widths = np.asarray(reference.widths)
    lengths = np.linalg.norm(np.diff(np.vstack((points, points[:1])), axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    total = float(cumulative[-1])
    nearest = int(np.argmin(np.sum((points - start) ** 2, axis=1)))
    default = min(0.35, float(np.min(widths)) / 3.0)
    order = list(range(count)) if order is None else list(order)
    if sorted(order) != list(range(count)):
        raise ValueError(f"order must list every car 0..{count - 1} once")
    rows: list[list[float]] = []
    slots: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * count
    for index in order:
        lane = lanes[index] if index < len(lanes) else None
        if lane is None:
            lane = 0.0 if count == 1 else (default if index % 2 == 0 else -default)
        row = next(
            (k for k, taken in enumerate(rows) if all(abs(lane - o) >= 0.5 for o in taken)),
            len(rows),
        )
        if row == len(rows):
            rows.append([])
        rows[row].append(float(lane))
        distance = (cumulative[nearest] - row * spacing) % total
        k = int(np.searchsorted(cumulative, distance, side="right") - 1) % len(points)
        fraction = (distance - cumulative[k]) / max(lengths[k], 1e-9)
        point = points[k] + fraction * (points[(k + 1) % len(points)] - points[k])
        tangent = tangents[k] / max(np.linalg.norm(tangents[k]), 1e-9)
        left = np.array((-tangent[1], tangent[0]))
        point = point + float(lane) * left
        slots[index] = (float(point[0]), float(point[1]), math.atan2(tangent[1], tangent[0]))
    return slots


class MultiCarWorld:
    """``len(envs)`` cars racing on one track in one MuJoCo world.

    ``envs`` gives each car its own single-car environment (they may share
    one object). All must use the same track and vehicle; observation,
    reward, action, and episode settings may differ per car.
    """

    def __init__(
        self,
        envs: Sequence[Any],
        *,
        car_contact_is_collision: bool = False,
        lanes: Sequence[float | None] | None = None,
        grid_order: Sequence[int] | None = None,
    ) -> None:
        import jax
        import mujoco
        from mujoco import mjx

        from .model import apply_exact_heightfield, scene_source

        if not envs:
            raise ValueError("give at least one car")
        first = envs[0]
        for env in envs[1:]:
            if env.track_spec.content_hash != first.track_spec.content_hash:
                raise ValueError("every car must race on the same track")
            if env.config.vehicle != first.config.vehicle and (
                env.model_mujoco.nq != first.model_mujoco.nq
                or not np.allclose(env.model_mujoco.body_mass, first.model_mujoco.body_mass)
            ):
                raise ValueError("every car must use the same vehicle model")
        self.envs = list(envs)
        self.count = len(envs)
        self.car_contact_is_collision = car_contact_is_collision
        self._mujoco = mujoco
        self._jax = jax

        # One copy of the vehicle per car, names prefixed car1_, car2_, ...
        xml, assets = scene_source(first.config.vehicle, track=first.track_spec)
        spec = mujoco.MjSpec.from_string(xml, assets=assets)
        for index in range(1, self.count):
            child = mujoco.MjSpec.from_string(xml, assets=assets)
            spec.worldbody.add_frame().attach_body(child.body("chassis"), _prefix(index), "")
        model = spec.compile()
        apply_exact_heightfield(model, first.track_spec)
        single = first.model_mujoco
        if model.opt.timestep != single.opt.timestep:
            raise ValueError("the shared world must step like the single-car model")

        def ids(kind: Any, count: int, prefix: str, source: Any) -> np.ndarray:
            names = [mujoco.mj_id2name(source, kind, i) for i in range(count)]
            return np.asarray(
                [
                    mujoco.mj_name2id(model, kind, prefix + name) if name else -1
                    for name in names
                ]
            )

        # Map each car's single-car indices into the shared world.
        self._qpos, self._dof, self._ctrl, self._bodies, self._geoms = [], [], [], [], []
        joint_kind, body_kind = mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_BODY
        for index in range(self.count):
            prefix = _prefix(index)
            joints = ids(joint_kind, single.njnt, prefix, single)
            qpos, dof = [], []
            for j, shared_joint in enumerate(joints):
                width_q = (
                    int(single.jnt_qposadr[j + 1]) if j + 1 < single.njnt else single.nq
                ) - int(single.jnt_qposadr[j])
                width_v = (
                    int(single.jnt_dofadr[j + 1]) if j + 1 < single.njnt else single.nv
                ) - int(single.jnt_dofadr[j])
                qpos.extend(
                    range(
                        model.jnt_qposadr[shared_joint],
                        model.jnt_qposadr[shared_joint] + width_q,
                    )
                )
                dof.extend(
                    range(
                        model.jnt_dofadr[shared_joint], model.jnt_dofadr[shared_joint] + width_v
                    )
                )
            self._qpos.append(np.asarray(qpos))
            self._dof.append(np.asarray(dof))
            self._ctrl.append(ids(mujoco.mjtObj.mjOBJ_ACTUATOR, single.nu, prefix, single))
            bodies = ids(body_kind, single.nbody, prefix, single)
            bodies[0] = -1  # the world is shared, not the car's
            self._bodies.append(bodies)
            geoms = ids(mujoco.mjtObj.mjOBJ_GEOM, single.ngeom, prefix, single)
            self._geoms.append(geoms)
        for index in range(self.count):
            if (self._qpos[index] < 0).any() or (self._ctrl[index] < 0).any():
                raise ValueError(f"car {index} is missing joints or actuators")

        # Which car each geom belongs to (-1: the track), and contact bits:
        # car i collides with the track and with every other car, never with
        # its own parts.
        root = np.asarray(model.body_rootid)[np.asarray(model.geom_bodyid)]
        chassis = [
            mujoco.mj_name2id(model, body_kind, _prefix(i) + "chassis")
            for i in range(self.count)
        ]
        self._geom_car = np.full(model.ngeom, -1)
        for index, body in enumerate(chassis):
            self._geom_car[root == body] = index
        if self.count > 30:
            raise ValueError("at most 30 cars share one world")
        every_car = sum(1 << (1 + i) for i in range(self.count))
        for index in range(self.count):
            own = (self._geom_car == index) & (
                (np.asarray(model.geom_contype) != 0)
                | (np.asarray(model.geom_conaffinity) != 0)
            )
            bit = 1 << (1 + index)
            model.geom_contype[own] = bit
            model.geom_conaffinity[own] = 1 | (every_car & ~bit)
        # MuJoCo's broad phase first filters body pairs by the union of their
        # geoms' bits, computed at compile time: refresh it to match.
        for body in range(model.nbody):
            mine = np.asarray(model.geom_bodyid) == body
            model.body_contype[body] = int(
                np.bitwise_or.reduce(model.geom_contype[mine], initial=0)
            )
            model.body_conaffinity[body] = int(
                np.bitwise_or.reduce(model.geom_conaffinity[mine], initial=0)
            )
        self.model = model
        self.data = mujoco.MjData(model)
        self._wheel_geoms = [
            self._geoms[i][np.asarray(env.model_ids.wheel_collision_geoms)]
            for i, env in enumerate(self.envs)
        ]

        # Per environment (cars may share one): the control split and the
        # per-car bookkeeping after physics, compiled once each.
        self._compiled: dict[int, tuple[Any, Any, Any, Any]] = {}
        for env in self.envs:
            if id(env) in self._compiled:
                continue

            def finish(state, action, qpos, qvel, repaired, extra, env=env):
                data = state.data.replace(qpos=qpos, qvel=qvel)
                data = mjx.forward(env.model, data)
                return env.step_from_physics(state, action, data, repaired, extra)

            self._compiled[id(env)] = (
                jax.jit(env.control_inputs),
                jax.jit(finish),
                jax.jit(env.reset),
                jax.jit(env.reset_at),
            )
        # Footprints (length, width, centre x, centre y) for the lidar's view
        # of other cars, measured from each car's collision geometry.
        self._footprints = []
        if any(env.config.lidar.enabled for env in self.envs):
            from .lidar import vehicle_footprint

            self._footprints = [
                vehicle_footprint(env.model_mujoco, env.model_ids.chassis_body)
                for env in self.envs
            ]
        self.states: list[Any] = [None] * self.count
        self.observations: list[Any] = [None] * self.count
        self.slots = grid_slots(first, self.count, lanes=lanes, order=grid_order)
        # Extra slots further back, for cars reset while their own is taken.
        self._spare_slots = grid_slots(
            first, 3 * self.count, lanes=list(lanes or [None] * self.count) * 3
        )[self.count :]

    # -- placing cars -----------------------------------------------------------
    def _write_car(self, index: int, state: Any) -> None:
        qpos = np.asarray(self._jax.device_get(state.data.qpos), dtype=np.float64)
        qvel = np.asarray(self._jax.device_get(state.data.qvel), dtype=np.float64)
        self.data.qpos[self._qpos[index]] = qpos
        self.data.qvel[self._dof[index]] = qvel

    def place(self, index: int, x: float, y: float, yaw: float) -> Any:
        """Put car ``index`` at ``(x, y)`` heading ``yaw``, at rest. Returns its observation."""

        reset_at = self._compiled[id(self.envs[index])][3]
        observation, state = reset_at(np.asarray((x, y), np.float32), np.float32(yaw))
        self.states[index], self.observations[index] = state, observation
        self._write_car(index, state)
        self._mujoco.mj_forward(self.model, self.data)
        return observation

    def reset_car(self, index: int, *, clearance: float = 0.8) -> Any:
        """Back to the car's grid slot, or the nearest free one behind it.

        A slot is free when no other car is within ``clearance`` metres, so a
        reset car never lands on top of one waiting there.
        """

        others = [
            self.data.qpos[self._qpos[other][:2]]
            for other in range(self.count)
            if other != index and self.states[other] is not None
        ]
        for slot in (self.slots[index], *self._spare_slots):
            if all(np.hypot(*(np.asarray(slot[:2]) - car)) >= clearance for car in others):
                return self.place(index, *slot)
        return self.place(index, *self.slots[index])

    def reset(self) -> list[Any]:
        """Every car on its grid slot; returns their observations."""

        self.data = self._mujoco.MjData(self.model)
        self.states = [None] * self.count
        for index in range(self.count):
            self.place(index, *self.slots[index])
        return list(self.observations)

    # -- stepping ---------------------------------------------------------------
    def step(self, actions: Sequence[Any]) -> list[CarStep]:
        """Advance every car one control interval with its own action."""

        mujoco = self._mujoco
        model, data = self.model, self.data
        if len(actions) != self.count:
            raise ValueError(f"give {self.count} actions, one per car")
        repaired = []
        for index, (env, action) in enumerate(zip(self.envs, actions, strict=True)):
            control_inputs = self._compiled[id(env)][0]
            controlled, physics_model, flag = control_inputs(self.states[index], action)
            ctrl, xfrc, friction = self._jax.device_get(
                (
                    controlled.ctrl,
                    controlled.xfrc_applied,
                    physics_model.geom_friction[env.model_ids.wheel_collision_geoms, 0],
                )
            )
            data.ctrl[self._ctrl[index]] = ctrl
            bodies = self._bodies[index]
            data.xfrc_applied[bodies[bodies >= 0]] = np.asarray(xfrc)[bodies >= 0]
            model.geom_friction[self._wheel_geoms[index], 0] = friction
            repaired.append(flag)
        # Physics for all cars together, noting car-to-car strikes on the way.
        struck = np.zeros(self.count, dtype=bool)
        decimation = int(self.envs[0].config.vehicle.control_decimation)
        for _ in range(decimation):
            mujoco.mj_step(model, data)
            struck |= self._car_strikes()
        results = []
        for index, (env, action) in enumerate(zip(self.envs, actions, strict=True)):
            finish = self._compiled[id(env)][1]
            extra = bool(struck[index]) and self.car_contact_is_collision
            observation, state, reward, done, info = finish(
                self.states[index],
                action,
                np.asarray(data.qpos[self._qpos[index]], np.float32),
                np.asarray(data.qvel[self._dof[index]], np.float32),
                repaired[index],
                np.bool_(extra),
            )
            self.states[index], self.observations[index] = state, observation
            results.append(
                CarStep(
                    observation,
                    state,
                    reward,
                    bool(np.asarray(done)),
                    info,
                    bool(struck[index]),
                )
            )
        if self._footprints:
            results = self._lidar_sees_cars(results)
        return results

    def _lidar_sees_cars(self, results: list[CarStep]) -> list[CarStep]:
        """Each lidar's beams stop at the other cars' footprints (the gym's ray_cast)."""

        import jax.numpy as jnp

        from .lidar import car_vertices, ray_cast_cars, scan_angles

        footprints = []
        for index in range(self.count):
            qpos = self.data.qpos[self._qpos[index]]
            w, x, y, z = qpos[3:7]
            heading = float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
            length, width, centre_x, centre_y = self._footprints[index]
            c, s = np.cos(heading), np.sin(heading)
            cx = qpos[0] + centre_x * c - centre_y * s
            cy = qpos[1] + centre_x * s + centre_y * c
            footprints.append(car_vertices(cx, cy, heading, length, width))
        patched = []
        for index, result in enumerate(results):
            lidar = self.envs[index].config.lidar
            scan = np.asarray(result.info.lidar_scan) if lidar.enabled else np.zeros(0)
            if not scan.size:
                patched.append(result)
                continue
            pose = np.asarray(result.info.lidar_pose, dtype=np.float64)[:3]
            others = [footprints[k] for k in range(self.count) if k != index]
            seen = ray_cast_cars(pose, scan, scan_angles(lidar), others).astype(np.float32)
            info = result.info.replace(lidar_scan=jnp.asarray(seen))
            observation = result.observation
            if lidar.in_observation:
                tail = np.clip(seen / lidar.max_range, 0.0, 1.0)
                observation = jnp.asarray(observation).at[-lidar.num_beams :].set(tail)
                self.observations[index] = observation
            patched.append(dataclasses.replace(result, info=info, observation=observation))
        return patched

    def _car_strikes(self) -> np.ndarray:
        """Cars touching another car (penetrating contact) after this substep."""

        hit = np.zeros(self.count, dtype=bool)
        count = self.data.ncon
        if count == 0 or self.count < 2:
            return hit
        contact = self.data.contact
        first = self._geom_car[np.asarray(contact.geom1[:count])]
        second = self._geom_car[np.asarray(contact.geom2[:count])]
        between = (first >= 0) & (second >= 0) & (first != second)
        between &= np.asarray(contact.dist[:count]) < 0.0
        hit[first[between]] = True
        hit[second[between]] = True
        return hit
