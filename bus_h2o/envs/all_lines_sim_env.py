"""All-lines adapter for the low-fidelity transit simulator."""

from __future__ import annotations

import copy
import json
import math
import random
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Tuple

import numpy as np

_BUS_H2O_ROOT = Path(__file__).resolve().parents[1]
if str(_BUS_H2O_ROOT) not in sys.path:
    sys.path.insert(0, str(_BUS_H2O_ROOT))

from sim_core.sim import MultiLineEnv
from mdp_contract_v4 import (
    RAW_EVENT_STATE_DIM as RAW_EVENT_STATE_DIM_V4,
    RAW_EVENT_STATE_NAMES as RAW_EVENT_STATE_NAMES_V4,
)
from mdp_contract_v5 import RAW_EVENT_STATE_DIM as RAW_EVENT_STATE_DIM_V5
from passenger_time import PassengerTimeSnapshot

if TYPE_CHECKING:
    from bus_h2o.route_a.causal_prior import CausalArrivalRatePrior


AgentKey = Tuple[str, int]


class AllLinesSimEnv(MultiLineEnv):
    """Expose every line to one shared policy through flat `(line, bus)` keys."""

    def __init__(
        self,
        path: str,
        debug: bool = False,
        render: bool = False,
        episode_seconds: float = 24_000.0,
        passenger_arrival_end_seconds: float = 18_000.0,
        demand_scale: float = 1.0,
        observation_schema: str = "v3",
        observation_speed_seed: int | None = None,
        *,
        route_a_aligned: bool = False,
        route_a_service_v2: bool = False,
        align_shared_stop_boarding: bool = True,
        align_decision_time_neighbors: bool = True,
        align_open_door_hold_clock: bool = True,
        align_alighting_clock: bool = True,
        align_keyed_runtime_rng: bool = True,
        historical_arrival_rate_prior: Mapping[tuple[str, str, int], float] | CausalArrivalRatePrior | None = None,
        network_xml: str | None = None,
        causal_prior: CausalArrivalRatePrior | None = None,
        continuation: bool = False,
        demand_seed: int | None = None,
        background_seed: int | None = None,
        scenario_dir: str | None = None,
        shock_type: str = "none",
        published_timetable: Mapping[str, float] | None = None,
        resource_mask=None,
        block_constraints=None,
    ):
        # A resource mask requires the service-v2 departure and decision clocks.
        route_a_service_v2 = route_a_service_v2 or resource_mask is not None
        if route_a_service_v2:
            if historical_arrival_rate_prior is not None:
                if causal_prior is not None:
                    raise ValueError("supply only one frozen arrival-rate prior")
                causal_prior = historical_arrival_rate_prior
            if scenario_dir is not None:
                manifest = json.loads((Path(scenario_dir) / "manifest.json").read_bytes())
                demand_scale = float(manifest["demand_scale"])
                if demand_seed is None:
                    demand_seed = int(manifest["selection_seed"])
            if continuation:
                from bus_h2o.route_a.continuation import DRAIN_END, TAIL_END
                episode_seconds = DRAIN_END
                passenger_arrival_end_seconds = TAIL_END
            self.resource_mask = resource_mask
            self.block_constraints = {k: dict(v) for k, v in (block_constraints or {}).items()}
        if observation_schema not in {"v3", "v4", "v5", "v6", "v7"}:
            raise ValueError(
                "observation_schema must be one of v3, v4, v5, v6, or v7"
            )
        runtime_calibration_filename = (
            "segment_runtime_calibration_v7_v4.json"
            if observation_schema == "v7"
            else "segment_runtime_calibration_v4.json"
        )
        if observation_schema == "v7" and not (
            Path(path) / runtime_calibration_filename
        ).is_file():
            raise FileNotFoundError(
                "v7 requires segment_runtime_calibration_v7_v4.json"
            )
        super().__init__(
            path,
            debug=debug,
            render=render,
            runtime_calibration_filename=runtime_calibration_filename,
            observation_speed_seed=observation_speed_seed,
            route_a_aligned=route_a_aligned,
            route_a_service_v2=route_a_service_v2,
            causal_prior=causal_prior,
            continuation=continuation,
            shock_type=shock_type,
            demand_seed=demand_seed,
            background_seed=background_seed,
            scenario_dir=scenario_dir,
            published_timetable=published_timetable,
            align_shared_stop_boarding=align_shared_stop_boarding,
            align_decision_time_neighbors=align_decision_time_neighbors,
            align_open_door_hold_clock=align_open_door_hold_clock,
            align_alighting_clock=align_alighting_clock,
            align_keyed_runtime_rng=align_keyed_runtime_rng,
            network_xml=network_xml,
        )
        if episode_seconds <= 0:
            raise ValueError("episode_seconds must be positive")
        if passenger_arrival_end_seconds <= 0:
            raise ValueError("passenger_arrival_end_seconds must be positive")
        if demand_scale <= 0:
            raise ValueError("demand_scale must be positive")
        self.episode_seconds = float(episode_seconds)
        self.passenger_arrival_end_seconds = float(passenger_arrival_end_seconds)
        self.demand_scale = float(demand_scale)
        self.observation_schema = observation_schema
        # Copy the prior in pax/s by (line, local stop name, service hour
        # starting at 0). Missing entries use the nominal calibrated OD table.
        if route_a_aligned and not route_a_service_v2:
            prior = dict(historical_arrival_rate_prior or {})
            if any(not math.isfinite(rate) or rate < 0 for rate in prior.values()):
                raise ValueError("historical arrival rates must be finite and nonnegative")
        for line_env in self.line_map.values():
            if route_a_aligned and not route_a_service_v2:
                line_env.arrival_rate_prior = prior
            line_env.max_time = self.episode_seconds
            line_env.passenger_arrival_end_time = self.passenger_arrival_end_seconds
            line_env.demand_scale = self.demand_scale
        if observation_schema == "v4":
            self.state_dim = RAW_EVENT_STATE_DIM_V4
        elif observation_schema in {"v5", "v6", "v7"}:
            self.state_dim = RAW_EVENT_STATE_DIM_V5
        else:
            self.state_dim = 15
        self.state: dict[AgentKey, Any] = {}
        self.reward: dict[AgentKey, float] = {}
        self.done = False

    @staticmethod
    def _flatten(nested: dict[str, dict[int, Any]]) -> dict[AgentKey, Any]:
        return {
            (line_id, int(bus_id)): value
            for line_id, buses in nested.items()
            for bus_id, value in buses.items()
        }

    @staticmethod
    def _eligible_arrival_rate(line_env, station, sim_time: float) -> float:
        if sim_time >= line_env.passenger_arrival_end_time:
            return 0.0
        if getattr(line_env, "route_a_service_v2", False):
            return line_env.arrival_rate_prior.required_rate(
                station.physical_stop_id, line_env.line_id, sim_time
            )
        effective_hour = 6 + int(max(sim_time, 0.0) // 3600)
        aligned = getattr(line_env, "route_a_aligned", False)
        if aligned and line_env.arrival_rate_prior:
            key = (line_env.line_id, station.station_name, effective_hour - 6)
            if key in line_env.arrival_rate_prior:
                return float(line_env.arrival_rate_prior[key])
        if station.od is None:
            return 0.0
        period = station.od.get(f"{effective_hour:02d}:00:00", {})
        return float(
            (1.0 if aligned else line_env.demand_scale)
            * sum(max(float(value), 0.0) for value in period.values())
            / 3600.0
        )

    def _v4_observation(self, line_id: str, bus_id: int, legacy_observation) -> list[float]:
        line_env = self.line_map[line_id]
        bus = next(
            (candidate for candidate in line_env.bus_all if candidate.bus_id == bus_id),
            None,
        )
        if bus is None:
            raise KeyError(f"simulator event has no bus object for {(line_id, bus_id)!r}")
        legacy = list(legacy_observation)
        if len(legacy) != 15:
            raise ValueError(f"legacy simulator observation has width {len(legacy)}, expected 15")
        station = bus.last_station
        values = {
            "line_id": float(line_env.line_idx),
            "station_index": float(legacy[2]),
            "sim_time_seconds": float(legacy[10]),
            "forward_headway_seconds": float(legacy[5]),
            "backward_headway_seconds": float(legacy[6]),
            "target_forward_headway_seconds": float(bus.target_forward_headway),
            "target_backward_headway_seconds": float(bus.target_backward_headway),
            "eligible_stranded_passengers": float(len(station.waiting_passengers)),
            "onboard_passengers": float(len(bus.passengers)),
            "eligible_arrival_rate_per_second": self._eligible_arrival_rate(
                line_env, station, float(legacy[10])
            ),
            "base_dwell_seconds": float(legacy[9]),
            "forward_bus_present": float(bool(bus.forward_bus_present)),
            "backward_bus_present": float(bool(bus.backward_bus_present)),
            "bus_capacity": float(bus.capacity),
        }
        return [values[name] for name in RAW_EVENT_STATE_NAMES_V4]

    def _v5_observation(
        self, line_id: str, bus_id: int, legacy_observation
    ) -> list[float]:
        local = self._v4_observation(line_id, bus_id, legacy_observation)
        passenger_time = self.passenger_time_at_event((line_id, bus_id))
        legacy_time = float(list(legacy_observation)[10])
        if abs(passenger_time.time_seconds - legacy_time) > 1e-9:
            raise RuntimeError("simulator v5 event and passenger-time clocks disagree")
        return local + [
            float(passenger_time.waiting_passengers),
            float(passenger_time.in_vehicle_passengers),
        ]

    def _selected_schema(self, nested: dict[str, dict[int, Any]]):
        if self.observation_schema == "v3":
            return nested
        converted = {}
        for line_id, buses in nested.items():
            converted[line_id] = {}
            for bus_id, observations in buses.items():
                converted[line_id][bus_id] = [
                    (
                        self._v5_observation(line_id, int(bus_id), observation)
                        if self.observation_schema in {"v5", "v6", "v7"}
                        else self._v4_observation(
                            line_id, int(bus_id), observation
                        )
                    )
                    for observation in observations
                    if observation
                ]
        return converted

    def _sync(self, state: dict[str, dict[int, Any]], reward: dict[str, dict[int, float]], done: bool):
        self.state = self._flatten(self._selected_schema(state))
        self.reward = self._flatten(reward)
        if self.route_a_aligned:
            def tie_order(item):
                line, bus_id = item[0]
                buses = self.line_map[line].bus_all
                trip = buses[bus_id].sumo_trip_index if bus_id < len(buses) else bus_id
                return line, int(trip), bus_id

            self.state = dict(sorted(self.state.items(), key=tie_order))
            self.reward = dict(sorted(self.reward.items(), key=tie_order))
        self.done = bool(done)
        return self.state, self.reward, self.done

    def reset(self, snapshot=None):
        if snapshot is not None:
            if self.route_a_service_v2:
                return self.restore_state(snapshot)
            raise NotImplementedError(
                "snapshot reset is intentionally excluded from the canonical v3 protocol"
            )
        if self.route_a_service_v2 and self.resource_mask is not None:
            self.resource_mask.reset()
        state, reward, done = super().reset()
        return self._sync(state, reward, done)[0]

    @staticmethod
    def _copy_simulation(state):
        """Break long bus -> rider -> stop -> bus cycles without losing aliases."""
        nodes = []
        for line in state["line_map"].values():
            nodes.extend(line.stations)
            nodes.extend(getattr(line, "bus_all", ()))
        memo = {id(node): copy.copy(node) for node in nodes}
        for node in nodes:
            memo[id(node)].__dict__ = copy.deepcopy(node.__dict__, memo)
        return copy.deepcopy(state, memo)

    def clone_state(self):
        """Capture an independent branch, including outstanding decisions and RNGs."""
        if not self.route_a_service_v2:
            raise RuntimeError("exact snapshots require route_a_service_v2")
        return self._copy_simulation(self.__dict__), random.getstate(), np.random.get_state()

    def restore_state(self, snap):
        """Restore a reusable snapshot without sharing mutable objects with it."""
        if not self.route_a_service_v2:
            raise RuntimeError("exact snapshots require route_a_service_v2")
        state, python_rng, numpy_rng = snap
        self.__dict__ = self._copy_simulation(state)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        return self.state

    def _nested_actions(self, flat_actions: dict[AgentKey, Any]) -> dict[str, dict[int, Any]]:
        # Validate pending decisions before a projection can spend any trip budget.
        # Reset includes empty histories for buses that have not yet launched.
        for key, action in flat_actions.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError("all-lines actions must use (line_id, bus_id) keys")
            if ((self.route_a_aligned or self.route_a_service_v2)
                    and action is not None and not self.state.get(key)):
                raise ValueError(f"no pending observation for simulator agent {key!r}")
        nested = {
            line_id: {bus_id: None for bus_id in range(line_env.max_agent_num)}
            for line_id, line_env in self.line_map.items()
        }
        if self.route_a_service_v2 and self.resource_mask is not None:
            # An omitted action is a zero hold. Include it in the denominator
            # of the projection rate and compute its feasible baseline.
            flat_actions = dict(flat_actions)
            for key, observations in self.state.items():
                if observations and flat_actions.get(key) is None:
                    flat_actions[key] = 0.0
        for key, action in flat_actions.items():
            line_id, bus_id = key
            if line_id not in nested or int(bus_id) not in nested[line_id]:
                raise KeyError(f"unknown simulator agent {key!r}")
            if action is None:
                nested[line_id][int(bus_id)] = None
                continue
            command = list(action) if isinstance(action, (list, tuple)) else action
            if hasattr(command, "reshape"):
                command = command.reshape(-1).tolist()
            if isinstance(command, list):
                if len(command) not in (1, 2):
                    raise ValueError(
                        "holding command must be a scalar or [hold_seconds, 1.0]"
                    )
                hold_seconds = float(command[0])
                if len(command) == 2 and abs(float(command[1]) - 1.0) > 1e-9:
                    raise ValueError(
                        "speed ratio is fixed at 1.0 in the holding-only contract"
                    )
            else:
                hold_seconds = float(command)
            if not 0.0 <= hold_seconds <= 60.0:
                raise ValueError("additional hold must lie in [0, 60] seconds")
            if (self.route_a_service_v2 and self.resource_mask is not None
                    and self.state.get((line_id, int(bus_id)))):
                from bus_h2o.route_a.baseline_contract import compute_uncompressed_h_H
                bus = self.line_map[line_id].bus_all[int(bus_id)]
                baseline = compute_uncompressed_h_H(
                    bus.forward_headway, bus.target_forward_headway, bus.forward_bus_present,
                    bus.backward_headway, bus.target_backward_headway, bus.backward_bus_present,
                )
                trip = f"{line_id}_{bus.trip_id + 1}"
                limits = dict(self.block_constraints.get(trip, {}))
                limits.setdefault("duty_start", self.departed_trip_times[trip])
                hold_seconds = self.resource_mask.project(
                    trip, hold_seconds, baseline, now=bus._base_completion, **limits
                )
            nested[line_id][int(bus_id)] = [hold_seconds, 1.0]
        return nested

    def step(self, action_dict: dict, debug=False, render=False, episode=0):
        """Keep the nested single-tick API and synchronize pending observations."""
        if not self.route_a_aligned:
            return super().step(action_dict, debug, render, episode)
        if any(not isinstance(commands, Mapping) for commands in action_dict.values()):
            raise ValueError("aligned step requires {line_id: {bus_id: hold}} commands")
        flat = {(line, bus): command for line, commands in action_dict.items()
                for bus, command in commands.items()}
        result = super().step(self._nested_actions(flat), debug, render, episode)
        self._sync(*result)
        return result

    def step_to_event(self, action_dict: dict[AgentKey, Any], **kwargs):
        state, reward, done = super().step_to_event(
            self._nested_actions(action_dict), **kwargs
        )
        return self._sync(state, reward, done)

    def passenger_time_at_event(self, agent: AgentKey) -> PassengerTimeSnapshot:
        """Return the system-wide cumulative passenger time at an event."""

        key = (str(agent[0]), int(agent[1]))
        try:
            return self._event_passenger_time[key]
        except KeyError as error:
            raise KeyError(f"no passenger-time snapshot for event {key!r}") from error

    def capture_full_system_snapshot(self) -> dict[str, Any]:
        all_buses = []
        all_stations = []
        for line_id, line_env in self.line_map.items():
            route_length = sum(route.distance for route in line_env.routes)
            for bus in line_env.bus_all:
                if not bus.on_route:
                    continue
                all_buses.append(
                    {
                        "bus_id": int(bus.bus_id),
                        "line_id": line_id,
                        "pos": float(bus.absolute_distance),
                        "route_length": float(route_length),
                        "speed": float(bus.current_speed),
                        "load": int(len(bus.passengers)),
                        "direction": int(0 if bus.direction else 1),
                    }
                )
            cumulative_position = 0.0
            for station_index, station in enumerate(line_env.stations):
                all_stations.append(
                    {
                        "station_id": int(station.station_id),
                        "station_name": station.station_name,
                        "line_id": line_id,
                        "pos": float(cumulative_position),
                        "route_length": float(route_length),
                        "waiting_count": int(len(station.waiting_passengers)),
                    }
                )
                if station_index < len(line_env.routes):
                    cumulative_position += line_env.routes[station_index].distance
        snapshot = {
            "sim_time": float(self.current_time),
            "current_time": float(self.current_time),
            "all_buses": all_buses,
            "all_stations": all_stations,
        }
        if self.route_a_service_v2:
            from bus_h2o.route_a.continuation import fast_snapshot
            snapshot.update(fast_snapshot(self))
            snapshot.update(
                departed_trip_times=dict(self.departed_trip_times),
                completed_trip_times=dict(self.completed_trip_times),
                departed_trip_ids=sorted(self.departed_trip_times),
                completed_trip_ids=sorted(self.completed_trip_times),
                missed_alighting_events=sum(
                    b.missed_alightings for line in self.line_map.values() for b in line.bus_all
                ),
            )
        return snapshot
