"""Causal twin observations. This module has no access to a manifest or simulator."""

from collections import defaultdict

import numpy as np

from .protocol import feeder_action, feeder_phase, menu, own_skip6


K_OWN = 4
K_RIVAL = 4
K = K_OWN + K_RIVAL
A = 7
ACTOR_LOCAL = LOCAL = 19


class Encoder:
    """Bind at episode reset, when all departure forecasts are still timetable values."""

    def __init__(self, tracker):
        self.tracker = tracker
        self.published = {bus: dict(times) for bus, times in tracker.eta.items()}
        # The same published demand prior used in the analytic cost. The
        # tracker has already removed the realized pressure and shocks.
        self.nominal_rate = sum(tracker.local_rates)
        self.counts = defaultdict(dict)

    def __call__(self, obs, live, *, tracker=None):
        tr = self.tracker if tracker is None else tracker
        now, h, i = obs["time"], obs["headway_s"], obs["stop_index"]
        line, bus = obs["line"], obs["bus_id"]
        other = ("A" if line[0] == "B" else "B") + line[1:]
        cap, n, c = obs["capacity"], obs["onboard"], tr.config
        gf, gb = obs["forward_headway"], obs["backward_headway"]
        f, b = h if gf is None else gf, h if gb is None else gb
        # One prior bus, omit the first partial service. Repeated twin reads
        # of a single decision cannot count the same through load twice.
        counts = self.counts[line]
        if i == 2:
            counts[bus] = n
        prior = c.through_load
        scale = ((prior + sum(list(counts.values())[1:])) / (prior * len(counts))
                 if counts and prior else 1.)
        age = (now - tr.last_event_time.get(bus, now)) / h
        single = c.berth_capacity == 1
        core_end = c.warmup_seconds + c.core_window_seconds
        clock = np.asarray([now / c.horizon_s,
                            min(1., max(0., (core_end-now) / c.core_window_seconds))],
                           dtype=np.float32)
        local = np.asarray([f/h, b/h, gf is None, gb is None, i == 2, i == 3, i == 4, i == 5,
                            h/600, feeder_phase(obs)/h, obs["eligible_queue"]/cap, n/cap,
                            scale, age, single, c.flexible_share,
                            self.nominal_rate * h / (2*cap),
                            obs["captive_rate"] * h / cap,
                            obs["arrival_rate"] * h / cap], dtype=np.float32)

        def token(dt, rival, update_age, load):
            conflict = (dt - 4) / h if single else 0.
            return (dt/h, update_age/h, rival, not rival or c.flexible_share > 0,
                    load, conflict, dt >= 0)

        def observed(route, rival):
            tokens = []
            last = tr.last.get((route, i))
            if last is not None:
                tokens.append(token(last - now, rival, now - last, -1.))
            back = None
            for vehicle in tr.by_line[route]:
                if vehicle == bus:
                    continue
                eta = tr.eta[vehicle].get(i)
                if eta is None:
                    continue
                dt = max(0., eta - now)
                back = dt if back is None else min(back, dt)
                sensed = vehicle in tr.last_load
                tokens.append(token(dt, rival, now - tr.last_event_time.get(vehicle, now),
                                    tr.last_load[vehicle] / cap if sensed else -1.))
            return tokens, h if last is None else now - last, h if back is None else back

        # Fixed quotas keep rival observations from admitting or evicting own vehicles.
        own_tokens, _, _ = observed(line, False)
        own_tokens.sort(key=lambda row: (abs(row[0]), row))
        own_selected = own_tokens[:K_OWN]
        if live:
            rival_tokens, left, right = observed(other, True)
        else:
            right = (self.published[bus][i] + h/2 - now) % h
            left = h - right
            rival_tokens = [token(right + j*h, True, 0., -1.) for j in range(-1, K_RIVAL + 1)]
        rival_tokens.sort(key=lambda row: (abs(row[0]), row))
        rival_selected = rival_tokens[:K_RIVAL]

        # Leave unused slots masked in their own half, including near the service tail.
        vehicles = np.zeros((K, 7), np.float32)
        valid = np.zeros(K, dtype=bool)
        if own_selected:
            vehicles[:len(own_selected)] = own_selected
            valid[:len(own_selected)] = True
        if rival_selected:
            vehicles[K_OWN:K_OWN+len(rival_selected)] = rival_selected
            valid[K_OWN:K_OWN+len(rival_selected)] = True

        options = menu(obs)
        r = own_skip6(obs)
        feeder = feeder_action(obs)
        actions = np.full(A, -1, dtype=np.int64)
        actions[:len(options)] = options
        phi = np.zeros((A, 9), np.float32)
        # Waiting triangles plus onboard and single-berth blocking costs.
        # Both rates use only the published prior and observed through loads.
        def cost(a):
            own = obs["captive_rate"] * (a + f - b)
            shared = obs["arrival_rate"] * (a + min(left, f) - min(right, b))
            blocked = n * max(0., a + 4 - right) if single else 0.
            return 2 * scale * a * (own + shared) + n * a + blocked

        ref = cost(r)
        for k, a in enumerate(options):
            phi[k] = (a/60, (a-r)/60, a == 0, a == r, a == feeder, max(0, (feeder or 0)-a)/60,
                      (f+a)/h, max(0, b-a)/h, (cost(a)-ref)/(60*cap))
        return local, vehicles, valid, phi, clock, actions, np.int64(options.index(r))
