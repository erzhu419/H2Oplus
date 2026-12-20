# cython: language_level=3
"""Optional fused version of rolling_mpc._stage for large paired screens.

Use the same ordered arithmetic and common scenario arrays as the NumPy
reference. Allocate only the four arrays consumed by the beam search.
"""
import numpy as np


cdef struct Event:
    double time
    double boarded
    double residual


cdef inline double queue_at(double initial, double rate, double time, Event* events, int n):
    cdef int k
    cdef double queue = initial + rate * time
    for k in range(n):
        if events[k].time <= time:
            queue -= events[k].boarded
    return max(0., queue)


def stage(stop, double capacity, double horizon, double terminal, double price,
          elapsed, load, double[:, :] command, bint first, bint last,
          double[:] rates, double[:] travel, double[:] neighbor, double absent):
    cdef int i, j, k, n
    cdef double eta, seats, before, served, rate, through, dwell, arrival, ready, leave
    cdef double boarding, reduction, after, saved, occupied, carried, discharged
    cdef double initial = stop.queue
    cdef double duration = stop.travel
    cdef double intensity = stop.rate
    cdef double initial_load = load if first else 0.
    cdef Event events[3]
    cdef double[:, :] times, loads, values, releases, previous, previous_load
    if not first:
        previous, previous_load = elapsed, load
    shape = command.shape[0], rates.shape[0]
    outputs = tuple(np.empty(shape) for _ in range(4))
    times, loads, values, releases = outputs
    services = sorted(((stop.leader, .5 * capacity), (stop.follower, .5 * capacity),
                       (stop.competitor, stop.seats)))
    for j in range(rates.shape[0]):
        n = 0
        rate = intensity * rates[j]
        discharged = 0.
        for eta, seats in services:
            if seats <= 0 or eta < 0 or eta >= absent:
                continue
            events[n].time = eta * neighbor[j]
            before = initial + rate * events[n].time - discharged
            served = min(seats, before)
            discharged += served
            events[n].boarded = served
            events[n].residual = before - served
            n += 1
        for i in range(command.shape[0]):
            if first:
                through = initial_load
                ready = dwell = 0.
            else:
                arrival = previous[i, j] + duration * travel[j]
                carried = previous_load[i, j]
                through = .875 * carried
                boarding = min(capacity - through, queue_at(initial, rate, arrival, events, n))
                dwell = 4. + 2.5 * (boarding + .125 * carried)
                ready = arrival + dwell
            leave = ready + command[i, 0]
            occupied = (through + price) * (dwell + command[i, 0])
            boarding = min(capacity - through, queue_at(initial, rate, leave, events, n))
            if ready >= horizon:
                boarding = occupied = 0.
            reduction = boarding
            saved = boarding * max(0., terminal - leave)
            for k in range(n):
                eta = events[k].time
                if leave < eta < terminal:
                    after = min(reduction, events[k].residual)
                    saved -= (reduction - after) * (terminal - eta)
                    reduction = after
            times[i, j] = leave
            loads[i, j] = through + boarding
            releases[i, j] = ready
            values[i, j] = occupied - 2. * saved
            if last:
                values[i, j] += 2.5 * (through + boarding)
    return outputs
