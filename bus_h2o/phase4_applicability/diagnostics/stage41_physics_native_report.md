# Stage 4.1 physics and native SUMO 1.25.0 audit

150 policy episodes yielded 0 differing visits of 246,720, 0 differing rider records of 934,080 and 0 differing actions. Safety totals were 0 premature departures, 0 missed alightings, 0 teleports and 0 SUMO warnings.

**Domain limit.** In a separate saturation probe SUMO assigned overlapping vehicles to the same rear position. The occupancy check rejected this trajectory. The policy results apply only to the tested tapes and controllers.

## Provenance

All 256 manifests on the 16 fresh days crossed with the 16 recurring cells matched the historical generator by object equality and compact sorted JSON. The source-bound Network B manifest and fast simulator remain unchanged. Phase 4 subclasses provide the new clocks and motion. The compiler and runner opt into explicit parking, offsets and speed changes.

- Network B default SHA-256  `7f19d23d0fe9f5ca54bf0bcb45dfc5381930862148098fe23cfe67c5ff83f92a`
- Pilot default SHA-256  `060d759cf9a2c164cdaa99c2d351d6d3bc3265a0d695ddd65571f8728b9ec78d`
- First offline Pilot tape  `32ee7a7c478a4545c31a8ca0b6d65eb076f180352355ff6c87ac30e47864a1dc`
- Validation allocation  `d0ac4383762a1346ea6574b02f5ad326d9ff2a2692e489ecc43468ef75fee7d3`
- Verified frozen encoder contract  `e6aa492f855b0a4aad1daa42d54227ef7e71341c135f474a9148eb1f3ee35300`

Validation hashes compact JSON of ordered day and cell pairs. Each 16-day block traverses the canonical Pilot cells once. Donors align to the corresponding fresh dispatch phase. The allowlist excludes retired and sealed days.

## Live policy replays

Each regime pairs days 14001 and 14002 with L0_MPC_p4, L_MPC_p4 and verified BC_MPC_student_L1 seed 42. Both engines recomputed decisions independently. Counts include warm-up, tail and terminal visits. Visit comparisons include observations, actions and clocks. Rider comparisons include boarding tick, alighting tick, carrier and denial count. Peak is simultaneous occupancy. The final three columns are maximum absolute differences in core seconds per rider, gain relative to L0 and active fleet seconds. Signed native minus fast differences are in the JSON.

| Regime | Runs | Peak | Visits Δ / n | Riders Δ / n | Actions Δ | ΔY | Δgain | Δfleet s |
|---|---|---|---|---|---|---|---|---|
| Historical inline B1 | 6 | 1 | 0 / 8,400 | 0 / 33,600 | 0 | 0.000000 | 0.000000 | 0.000 |
| Nested inline B1 | 6 | 1 | 0 / 8,400 | 0 / 33,600 | 0 | 0.000000 | 0.000000 | 0.000 |
| Nested parking B1 | 6 | 1 | 0 / 8,400 | 0 / 33,600 | 0 | 0.000000 | 0.000000 | 0.000 |
| Nested parking B2 | 6 | 2 | 0 / 8,400 | 0 / 33,600 | 0 | 0.000000 | 0.000000 | 0.000 |
| Nested parking B4 | 6 | 2 | 0 / 8,400 | 0 / 33,600 | 0 | 0.000000 | 0.000000 | 0.000 |
| Nested f0.35 B2 p0.85 | 6 | 2 | 0 / 8,400 | 0 / 28,560 | 0 | 0.000000 | 0.000000 | 0.000 |
| H180 sigma22.5 | 6 | 1 | 0 / 16,800 | 0 / 67,200 | 0 | 0.000000 | 0.000000 | 0.000 |
| H180 sigma36 | 6 | 1 | 0 / 16,800 | 0 / 67,200 | 0 | 0.000000 | 0.000000 | 0.000 |
| Async signals | 6 | 1 | 0 / 8,400 | 0 / 33,600 | 0 | 0.000000 | 0.000000 | 0.000 |
| Feeder jitter 30s | 6 | 1 | 0 / 8,400 | 0 / 33,600 | 0 | 0.000000 | 0.000000 | 0.000 |
| Shoulder p1.15 | 6 | 1 | 0 / 8,400 | 0 / 38,640 | 0 | 0.000000 | 0.000000 | 0.000 |
| Overload p1.4 | 6 | 1 | 0 / 8,400 | 0 / 47,040 | 0 | 0.000000 | 0.000000 | 0.000 |
| Fixed recovery | 6 | 1 | 0 / 13,200 | 0 / 47,040 | 0 | 0.000000 | 0.000000 | 0.000 |
| split_lanes | 6 | 2 | 0 / 8,400 | 0 / 33,600 | 0 | 0.000000 | 0.000000 | 0.000 |
| captive_four | 6 | 2 | 0 / 8,400 | 0 / 33,600 | 0 | 0.000000 | 0.000000 | 0.000 |
| H360 sigma72 rho5 | 6 | 1 | 0 / 8,400 | 0 / 33,600 | 0 | 0.000000 | 0.000000 | 0.000 |
| H180 480 per hour | 6 | 1 | 0 / 16,800 | 0 / 20,160 | 0 | 0.000000 | 0.000000 | 0.000 |
| H360 480 per hour | 6 | 1 | 0 / 8,400 | 0 / 20,160 | 0 | 0.000000 | 0.000000 | 0.000 |
| H600 480 per hour | 6 | 1 | 0 / 5,040 | 0 / 20,160 | 0 | 0.000000 | 0.000000 | 0.000 |
| H180 kappa0.5 | 6 | 1 | 0 / 16,800 | 0 / 67,200 | 0 | 0.000000 | 0.000000 | 0.000 |
| H180 kappa0.0 | 6 | 1 | 0 / 16,800 | 0 / 67,200 | 0 | 0.000000 | 0.000000 | 0.000 |
| H360 kappa0.5 | 6 | 1 | 0 / 8,400 | 0 / 33,600 | 0 | 0.000000 | 0.000000 | 0.000 |
| H360 kappa0.0 | 6 | 1 | 0 / 8,400 | 0 / 33,600 | 0 | 0.000000 | 0.000000 | 0.000 |
| H600 kappa0.5 | 6 | 1 | 0 / 5,040 | 0 / 20,160 | 0 | 0.000000 | 0.000000 | 0.000 |
| H600 kappa0.0 | 6 | 1 | 0 / 5,040 | 0 / 20,160 | 0 | 0.000000 | 0.000000 | 0.000 |

### One-berth parking bridge

Both modes use the same nested rider tape. The table gives mean native core seconds per rider over the two days. Positive changes mean higher accrued cost with parking.

| Policy | Inline | Parking | Parking minus inline |
|---|---|---|---|
| L0_MPC_p4 | 623.9027 | 627.6611 | +3.7584 |
| L_MPC_p4 | 619.2002 | 621.5250 | +2.3248 |
| BC_MPC_student_L1 | 618.0744 | 619.5136 | +1.4392 |

## Physical mechanism and limits

Panel 4A preserves historical inline service. The nested bridge changes only parking for the same riders. All Panel 4B capacities use parking on one shared lane, with platform length 14.5 B + 0.5 m. Uniform rider ranks keyed by day and ID nest local and transfer eligibility. Captive-four keeps the lane shared. Split lanes allocate two inline positions per carrier.

Parking permits insertion-tick boarding after entry and adds a reinsertion tick. Rear buses can pass leaders. A moving follower can delay reinsertion. A red queue can extend across the previous berth. Berth waiting integrates full occupancy between the projected free approach and service start, excluding signal travel delay. This estimates blocking separately from microscopic braking and clearance. The ledger counts schedule–arrival and arrival–departure inversions, reassignment from captive lines and paired carrier changes from L0.

### Tied arrivals

Major movements are B eastbound and A westbound. Entries show merge arrival and departure ticks. The two-second hold tests simultaneous service ends. Both branches depart the premerge stop together.

| B | Parking | Hold s | A EB | B EB | A WB | B WB | Visit differences |
|---|---|---|---|---|---|---|---|
| 1 | False | 30 | 341 / 345 | 302 / 336 | 302 / 336 | 341 / 345 | 0 |
| 1 | True | 30 | 345 / 350 | 305 / 340 | 305 / 340 | 345 / 350 | 0 |
| 2 | False | 30 | 304 / 308 | 302 / 336 | 302 / 336 | 304 / 308 | 0 |
| 2 | False | 2 | 304 / 308 | 302 / 308 | 302 / 308 | 304 / 308 | 0 |
| 2 | True | 30 | 307 / 312 | 305 / 340 | 305 / 340 | 307 / 312 | 0 |
| 2 | True | 2 | 307 / 312 | 305 / 312 | 305 / 312 | 307 / 312 | 0 |
| 4 | False | 30 | 304 / 308 | 302 / 336 | 302 / 336 | 304 / 308 | 0 |
| 4 | False | 2 | 304 / 308 | 302 / 308 | 302 / 308 | 304 / 308 | 0 |
| 4 | True | 30 | 307 / 312 | 305 / 340 | 305 / 340 | 307 / 312 | 0 |
| 4 | True | 2 | 307 / 312 | 305 / 312 | 305 / 312 | 307 / 312 | 0 |

### Additional saturation probes

Two waves 20 s apart and 60 s holds force a queue. The guard checks half-open stop intervals. The JSON retains native positions and times. Rejected runs are excluded from all scores.

- B=1, 4 buses per direction, peak 1, 0 of 80 visits differed, fleet difference +0 s.
- B=2, 3 buses per direction, peak 2, 0 of 60 visits differed, fleet difference +0 s.
- B=2, 4 buses per direction, rejected (berth capacity exceeded at EB_trunk0 at 378.0). Both rear vehicles occupied 475.50 m during [378, 379) s.
- B=4, 4 buses per direction, peak 4, 0 of 80 visits differed, fleet difference +0 s.

## Structural overload and recovery

At 14,400 s the queue integral sums time from rider entry to boarding, censoring outstanding riders at the horizon. Accrued Y averages twice waiting plus onboard time. After the drain, 20 extra trips per line depart every 180 s, staggered by 90 s, with zero holds and no new riders. The common end is 19,800 s. The recovery schedule stays hidden during the original window. The audit verifies the passenger and decision prefixes. Clearance measures seconds after 14,400 to last boarding. Recovery results remain separate.

| Day | Policy | Denials C / BG | Unserved C / BG | Queue pax s | R C / BG | Y C / all | Clear s | Extra bus h | Final R | Left |
|---|---|---|---|---|---|---|---|---|---|---|
| 14001 | L0_MPC_p4 | 25059 / 8205 | 373 / 467 | 9030844 | 0.91674 / 0.86101 | 3179.829 / 2662.613 | 1502.0 | 16.986 | 1.0 | 0 |
| 14001 | L_MPC_p4 | 25014 / 8276 | 373 / 467 | 9042242 | 0.91674 / 0.86101 | 3177.233 / 2665.642 | 1502.0 | 16.986 | 1.0 | 0 |
| 14001 | BC_MPC_student_L1 | 25102 / 8224 | 373 / 467 | 9052137 | 0.91674 / 0.86101 | 3180.005 / 2659.532 | 1502.0 | 16.986 | 1.0 | 0 |
| 14002 | L0_MPC_p4 | 23085 / 6707 | 355 / 485 | 8395086 | 0.92076 / 0.85565 | 2988.583 / 2494.888 | 1491.0 | 16.935 | 1.0 | 0 |
| 14002 | L_MPC_p4 | 23194 / 6716 | 355 / 485 | 8411173 | 0.92076 / 0.85565 | 2997.611 / 2500.716 | 1491.0 | 16.935 | 1.0 | 0 |
| 14002 | BC_MPC_student_L1 | 23221 / 6713 | 355 / 485 | 8416732 | 0.92076 / 0.85565 | 2997.217 / 2497.413 | 1491.0 | 16.935 | 1.0 | 0 |

## Link clocks and telemetry

Only core launches consume historical Gaussian draws. The second innovation has a separate day stream. Each residual rounds σZ/2 to the nearest second with ties to even, then clips to [−45, 75] s or [−45, 125] s at H600. At κ=1 the original trip stores twice the first residual. OLS fits rounded and clipped pairs on OFFLINE and VAL_P4 only. Variances are population moments in s². RMSE is in-sample in seconds.

| κ | Pairs | α | β | Correlation | Var sum | Var difference | Frozen RMSE | Fit RMSE |
|---|---|---|---|---|---|---|---|---|
| 1 | 5120 | 1.05947e-16 | 1 | 1 | 4530.39 | 0 | 0 | 7.03542e-15 |
| 0.5 | 5120 | 1.37509 | 0.492658 | 0.491474 | 3386.63 | 1154.69 | 33.9811 | 29.3797 |
| 0 | 5120 | 2.49693 | 0.0139432 | 0.0139526 | 2295.26 | 2232.09 | 47.2451 | 33.6282 |

At first traversal the standardized noisy reading uses independent day and bus noise. Both the time anchor and extrapolation use that reading. The true stop-1 departure cannot reset the degraded forecast. Event-only extrapolates zero residual. Rival delay and loss operate before updating a separate receiver. All sensor arms use common κ=1 tapes.

The 480 per hour companion overrides realized pressure at 12, 24 and 40 riders per bus. The published prior remains 40. Signal offsets are 17, 34 and 51 s. Feeder jitter shifts batches by a uniform integer in [−30, 30] s.

Fast L_MPC_p4 on both anchor days samples a rival receiver at actual departures one and two stops from target indices 2–6. Predicted arrival subtracts expected dwell. At trunk stops the competing service is the approaching other-line bus with closest predicted arrival. Different order signs, including unmatched ties, count as errors.

| Arm | κ | Lead | MAE s | RMSE s | Errors / pairs | Rate |
|---|---|---|---|---|---|---|
| q1 | 1.0 | 1 | 0.239 | 2.621 | 1 / 1104 | 0.091% |
| q1 | 1.0 | 2 | 13.718 | 26.652 | 7 / 1105 | 0.633% |
| q05 | 1.0 | 1 | 10.082 | 27.210 | 8 / 1104 | 0.725% |
| q05 | 1.0 | 2 | 23.589 | 38.100 | 15 / 1105 | 1.357% |
| q0 | 1.0 | 1 | 13.254 | 36.225 | 10 / 1104 | 0.906% |
| q0 | 1.0 | 2 | 26.735 | 44.671 | 16 / 1105 | 1.448% |
| event | 1.0 | 1 | 3.500 | 11.698 | 10 / 1104 | 0.906% |
| event | 1.0 | 2 | 15.995 | 28.499 | 12 / 1105 | 1.086% |
| delay30 | 1.0 | 1 | 14.113 | 27.082 | 4 / 1104 | 0.362% |
| delay30 | 1.0 | 2 | 24.138 | 38.344 | 15 / 1105 | 1.357% |
| delay60 | 1.0 | 1 | 14.508 | 27.608 | 5 / 1104 | 0.453% |
| delay60 | 1.0 | 2 | 24.217 | 38.257 | 16 / 1104 | 1.449% |
| drop25 | 1.0 | 1 | 3.704 | 12.029 | 3 / 1104 | 0.272% |
| drop25 | 1.0 | 2 | 15.996 | 29.002 | 11 / 1104 | 0.996% |
| drop50 | 1.0 | 1 | 9.406 | 21.232 | 10 / 1104 | 0.906% |
| drop50 | 1.0 | 2 | 20.001 | 33.762 | 14 / 1105 | 1.267% |
| frozen | 1.0 | 1 | 0.239 | 2.621 | 1 / 1104 | 0.091% |
| frozen | 1.0 | 2 | 13.718 | 26.652 | 7 / 1105 | 0.633% |
| calibrated | 1.0 | 1 | 0.239 | 2.621 | 1 / 1104 | 0.091% |
| calibrated | 1.0 | 2 | 13.718 | 26.652 | 7 / 1105 | 0.633% |
| frozen | 0.5 | 1 | 3.169 | 11.372 | 4 / 1104 | 0.362% |
| frozen | 0.5 | 2 | 15.234 | 26.163 | 10 / 1105 | 0.905% |
| calibrated | 0.5 | 1 | 2.930 | 9.905 | 5 / 1104 | 0.453% |
| calibrated | 0.5 | 2 | 14.699 | 25.317 | 5 / 1105 | 0.452% |
| frozen | 0.0 | 1 | 4.440 | 15.776 | 3 / 1104 | 0.272% |
| frozen | 0.0 | 2 | 14.822 | 25.537 | 7 / 1105 | 0.633% |
| calibrated | 0.0 | 1 | 3.351 | 11.163 | 0 / 1104 | 0.000% |
| calibrated | 0.0 | 2 | 13.327 | 22.399 | 0 / 1105 | 0.000% |

## In-support mask-dropout BC

193,536 live MPC teacher rows from 432 episodes cover 48 assigned OFFLINE days crossed with nine flexibility and berth layouts. Each minibatch row samples one of two masks with equal probability and retains the live teacher label. The 32 validation days cross the same layouts and both masks. The lowest equal-weight validation mean selects one shared checkpoint per seed. Validation contributes no gradients.

| Seed | Step | Restricted Y | Live Y | Mean Y | Selected |
|---|---|---|---|---|---|
| 42 | 1500 | 818.1583 | 817.9264 | 818.0424 |  |
| 42 | 3000 | 816.7536 | 816.5071 | 816.6304 | yes |
| 43 | 1500 | 816.7592 | 816.5834 | 816.6713 | yes |
| 43 | 3000 | 816.9960 | 816.5809 | 816.7884 |  |
| 44 | 1500 | 817.3657 | 817.4345 | 817.4001 |  |
| 44 | 3000 | 816.5399 | 816.3190 | 816.4294 | yes |

Torch 2.4.1, one thread, 8 workers, batch size 256, 3,000 AdamW steps per seed. Teacher collection took 35.5 s, fitting took 58.2 s and 3,456 validation episodes took 196.2 s. The JSON includes per-episode row counts, validation curves, checkpoint hashes and capacity-aware MPC smoke runs. Checkpoints and caches remain local.

An independent 6-worker teacher collection and three repeat fits reproduced all six checkpoint hashes and recorded minibatch losses exactly. Repeat timings are separate in the JSON. The teacher rows follow the simulator event order, including ties. Checkpoints are specific to this physics revision.

## Regression verification

| Suite | Passed | Failed | Skipped | Python warnings |
|---|---|---|---|---|
| Requested suite | 253 | 0 | 0 | 3 |
| Remaining legacy directories | 284 | 0 | 0 | 6 |

Warnings were Python dependency deprecations. Native warning counts come from SUMO logs.
