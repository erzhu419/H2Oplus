# Network B center verification

SUMO and netconvert 1.25.0. Seed 42, headway 360 s, 180 s stagger, through/local ratio 2, 50 seats, 500 m spacing, signals off. The delay affects one eastbound B trip. Transfers arrive in timed feeder batches at the second trunk platform. Only corridor travel is scored.

Core entries are in [1800, 9000) s. Periodic service continues to 12600 s. Waiting and riding accrue through 14400 s, even for unfinished journeys. Y = 2W + V in seconds per passenger. R is the completed fraction. The 1.4 case has 56 nominal riders per 50 seats and measures finite overload.

Controllers forecast rates and dwell at nominal pressure 1.0 with no hourly override or pulse. Scheduled launches and observed progress determine predicted gaps.

| Pressure | Shock (s) | Rule | SUMO Y | Fast Y | SUMO W | SUMO V | R | Denials | Peak buses | Bus hours | Background Y | Combined Y |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | +0.0 | zero | 759.006875 | 759.006875 | 147.099063 | 464.808750 | 1.0000 | 0 | 10 | 31.5578 | 800.851667 | 776.940357 |
| 1.0 | +0.0 | own_line_h_H | 764.736250 | 764.736250 | 146.254063 | 472.228125 | 1.0000 | 0 | 10 | 31.9831 | 809.655000 | 783.987143 |
| 1.0 | +0.0 | corridor_merge_pacing | 804.495312 | 804.495312 | 141.209062 | 522.077188 | 1.0000 | 0 | 11 | 34.4111 | 848.054583 | 823.163571 |
| 1.0 | +0.0 | analytic_optimal_hold | 759.006875 | 759.006875 | 147.099063 | 464.808750 | 1.0000 | 0 | 10 | 31.5578 | 800.851667 | 776.940357 |
| 0.6 | +90.0 | zero | 736.124479 | 736.124479 | 154.978646 | 426.167188 | 1.0000 | 0 | 10 | 28.5247 | 770.697917 | 750.941667 |
| 0.6 | +90.0 | own_line_h_H | 757.712500 | 757.712500 | 154.295833 | 449.120833 | 1.0000 | 0 | 10 | 29.8483 | 796.291667 | 774.246429 |
| 0.6 | +90.0 | corridor_merge_pacing | 784.356771 | 784.356771 | 153.086979 | 478.182813 | 1.0000 | 0 | 10 | 31.4003 | 823.264583 | 801.031548 |
| 0.6 | +90.0 | analytic_optimal_hold | 736.124479 | 736.124479 | 154.978646 | 426.167188 | 1.0000 | 0 | 10 | 28.5247 | 770.697917 | 750.941667 |
| 1.0 | +90.0 | zero | 760.292812 | 760.292812 | 147.390625 | 465.511563 | 1.0000 | 0 | 11 | 31.5831 | 800.851667 | 777.675179 |
| 1.0 | +90.0 | own_line_h_H | 767.358125 | 767.358125 | 146.790000 | 473.778125 | 1.0000 | 0 | 11 | 32.0403 | 809.655833 | 785.485714 |
| 1.0 | +90.0 | corridor_merge_pacing | 812.971250 | 812.971250 | 141.941875 | 529.087500 | 1.0000 | 0 | 11 | 34.9369 | 859.987083 | 833.120893 |
| 1.0 | +90.0 | analytic_optimal_hold | 760.292812 | 760.292812 | 147.390625 | 465.511563 | 1.0000 | 0 | 11 | 31.5831 | 800.851667 | 777.675179 |
| 1.4 | +90.0 | zero | 2853.667188 | 2853.667188 | 1189.105357 | 475.456473 | 0.9000 | 19741 | 11 | 33.7183 | 2472.833333 | 2690.452679 |
| 1.4 | +90.0 | own_line_h_H | 2856.704911 | 2856.704911 | 1189.340625 | 478.023661 | 0.9000 | 19748 | 11 | 33.8611 | 2476.118155 | 2693.596301 |
| 1.4 | +90.0 | corridor_merge_pacing | 2929.030357 | 2929.030357 | 1202.421205 | 524.187946 | 0.9000 | 20153 | 12 | 36.4564 | 2545.650298 | 2764.724617 |
| 1.4 | +90.0 | analytic_optimal_hold | 2853.667188 | 2853.667188 | 1189.105357 | 475.456473 | 0.9000 | 19741 | 11 | 33.7183 | 2472.833333 | 2690.452679 |

## Live evidence

| Pressure | Shock (s) | Reconciled per run | Core complete | Manifest SHA-256 |
|---:|---:|---:|---:|---|
| 1.0 | +0.0 | 5600/5600 | 3200/3200 | `193f5e1e5dc7c7dd2e02a8337d96c45ab55906f959e4ae57be51a552e851427e` |
| 0.6 | +90.0 | 3360/3360 | 1920/1920 | `06f8883cbfd0679b53b1313ea39b757dd8e725bd1a7cd04926beceabdd0e94e0` |
| 1.0 | +90.0 | 5600/5600 | 3200/3200 | `5c2e803ce4ea6bc5850f3dd0794e2274a5562d23dc542f99d153085675940986` |
| 1.4 | +90.0 | 7840/7840 | 4032/4480 | `fa16cddbe969f455d05fc0ef5d1a2ab562b7bc181cd47bdf48ba894e08605f75` |

Across 16 live runs, SUMO recorded 22400 stop visits, 0 missed alightings, 0 teleports and 0 warning log lines. ID and completion counts above use zero holding.

Counting terminal visits and late boardings, departures before the final exchange tick plus 3 s totaled 0 in SUMO and 0 in the fast simulator.

## Finite overload and recovery

Fast zero holding with the +90 s delay. Recovery changes only the tail arrival pressure at 9000 s. Queue sizes count all entries still waiting just before each timestamp. The last column adds 600 s of accounting after service has drained.

| Tail pressure | 1800 | 5400 | 9000 | 12600 | 14400 | Core Y | Core R | Extra Y |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.4 | 274 | 516 | 754 | 992 | 840 | 2853.667188 | 0.9000 | 120.000000 |
| 0.6 | 274 | 516 | 754 | 37 | 10 | 2136.470759 | 1.0000 | 0.000000 |

## Fast coordination probes

Pressure 0.6 and through/local ratio 0.5 give a positive interior solution without saturation. Feeder batches are off to keep arrivals regular. The focal A bus has a 360 s forward gap, a predicted 374 s backward gap and 8 riders. Each fork rolls forward with zero further holds.

| B arrival | Predicted gap (s) | Analytic (s) | Best (s) | Y at 0 | Y at 15 | Y at 30 | Y at 45 | Y at 60 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| early | 97 | 0.000000 | 0 | 572.185417 | 572.490104 | 572.956250 | 573.486979 | 574.137500 |
| late | 277 | 29.214286 | 15 | 573.232292 | 573.210417 | 573.251042 | 573.345833 | 573.563542 |

Gains are baseline minus controller Y, averaged equally over −90, +90 and +150 s. The coupled cell has 70% flexible riders and one berth. The negative control has captive riders and four berths. The fast control keeps free travel times fixed. Focal rules control A eastbound at pre-merge throughout the episode. System-wide rules act on both lines. The MPC comparison masks only live cross-line inputs.

| Comparison | Coupled | Uncoupled | Double difference |
|---|---:|---:|---:|
| Focal own minus analytic | 1.537674 | 3.219271 | -1.681597 |
| Focal own minus pacing | 1.339757 | 2.973785 | -1.634028 |
| System-wide MPC L0 minus L | 0.452951 | 0.000000 | 0.452951 |
| System-wide own minus analytic | 14.271875 | 12.731771 | 1.540104 |
| System-wide own minus pacing | -27.390278 | -15.374479 | -12.015799 |

At pressure 0.6 the nominal forecast overestimates service times on the approach. The own-line rule can therefore command positive holds even without coupling. Only the matched MPC contrast directly isolates the value of live inputs. These deterministic checks do not establish policy superiority or statistical equivalence.
