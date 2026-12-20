# Network B center verification

SUMO and netconvert 1.25.0. Seed 42, headway 360 s, 180 s stagger, through/local ratio 2, 50 seats, 500 m spacing, signals off. The delay affects one eastbound B trip. Transfers arrive in timed feeder batches at the second trunk platform. Only corridor travel is scored.

Core entries are in [1800, 9000) s. Periodic service continues to 12600 s. Waiting and riding accrue through 14400 s, even for unfinished journeys. Y = 2W + V in seconds per passenger. R is the completed fraction. The 1.4 case has 56 nominal riders per 50 seats and measures finite overload.

| Pressure | Shock (s) | Rule | SUMO Y | Fast Y | SUMO W | SUMO V | R | Denials | Peak buses | Bus hours | Background Y | Combined Y |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | +0.0 | zero | 790.357188 | 790.357188 | 167.858750 | 454.639687 | 1.0000 | 0 | 10 | 30.8617 | 829.275833 | 807.036607 |
| 1.0 | +0.0 | own_line_h_H | 798.003125 | 798.003125 | 168.925938 | 460.151250 | 1.0000 | 0 | 10 | 31.2025 | 839.333750 | 815.716250 |
| 1.0 | +0.0 | corridor_merge_pacing | 836.735312 | 836.735312 | 164.387812 | 507.959687 | 1.0000 | 0 | 10 | 33.6122 | 876.876667 | 853.938750 |
| 1.0 | +0.0 | analytic_optimal_hold | 790.357188 | 790.357188 | 167.858750 | 454.639687 | 1.0000 | 0 | 10 | 30.8617 | 829.275833 | 807.036607 |
| 0.6 | +90.0 | zero | 756.339583 | 756.339583 | 169.422396 | 417.494792 | 1.0000 | 0 | 10 | 27.8961 | 793.963194 | 772.463988 |
| 0.6 | +90.0 | own_line_h_H | 761.109896 | 761.109896 | 169.717708 | 421.674479 | 1.0000 | 0 | 10 | 28.1294 | 799.023611 | 777.358631 |
| 0.6 | +90.0 | corridor_merge_pacing | 802.178646 | 802.178646 | 168.063021 | 466.052604 | 1.0000 | 0 | 10 | 30.5839 | 842.694444 | 819.542560 |
| 0.6 | +90.0 | analytic_optimal_hold | 756.339583 | 756.339583 | 169.422396 | 417.494792 | 1.0000 | 0 | 10 | 27.8961 | 793.963194 | 772.463988 |
| 1.0 | +90.0 | zero | 791.345000 | 791.345000 | 168.035625 | 455.273750 | 1.0000 | 0 | 11 | 30.8872 | 829.275833 | 807.601071 |
| 1.0 | +90.0 | own_line_h_H | 800.681250 | 800.681250 | 169.365312 | 461.950625 | 1.0000 | 0 | 11 | 31.2669 | 839.333750 | 817.246607 |
| 1.0 | +90.0 | corridor_merge_pacing | 845.733438 | 845.733438 | 165.756563 | 514.220312 | 1.0000 | 0 | 11 | 34.0761 | 888.384167 | 864.012321 |
| 1.0 | +90.0 | analytic_optimal_hold | 791.345000 | 791.345000 | 168.035625 | 455.273750 | 1.0000 | 0 | 11 | 30.8872 | 829.275833 | 807.601071 |
| 1.4 | +90.0 | zero | 2838.829241 | 2838.829241 | 1185.643973 | 467.541295 | 0.9000 | 19002 | 11 | 33.0914 | 2465.790774 | 2678.955612 |
| 1.4 | +90.0 | own_line_h_H | 2860.685937 | 2860.685937 | 1186.801786 | 487.082366 | 0.9000 | 19064 | 11 | 34.0983 | 2486.230060 | 2700.204847 |
| 1.4 | +90.0 | corridor_merge_pacing | 2894.743080 | 2894.743080 | 1195.448884 | 503.845312 | 0.9000 | 19324 | 11 | 35.2083 | 2523.971131 | 2735.840816 |
| 1.4 | +90.0 | analytic_optimal_hold | 2838.829241 | 2838.829241 | 1185.643973 | 467.541295 | 0.9000 | 19002 | 11 | 33.0914 | 2465.790774 | 2678.955612 |

## Live evidence

| Pressure | Shock (s) | Reconciled per run | Core complete | Manifest SHA-256 |
|---:|---:|---:|---:|---|
| 1.0 | +0.0 | 5600/5600 | 3200/3200 | `193f5e1e5dc7c7dd2e02a8337d96c45ab55906f959e4ae57be51a552e851427e` |
| 0.6 | +90.0 | 3360/3360 | 1920/1920 | `06f8883cbfd0679b53b1313ea39b757dd8e725bd1a7cd04926beceabdd0e94e0` |
| 1.0 | +90.0 | 5600/5600 | 3200/3200 | `5c2e803ce4ea6bc5850f3dd0794e2274a5562d23dc542f99d153085675940986` |
| 1.4 | +90.0 | 7840/7840 | 4032/4480 | `fa16cddbe969f455d05fc0ef5d1a2ab562b7bc181cd47bdf48ba894e08605f75` |

Across 16 live runs, SUMO recorded 22400 stop visits, 0 missed alightings, 0 teleports and 0 warning log lines. ID and completion counts above use zero holding.

## Finite overload and recovery

Fast zero holding with the +90 s delay. Recovery changes only the tail arrival pressure at 9000 s. Queue sizes count all entries still waiting just before each timestamp. The last column adds 600 s of accounting after service has drained.

| Tail pressure | 1800 | 5400 | 9000 | 12600 | 14400 | Core Y | Core R | Extra Y |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.4 | 272 | 515 | 751 | 992 | 840 | 2838.829241 | 0.9000 | 120.000000 |
| 0.6 | 272 | 515 | 751 | 41 | 12 | 2124.200670 | 1.0000 | 0.000000 |

## Fast coordination probes

Pressure 0.6 and through/local ratio 0.5 give a positive interior solution without saturation. Feeder batches are off to keep arrivals regular. The focal A bus has two 360 s own-line gaps and eight riders. Each fork rolls forward with zero further holds.

| B arrival | Predicted gap (s) | Analytic (s) | Best (s) | Y at 0 | Y at 15 | Y at 30 | Y at 45 | Y at 60 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| early | 90 | 0.000000 | 0 | 577.340104 | 577.607292 | 578.018229 | 578.502604 | 579.144271 |
| late | 270 | 12.857143 | 30 | 578.879167 | 578.841146 | 578.539062 | 578.898438 | 578.797396 |

Gains are baseline minus controller Y, averaged equally over −90, +90 and +150 s. The coupled cell has 70% flexible riders and one berth. The negative control has captive riders and four berths. The fast control keeps free travel times fixed. Focal rules control A eastbound at pre-merge throughout the episode. System-wide rules act on both lines. The MPC comparison masks only live cross-line inputs.

| Comparison | Coupled | Uncoupled | Double difference |
|---|---:|---:|---:|
| Focal own minus analytic | 0.409549 | 0.000000 | 0.409549 |
| Focal own minus pacing | 0.258507 | -0.249306 | 0.507813 |
| System-wide MPC L0 minus L | 0.479687 | 0.000000 | 0.479687 |
| System-wide own minus analytic | -2.038889 | -8.144444 | 6.105556 |
| System-wide own minus pacing | -33.029514 | -29.788715 | -3.240799 |

The system-wide own-line controller also corrects within-line disturbances. Its difference from the analytic rule persists without coupling. Only the matched MPC contrast directly isolates the value of live inputs. These deterministic checks do not establish policy superiority or statistical equivalence.
