# Network B fast coordination screen

Each of 240 immutable manifests was run through all six arms. The 6 held-out days 9941–9946 are paired across regimes, demand cells, arms and topology. Each day has 20 core dispatch cycles on each of four line directions. The headway is 360 s with a 180 s stagger and a random origin. Capacity is 50, transfer share is 10% and signals are off.

Core entries span [1800, 9000) s. Service continues to 12600 s, then drains to 14400 s. Y is twice waiting plus riding in seconds per core passenger including unfinished journeys. All fast runs reconciled IDs, drained vehicles and passed mandatory service checks. Trial metrics and the common tape hashes are in JSON.

Single shocks move one B eastbound approach by −90, +90 or +150 s. Recurring delays apply to all 80 core launches. The same independent standard Gaussian draws per day and trip are scaled by σ then clipped to [−90, 150] s. The underlying normal has mean zero. Asymmetric clipping introduces a small positive mean. Continuous branch seconds are retained. Speed becomes observable at launch. No controller receives the noise scale or a future delay.

Coupled service offers 70% flexible local demand with one berth. Uncoupled service has only captive demand and four berths. Both share the same passenger entry times and physical ODs. Removing flexibility changes eligibility only. In the uncoupled surrogate the rival ETA loses its queue and berth cost terms. Agreement after separate calibration is a check on implementation and residual coupling.

## Incremental information value

Gain is the paired mean Y of L0_MPC minus L_MPC. The double difference subtracts the uncoupled gain from the coupled gain. Positive values favor cross-line information. Cells have equal weight within each row. Single and recurring rows average their three shock sizes and two noise scales respectively. Zero minus live compares the coupled arm with zero holding. It includes changes in control as well as information.

| Regime | Coupled gain | Uncoupled gain | Double difference | Zero minus live |
|---|---:|---:|---:|---:|
| single | +0.232425 | +0.000000 | +0.232425 | +0.450728 |
| sigma_45 | +1.621812 | +0.000000 | +1.621812 | +8.434869 |
| sigma_75 | +4.882217 | +0.000000 | +4.882217 | +17.179629 |
| recurring | +3.252015 | +0.000000 | +3.252015 | +12.807249 |

The recurring double difference was positive on 6 of 6 days. The largest cell estimate was 9.214476 s/pax at sigma_75, ρ = 0.5 and pressure = 1.0. The zero-hold comparison cannot establish a 10 s/pax advantage from live cross-line information.

## Coupled trade-offs

Changes below are live minus restricted, so positive cost changes indicate harm. Waiting and riding are in unweighted seconds per core passenger. Background Y covers warm-up and tail riders. Bus hours cover the entire simulated day.

| Regime | Δ waiting | Δ riding | Δ core completion (pp) | Δ background Y | Δ bus hours |
|---|---:|---:|---:|---:|---:|
| single | -0.128934 | +0.025443 | +0.000000 | +0.543455 | +0.025556 |
| sigma_45 | -0.905493 | +0.189173 | +0.000000 | +0.263833 | +0.043681 |
| sigma_75 | -2.247458 | -0.387301 | +0.000000 | +0.034769 | +0.029942 |
| recurring | -1.576475 | -0.099064 | +0.000000 | +0.149301 | +0.036811 |

## Cell estimates in seconds per passenger

| Regime | ρ | Pressure | Coupled | Uncoupled | Double difference |
|---|---:|---:|---:|---:|---:|
| single_-90 | 0.5 | 0.6 | +0.000000 | +0.000000 | +0.000000 |
| single_-90 | 0.5 | 1.0 | +0.033281 | +0.000000 | +0.033281 |
| single_-90 | 2.0 | 0.6 | +0.000000 | +0.000000 | +0.000000 |
| single_-90 | 2.0 | 1.0 | +0.000000 | +0.000000 | +0.000000 |
| single_+90 | 0.5 | 0.6 | +0.057205 | +0.000000 | +0.057205 |
| single_+90 | 0.5 | 1.0 | +0.715312 | +0.000000 | +0.715312 |
| single_+90 | 2.0 | 0.6 | +0.000000 | +0.000000 | +0.000000 |
| single_+90 | 2.0 | 1.0 | +0.000000 | +0.000000 | +0.000000 |
| single_+150 | 0.5 | 0.6 | +1.022830 | +0.000000 | +1.022830 |
| single_+150 | 0.5 | 1.0 | +0.960469 | +0.000000 | +0.960469 |
| single_+150 | 2.0 | 0.6 | +0.000000 | +0.000000 | +0.000000 |
| single_+150 | 2.0 | 1.0 | +0.000000 | +0.000000 | +0.000000 |
| sigma_45 | 0.5 | 0.6 | +1.317536 | +0.000000 | +1.317536 |
| sigma_45 | 0.5 | 1.0 | +4.564017 | +0.000000 | +4.564017 |
| sigma_45 | 2.0 | 0.6 | +0.383449 | +0.000000 | +0.383449 |
| sigma_45 | 2.0 | 1.0 | +0.222246 | +0.000000 | +0.222246 |
| sigma_75 | 0.5 | 0.6 | +7.097167 | +0.000000 | +7.097167 |
| sigma_75 | 0.5 | 1.0 | +9.214476 | +0.000000 | +9.214476 |
| sigma_75 | 2.0 | 0.6 | +1.290124 | +0.000000 | +1.290124 |
| sigma_75 | 2.0 | 1.0 | +1.927102 | +0.000000 | +1.927102 |

## Core Y by arm

| Regime | ρ | Pressure | Topology | zero | own_line_h_H | corridor_merge_pacing | analytic_optimal_hold | L0_MPC | L_MPC |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| single_-90 | 0.5 | 0.6 | coupled | 566.529601 | 558.460590 | 581.350781 | 565.702865 | 565.548611 | 565.548611 |
| single_-90 | 0.5 | 0.6 | uncoupled | 648.490278 | 636.578038 | 656.620920 | 648.490278 | 647.786372 | 647.786372 |
| single_-90 | 0.5 | 1.0 | coupled | 621.167396 | 604.714844 | 625.196771 | 619.878021 | 619.675781 | 619.642500 |
| single_-90 | 0.5 | 1.0 | uncoupled | 703.989323 | 688.071354 | 708.370365 | 703.989323 | 702.959063 | 702.959063 |
| single_-90 | 2.0 | 0.6 | coupled | 751.697656 | 752.663628 | 768.707552 | 751.697656 | 751.697656 | 751.697656 |
| single_-90 | 2.0 | 0.6 | uncoupled | 791.918576 | 794.121615 | 811.853646 | 791.918576 | 791.918576 | 791.918576 |
| single_-90 | 2.0 | 1.0 | coupled | 790.275573 | 793.262656 | 822.523490 | 790.275573 | 790.226042 | 790.226042 |
| single_-90 | 2.0 | 1.0 | uncoupled | 831.866406 | 832.034375 | 863.170104 | 831.866406 | 831.866406 | 831.866406 |
| single_+90 | 0.5 | 0.6 | coupled | 566.567622 | 560.719618 | 584.685330 | 566.725694 | 566.567622 | 566.510417 |
| single_+90 | 0.5 | 0.6 | uncoupled | 648.681510 | 638.010417 | 661.138281 | 648.681510 | 648.594618 | 648.594618 |
| single_+90 | 0.5 | 1.0 | coupled | 621.835000 | 607.152969 | 628.624687 | 621.661458 | 621.835000 | 621.119688 |
| single_+90 | 0.5 | 1.0 | uncoupled | 704.240521 | 689.415573 | 710.509844 | 704.240521 | 704.038437 | 704.038437 |
| single_+90 | 2.0 | 0.6 | coupled | 752.749913 | 755.106163 | 781.880556 | 752.749913 | 752.749913 | 752.749913 |
| single_+90 | 2.0 | 0.6 | uncoupled | 793.023351 | 795.806597 | 823.623264 | 793.023351 | 793.023351 | 793.023351 |
| single_+90 | 2.0 | 1.0 | coupled | 791.427865 | 795.682396 | 833.914635 | 791.427865 | 791.427865 | 791.427865 |
| single_+90 | 2.0 | 1.0 | uncoupled | 832.914115 | 833.595417 | 872.814010 | 832.914115 | 832.914115 | 832.914115 |
| single_+150 | 0.5 | 0.6 | coupled | 568.670399 | 563.651649 | 590.308767 | 568.033681 | 568.657899 | 567.635069 |
| single_+150 | 0.5 | 0.6 | uncoupled | 649.811198 | 639.269618 | 666.637413 | 649.811198 | 649.551215 | 649.551215 |
| single_+150 | 0.5 | 1.0 | coupled | 623.779375 | 610.769583 | 636.723854 | 623.126823 | 623.694375 | 622.733906 |
| single_+150 | 0.5 | 1.0 | uncoupled | 705.531823 | 690.692604 | 717.649010 | 705.531823 | 705.506510 | 705.506510 |
| single_+150 | 2.0 | 0.6 | coupled | 754.072222 | 757.099219 | 792.984115 | 754.072222 | 754.072222 | 754.072222 |
| single_+150 | 2.0 | 0.6 | uncoupled | 794.019965 | 797.277604 | 834.879774 | 794.019965 | 794.019965 | 794.019965 |
| single_+150 | 2.0 | 1.0 | coupled | 793.348021 | 798.579687 | 846.700052 | 793.348021 | 793.348021 | 793.348021 |
| single_+150 | 2.0 | 1.0 | uncoupled | 833.944010 | 835.111979 | 885.463854 | 833.944010 | 833.944010 | 833.944010 |
| sigma_45 | 0.5 | 0.6 | coupled | 587.283597 | 575.731637 | 589.940298 | 578.908358 | 576.170497 | 574.852961 |
| sigma_45 | 0.5 | 0.6 | uncoupled | 657.864681 | 651.171444 | 665.576269 | 657.864681 | 653.140577 | 653.140577 |
| sigma_45 | 0.5 | 1.0 | coupled | 653.219597 | 629.592115 | 641.518217 | 639.070125 | 637.020366 | 632.456349 |
| sigma_45 | 0.5 | 1.0 | uncoupled | 719.550219 | 706.924127 | 720.788848 | 719.550219 | 711.455844 | 711.455844 |
| sigma_45 | 2.0 | 0.6 | coupled | 757.530074 | 769.391647 | 808.662976 | 757.290355 | 757.590177 | 757.206727 |
| sigma_45 | 2.0 | 0.6 | uncoupled | 793.531118 | 809.161501 | 846.681159 | 793.531118 | 793.559763 | 793.559763 |
| sigma_45 | 2.0 | 1.0 | coupled | 808.434647 | 820.743073 | 864.602963 | 808.258425 | 808.434647 | 808.212401 |
| sigma_45 | 2.0 | 1.0 | uncoupled | 844.581356 | 858.593387 | 898.779860 | 844.581356 | 844.609481 | 844.609481 |
| sigma_75 | 0.5 | 0.6 | coupled | 612.123935 | 589.466061 | 608.430307 | 591.421269 | 592.148992 | 585.051825 |
| sigma_75 | 0.5 | 0.6 | uncoupled | 673.619041 | 658.993065 | 688.986154 | 673.619041 | 660.039552 | 660.039552 |
| sigma_75 | 0.5 | 1.0 | coupled | 686.721953 | 647.515254 | 660.997295 | 657.868909 | 658.039033 | 648.824557 |
| sigma_75 | 0.5 | 1.0 | uncoupled | 741.159316 | 716.442568 | 748.527407 | 741.159316 | 720.423170 | 720.423170 |
| sigma_75 | 2.0 | 0.6 | coupled | 773.397317 | 789.742783 | 840.941762 | 772.234140 | 773.140991 | 771.850867 |
| sigma_75 | 2.0 | 0.6 | uncoupled | 804.369683 | 825.385549 | 878.660765 | 804.369683 | 804.080288 | 804.080288 |
| sigma_75 | 2.0 | 1.0 | coupled | 827.452913 | 840.531544 | 892.441087 | 826.341022 | 827.177455 | 825.250353 |
| sigma_75 | 2.0 | 1.0 | uncoupled | 856.109008 | 875.832062 | 929.490797 | 856.109008 | 856.033730 | 856.033730 |

## Solver and calibration

The twins use the same causal own-line gaps, focal load, local queue, published rates and capacity. L0 imputes the other line from its scheduled half-period stagger. L adds observed cross-line departures and the event-updated Track 2 ETAs. No future passenger events enter forecasts. Both optimize a common pair of commands over eight equiprobable scenarios with rate ±15%, travel duration ±4.5% and follower ETA ±12 s. Width eight retains all up to six first actions, so two-stage search is exhaustive. Each bus executes only the first command and replans.

The surrogate propagates the bus to each remaining boarding platform, integrates fluid queues through following service and prices onboard delay, occupied berths and capacity displacement. It approximates transfer batches by rates and uses local service order. The final platform only discharges passengers. Its incremental service time enters the terminal value. The fast simulator scores the resulting policies using the full event tape.

Training days 9801–9802 select a common bus-time price per twin and topology by minimum mean training Y over all 20 demand and shock cells. Each candidate prices an extra bus-second in passenger-seconds. The JSON retains every training score. Deployment uses the frozen prices below.

| Twin | Price |
|---|---:|
| uncoupled_L0_MPC | 0.0 |
| uncoupled_L_MPC | 0.0 |
| coupled_L0_MPC | 0.0 |
| coupled_L_MPC | 0.0 |

Time covers policy evaluation at control points, including extraction of MPC forecasts. Baselines run at pre-merge and all trunk stops. MPC solves at pre-merge and each boarding stop. The final boarding stop has one useful command. There is no timeout cutoff or fallback. Times are host dependent.

| Arm | Decisions | p50 ms | p95 ms | p99 ms | Two stages |
|---|---:|---:|---:|---:|---:|
| zero | 168000 | 0.000238 | 0.000482 | 0.000661 | — |
| own_line_h_H | 168000 | 0.000772 | 0.001353 | 0.001828 | — |
| corridor_merge_pacing | 168000 | 0.000695 | 0.001180 | 0.001506 | — |
| analytic_optimal_hold | 168000 | 0.000499 | 0.001513 | 0.001987 | — |
| L0_MPC | 134400 | 0.192340 | 0.309152 | 0.415870 | 75.0% |
| L_MPC | 134400 | 0.210028 | 0.354366 | 0.480352 | 75.0% |

These are synthetic fast-model development estimates. Independent day contrasts appear in JSON. They do not establish real-network transfer or qualify a learned policy.
