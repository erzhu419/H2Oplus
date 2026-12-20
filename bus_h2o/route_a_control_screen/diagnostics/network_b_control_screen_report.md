# Network B coordination and transfer

L0_MPC matched or beat own_line_h_H in **28/28** coupled and **28/28** uncoupled cells by six-day mean core Y. L_MPC beat L0_MPC and every baseline in **16/16** coupled recurring cell means and **70/96** individual day-cell comparisons. The two MPC arms agreed on every reported fast outcome in **168/168** uncoupled trials.

The fast screen paired six arms on 336 immutable manifests from 6 held-out days 9941–9946. Each line direction has 20 core cycles at H = 360 s or 12 at H = 600 s. Departures have a half-period stagger and a random origin. Capacity is 50, transfer share is 10% and signals are off. Coupled demand has 70% flexible local riders and one berth. Its uncoupled twin uses the same entry times and OD pairs, captive service and four berths. All runs drained and reconciled passenger IDs.

Core entries span [1800, 9000) s. Service continues to 12600 s and vehicles must retire before 14400 s. Core Y is twice waiting plus riding, in seconds per passenger, including unfinished journeys. Means weight days and cells equally. G is L0_MPC minus L_MPC. DD subtracts uncoupled G from coupled G. Positive differences favor the second arm.

Single shocks affect one B eastbound approach. Recurring shocks use paired standard Gaussian draws scaled by σ over all 80 or 48 core launches. Both approach links must land on the one-second SUMO clock, so each receives the nearest integer to half the shock. Total delays are clipped to [−90, 150] s at H = 360 s and [−90, 250] s at H = 600 s. The −90 s floor preserves a 70 s minimum link time. Clipping shifts the mean slightly positive. Rounding can yield zero. The earlier Track 3 report used continuous shocks and predates the three-second protection after the last exchange. The table compares all arms on the same updated service clock.

## Fast estimates by headway

| Panel | Coupled G | Uncoupled G | DD | Positive DD days | Own − L0 | Own − live | Best other − live |
|---|---:|---:|---:|---:|---:|---:|---:|
| H360_single | +1.138762 | +0.000000 | +1.138762 | 6/6 | +12.171314 | +13.310075 | +1.138762 |
| H360_sigma_45 | +1.849080 | +0.000000 | +1.849080 | 6/6 | +15.344015 | +17.193095 | +1.849080 |
| H360_sigma_75 | +5.313043 | +0.000000 | +5.313043 | 6/6 | +14.805690 | +20.118733 | +5.313043 |
| H360_recurring | +3.581061 | +0.000000 | +3.581061 | 6/6 | +15.074852 | +18.655914 | +3.581061 |
| H600_sigma_75 | +0.712572 | +0.000000 | +0.712572 | 5/6 | +22.598589 | +23.311162 | +0.712572 |
| H600_sigma_120 | +4.054210 | +0.000000 | +4.054210 | 6/6 | +21.015871 | +25.070081 | +4.054210 |
| H600_recurring | +2.383391 | +0.000000 | +2.383391 | 6/6 | +21.807230 | +24.190621 | +2.383391 |

## Coupled trade-offs

Changes are live minus restricted. Waiting and riding are unweighted seconds per core passenger. Completion is in percentage points. Background Y covers warm-up and tail riders. Bus hours cover the entire simulated day.

| Panel | Δ waiting | Δ riding | Δ core completion | Δ background Y | Δ bus hours |
|---|---:|---:|---:|---:|---:|
| H360_single | -0.040013 | -1.058736 | +0.000000 | -1.094136 | -0.053441 |
| H360_sigma_45 | -1.266984 | +0.684887 | +0.000000 | -1.444618 | +0.027836 |
| H360_sigma_75 | -2.879219 | +0.445395 | +0.000000 | -1.914803 | +0.026840 |
| H360_recurring | -2.073101 | +0.565141 | +0.000000 | -1.679711 | +0.027338 |
| H600_sigma_75 | -1.386162 | +2.059751 | +0.000000 | +1.419435 | +0.070278 |
| H600_sigma_120 | -3.745956 | +3.437703 | +0.000000 | +0.683777 | +0.121921 |
| H600_recurring | -2.566059 | +2.748727 | +0.000000 | +1.051606 | +0.096100 |

## Paired fast cell contrasts

Own denotes own_line_h_H. Best other is the best mean among L0_MPC and the four baselines. All three benchmark comparisons use coupled service.

| H | Regime | ρ | Pressure | Coupled G | Uncoupled G | DD | Own − L0 | Own − live | Best other − live |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 360 | single_-90 | 0.5 | 0.6 | +1.526215 | +0.000000 | +1.526215 | +17.261545 | +18.787760 | +1.526215 |
| 360 | single_-90 | 0.5 | 1.0 | +1.911302 | +0.000000 | +1.911302 | +0.484375 | +2.395677 | +1.911302 |
| 360 | single_-90 | 2.0 | 0.6 | +1.172830 | +0.000000 | +1.172830 | +19.906684 | +21.079514 | +0.955990 |
| 360 | single_-90 | 2.0 | 1.0 | +0.153125 | +0.000000 | +0.153125 | +7.012865 | +7.165990 | +0.153125 |
| 360 | single_+90 | 0.5 | 0.6 | +1.040278 | +0.000000 | +1.040278 | +18.252170 | +19.292448 | +1.040278 |
| 360 | single_+90 | 0.5 | 1.0 | +1.829427 | +0.000000 | +1.829427 | +2.012083 | +3.841510 | +1.829427 |
| 360 | single_+90 | 2.0 | 0.6 | +0.957986 | +0.000000 | +0.957986 | +20.510851 | +21.468837 | +0.844878 |
| 360 | single_+90 | 2.0 | 1.0 | -0.023073 | +0.000000 | -0.023073 | +8.106198 | +8.083125 | -0.023073 |
| 360 | single_+150 | 0.5 | 0.6 | +1.793576 | +0.000000 | +1.793576 | +18.939583 | +20.733160 | +1.793576 |
| 360 | single_+150 | 0.5 | 1.0 | +2.301771 | +0.000000 | +2.301771 | +3.227760 | +5.529531 | +2.301771 |
| 360 | single_+150 | 2.0 | 0.6 | +0.963889 | +0.000000 | +0.963889 | +21.144878 | +22.108767 | +0.963889 |
| 360 | single_+150 | 2.0 | 1.0 | +0.037813 | +0.000000 | +0.037813 | +9.196771 | +9.234583 | +0.037812 |
| 360 | sigma_45 | 0.5 | 0.6 | +0.183854 | +0.000000 | +0.183854 | +17.857813 | +18.041667 | +0.183854 |
| 360 | sigma_45 | 0.5 | 1.0 | +5.466354 | +0.000000 | +5.466354 | +5.586458 | +11.052812 | +5.466354 |
| 360 | sigma_45 | 2.0 | 0.6 | +0.850434 | +0.000000 | +0.850434 | +23.699913 | +24.550347 | +0.850434 |
| 360 | sigma_45 | 2.0 | 1.0 | +0.895677 | +0.000000 | +0.895677 | +14.231875 | +15.127552 | +0.895677 |
| 360 | sigma_75 | 0.5 | 0.6 | +3.350694 | +0.000000 | +3.350694 | +16.085677 | +19.436372 | +3.350694 |
| 360 | sigma_75 | 0.5 | 1.0 | +12.466042 | +0.000000 | +12.466042 | +2.479740 | +14.945781 | +12.466042 |
| 360 | sigma_75 | 2.0 | 0.6 | +1.848611 | +0.000000 | +1.848611 | +24.805469 | +26.654080 | +1.848611 |
| 360 | sigma_75 | 2.0 | 1.0 | +3.586823 | +0.000000 | +3.586823 | +15.851875 | +19.438698 | +3.586823 |
| 600 | sigma_75 | 0.5 | 0.6 | +0.023582 | +0.000000 | +0.023582 | +18.965133 | +18.988715 | +0.023582 |
| 600 | sigma_75 | 0.5 | 1.0 | +2.290451 | +0.000000 | +2.290451 | +10.211198 | +12.501649 | +2.290451 |
| 600 | sigma_75 | 2.0 | 0.6 | +0.142940 | +0.000000 | +0.142940 | +37.614294 | +37.757234 | +0.142940 |
| 600 | sigma_75 | 2.0 | 1.0 | +0.393316 | +0.000000 | +0.393316 | +23.603733 | +23.997049 | +0.393316 |
| 600 | sigma_120 | 0.5 | 0.6 | +3.643519 | +0.000000 | +3.643519 | +14.644531 | +18.288050 | +3.643519 |
| 600 | sigma_120 | 0.5 | 1.0 | +10.987240 | +0.000000 | +10.987240 | +2.750174 | +13.737413 | +10.987240 |
| 600 | sigma_120 | 2.0 | 0.6 | +0.166811 | +0.000000 | +0.166811 | +39.290220 | +39.457031 | +0.166811 |
| 600 | sigma_120 | 2.0 | 1.0 | +1.419271 | +0.000000 | +1.419271 | +27.378559 | +28.797830 | +1.419271 |

## Fast core Y by arm

| H | Regime | ρ | Pressure | Topology | zero | own_line_h_H | corridor_merge_pacing | analytic_optimal_hold | L0_MPC | L_MPC |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 360 | single_-90 | 0.5 | 0.6 | coupled | 548.450868 | 560.494618 | 576.854601 | 547.477691 | 543.233073 | 541.706858 |
| 360 | single_-90 | 0.5 | 0.6 | uncoupled | 628.395747 | 648.243056 | 652.407205 | 628.395747 | 619.805382 | 619.805382 |
| 360 | single_-90 | 0.5 | 1.0 | coupled | 595.912552 | 589.440208 | 626.276510 | 594.160313 | 588.955833 | 587.044531 |
| 360 | single_-90 | 0.5 | 1.0 | uncoupled | 675.896927 | 670.148385 | 703.264531 | 675.896927 | 668.005833 | 668.005833 |
| 360 | single_-90 | 2.0 | 0.6 | coupled | 728.753559 | 748.714583 | 751.174132 | 728.591059 | 728.807899 | 727.635069 |
| 360 | single_-90 | 2.0 | 0.6 | uncoupled | 769.541233 | 789.917014 | 795.506597 | 769.541233 | 769.077951 | 769.077951 |
| 360 | single_-90 | 2.0 | 1.0 | coupled | 755.569740 | 762.538854 | 791.728958 | 755.569740 | 755.525990 | 755.372865 |
| 360 | single_-90 | 2.0 | 1.0 | uncoupled | 796.720417 | 801.551042 | 841.399010 | 796.720417 | 797.197604 | 797.197604 |
| 360 | single_+90 | 0.5 | 0.6 | coupled | 548.732205 | 562.045313 | 578.019010 | 548.231858 | 543.793142 | 542.752865 |
| 360 | single_+90 | 0.5 | 0.6 | uncoupled | 628.580382 | 649.132812 | 656.179514 | 628.580382 | 620.544358 | 620.544358 |
| 360 | single_+90 | 0.5 | 1.0 | coupled | 596.251354 | 592.236302 | 628.732656 | 595.352083 | 590.224219 | 588.394792 |
| 360 | single_+90 | 0.5 | 1.0 | uncoupled | 676.143646 | 671.897552 | 704.845312 | 676.143646 | 669.167917 | 669.167917 |
| 360 | single_+90 | 2.0 | 0.6 | coupled | 729.817361 | 750.441319 | 763.878733 | 729.817361 | 729.930469 | 728.972483 |
| 360 | single_+90 | 2.0 | 0.6 | uncoupled | 770.747222 | 791.336372 | 806.171441 | 770.747222 | 770.297049 | 770.297049 |
| 360 | single_+90 | 2.0 | 1.0 | coupled | 756.695781 | 764.673958 | 801.785833 | 756.695781 | 756.567760 | 756.590833 |
| 360 | single_+90 | 2.0 | 1.0 | uncoupled | 797.658906 | 802.745208 | 849.212135 | 797.658906 | 798.092760 | 798.092760 |
| 360 | single_+150 | 0.5 | 0.6 | coupled | 550.949913 | 564.554688 | 585.054514 | 549.579861 | 545.615104 | 543.821528 |
| 360 | single_+150 | 0.5 | 0.6 | uncoupled | 629.655208 | 650.580208 | 661.686979 | 629.655208 | 621.373438 | 621.373438 |
| 360 | single_+150 | 0.5 | 1.0 | coupled | 598.224167 | 595.670677 | 637.900260 | 597.437396 | 592.442917 | 590.141146 |
| 360 | single_+150 | 0.5 | 1.0 | uncoupled | 677.710677 | 673.202448 | 713.712135 | 677.710677 | 670.615573 | 670.615573 |
| 360 | single_+150 | 2.0 | 0.6 | coupled | 731.322135 | 752.398177 | 774.739497 | 731.414410 | 731.253299 | 730.289410 |
| 360 | single_+150 | 2.0 | 0.6 | uncoupled | 771.734201 | 792.661285 | 817.758594 | 771.734201 | 771.284028 | 771.284028 |
| 360 | single_+150 | 2.0 | 1.0 | coupled | 758.761250 | 767.797344 | 814.806250 | 758.761250 | 758.600573 | 758.562760 |
| 360 | single_+150 | 2.0 | 1.0 | uncoupled | 798.811406 | 804.365260 | 861.071667 | 798.811406 | 799.225990 | 799.225990 |
| 360 | sigma_45 | 0.5 | 0.6 | coupled | 578.627257 | 576.866493 | 591.377431 | 567.128559 | 559.008681 | 558.824826 |
| 360 | sigma_45 | 0.5 | 0.6 | uncoupled | 647.406076 | 655.161806 | 665.209201 | 647.406076 | 634.995052 | 634.995052 |
| 360 | sigma_45 | 0.5 | 1.0 | coupled | 631.052500 | 612.587500 | 636.306771 | 613.957240 | 607.001042 | 601.534688 |
| 360 | sigma_45 | 0.5 | 1.0 | uncoupled | 692.331979 | 686.606562 | 710.736771 | 692.331979 | 678.219740 | 678.219740 |
| 360 | sigma_45 | 2.0 | 0.6 | coupled | 744.864670 | 767.628385 | 798.618056 | 744.664062 | 743.928472 | 743.078038 |
| 360 | sigma_45 | 2.0 | 0.6 | uncoupled | 780.814757 | 807.447569 | 832.912587 | 780.814757 | 780.688368 | 780.688368 |
| 360 | sigma_45 | 2.0 | 1.0 | coupled | 771.561875 | 785.220990 | 830.312396 | 771.496979 | 770.989115 | 770.093438 |
| 360 | sigma_45 | 2.0 | 1.0 | uncoupled | 807.692865 | 823.293542 | 863.095000 | 807.692865 | 807.043125 | 807.043125 |
| 360 | sigma_75 | 0.5 | 0.6 | coupled | 607.856424 | 591.053906 | 610.306510 | 581.940972 | 574.968229 | 571.617535 |
| 360 | sigma_75 | 0.5 | 0.6 | uncoupled | 665.787240 | 663.220920 | 690.754253 | 665.787240 | 645.897309 | 645.897309 |
| 360 | sigma_75 | 0.5 | 1.0 | coupled | 666.374583 | 633.915000 | 653.510729 | 634.303490 | 631.435260 | 618.969219 |
| 360 | sigma_75 | 0.5 | 1.0 | uncoupled | 717.214479 | 697.375833 | 737.326198 | 717.214479 | 689.614635 | 689.614635 |
| 360 | sigma_75 | 2.0 | 0.6 | coupled | 760.429167 | 782.842535 | 828.529774 | 758.119878 | 758.037066 | 756.188455 |
| 360 | sigma_75 | 2.0 | 0.6 | uncoupled | 791.479514 | 819.087500 | 864.759028 | 791.479514 | 790.621354 | 790.621354 |
| 360 | sigma_75 | 2.0 | 1.0 | coupled | 791.670365 | 805.220781 | 858.952396 | 789.865990 | 789.368906 | 785.782083 |
| 360 | sigma_75 | 2.0 | 1.0 | uncoupled | 820.186719 | 839.500937 | 893.178542 | 820.186719 | 818.024323 | 818.024323 |
| 600 | sigma_75 | 0.5 | 0.6 | coupled | 765.326678 | 766.919705 | 786.115307 | 758.221209 | 747.954572 | 747.930990 |
| 600 | sigma_75 | 0.5 | 0.6 | uncoupled | 894.119502 | 903.947483 | 926.843171 | 894.119502 | 884.341869 | 884.341869 |
| 600 | sigma_75 | 0.5 | 1.0 | coupled | 813.348698 | 802.939844 | 830.702170 | 802.759896 | 792.728646 | 790.438194 |
| 600 | sigma_75 | 0.5 | 1.0 | uncoupled | 935.914497 | 940.867101 | 970.989670 | 935.914497 | 921.786806 | 921.786806 |
| 600 | sigma_75 | 2.0 | 0.6 | coupled | 954.351273 | 988.980613 | 1026.307726 | 954.094907 | 951.366319 | 951.223380 |
| 600 | sigma_75 | 2.0 | 0.6 | uncoupled | 1018.583912 | 1058.919416 | 1093.076100 | 1018.583912 | 1017.499711 | 1017.499711 |
| 600 | sigma_75 | 2.0 | 1.0 | coupled | 988.582465 | 1009.959375 | 1063.902257 | 988.582465 | 986.355642 | 985.962326 |
| 600 | sigma_75 | 2.0 | 1.0 | uncoupled | 1049.450781 | 1077.615017 | 1129.252170 | 1049.450781 | 1047.561632 | 1047.561632 |
| 600 | sigma_120 | 0.5 | 0.6 | coupled | 795.656105 | 785.804109 | 809.371817 | 778.541233 | 771.159578 | 767.516059 |
| 600 | sigma_120 | 0.5 | 0.6 | uncoupled | 911.925347 | 916.947772 | 951.021123 | 911.925347 | 899.645978 | 899.645978 |
| 600 | sigma_120 | 0.5 | 1.0 | coupled | 854.761111 | 828.635764 | 851.036372 | 829.510069 | 825.885590 | 814.898351 |
| 600 | sigma_120 | 0.5 | 1.0 | uncoupled | 959.565885 | 959.078906 | 992.976823 | 959.565885 | 942.863976 | 942.863976 |
| 600 | sigma_120 | 2.0 | 0.6 | coupled | 975.068287 | 1010.401910 | 1059.334201 | 973.701244 | 971.111690 | 970.944878 |
| 600 | sigma_120 | 2.0 | 0.6 | uncoupled | 1033.674624 | 1077.888166 | 1127.083478 | 1033.674624 | 1032.095197 | 1032.095197 |
| 600 | sigma_120 | 2.0 | 1.0 | coupled | 1013.178299 | 1035.623351 | 1090.407292 | 1013.178299 | 1008.244792 | 1006.825521 |
| 600 | sigma_120 | 2.0 | 1.0 | uncoupled | 1066.624479 | 1098.628559 | 1158.752431 | 1066.624479 | 1062.144965 | 1062.144965 |

## Causal forecasts and calibration

Both twins use the fresh tracker’s neutral timetable, published OD rates, own-line service history, current load, eligible queue and available seats. L0 imputes the rival’s half-period stagger. L adds observed departures and updated cross-line ETAs where riders or a berth are shared. Launch reveals approach speed. Neither controller receives a future delay, passenger tape, noise scale or pressure multiplier.

Each line’s realized pre-merge load estimates demand. The first bus, which has a partial collection interval, is excluded. The cumulative mean includes one nominal bus as a prior. Nominal excess demand at the interchange is a periodic feeder pulse. Historical entries pooled over training days 9801–9802 put its phase at H/2. Only the expected batch size and clock enter the forecast. No evaluation arrivals set this prior.

Each twin exhausts up to four remaining decision stages, then executes only the first command. All stages use 0–60 s in 15 s increments. The first adds the rounded own-line rule and a feasible feeder connection. Each path is common across eight equiprobable rate (±15%), link time (±4.5%) and ETA (±12 s) scenarios. The objective integrates queue waiting, ride delay, capacity displacement and berth blocking. Displaced boardings alter the next bus’s dwell and downstream gaps. A further nominal service closes the wait integral. At stop 6 the focal and follower marginal alighting costs cancel under equal nominal through loads. A fluid approximation cannot resolve individual boardings, stochastic order changes or unequal loads. The linear follower dwell response to gap changes can overstate time saved when capacity binds. The fast and live evaluations use individual riders.

A dimensionless penalty multiplies the squared front–back imbalance, weighted by stream arrival rate and door utilization. Each twin and topology independently selects one scalar by minimum mean training Y over days 9801–9802 and all 28 cells. Both headways share each frozen fit. G compares the two separately calibrated policies. It combines the sensor change with any difference in selected penalty. JSON contains the training grid and scores.

| Twin and topology | Penalty |
|---|---:|
| uncoupled_L0_MPC | 0.25 |
| uncoupled_L_MPC | 0.25 |
| coupled_L0_MPC | 0.25 |
| coupled_L_MPC | 4.0 |

Policy timing includes extracting MPC forecasts. The final platform only discharges riders. MPC makes no decision there. Times depend on the host.

| Arm | Decisions | p50 ms | p95 ms | p99 ms | Counts at depths 1, 2, 3, 4 |
|---|---:|---:|---:|---:|---|
| zero | 208320 | 0.000627 | 0.002322 | 0.003381 | — |
| own_line_h_H | 208320 | 0.001728 | 0.005096 | 0.007070 | — |
| corridor_merge_pacing | 208320 | 0.001592 | 0.005333 | 0.007501 | — |
| analytic_optimal_hold | 208320 | 0.001387 | 0.004879 | 0.008251 | — |
| L0_MPC | 166656 | 0.613245 | 5.674654 | 9.293278 | 41664, 41664, 41664, 41664 |
| L_MPC | 166656 | 0.620966 | 5.670229 | 9.356429 | 41664, 41664, 41664, 41664 |

## Native SUMO 1.25.0 transfer

Seeds 9941 and 9942 use ρ = 0.5 and pressure 1.0. Each engine recomputes all four policies from its own tracker on the identical hashed manifest. The controller fits remain frozen. Dedicated parallel through lanes split the four berths equally between carriers in the captive control, removing shared merge and parking reinsertion delays. The coupled corridor keeps one physical berth. Fast admission includes acceleration into a cleared berth and the second berth’s longitudinal offset on parallel lanes.

An initial transfer check found rear-berth timing differences in the two H = 360 uncoupled zero-hold episodes. Two-bus fixtures isolated the effect. The results below use a complete rerun with the corrected movement clock and unchanged policy parameters. This is an implementation parity check on the specified seeds.

The table gives means in seconds per core passenger. The first four columns of scores use coupled service. G is L0_MPC minus L_MPC, Own gain is own_line_h_H minus L_MPC and DD subtracts uncoupled G from coupled G.

| H | Regime | Engine | zero | own_line_h_H | L0_MPC | L_MPC | G | Own gain | Uncoupled G | DD |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 360 | sigma_75 | fast | 665.104063 | 628.038750 | 627.648906 | 616.049688 | 11.599219 | 11.989062 | 0.000000 | 11.599219 |
| 360 | sigma_75 | sumo | 665.104063 | 628.038750 | 627.648906 | 616.049688 | 11.599219 | 11.989062 | 0.000000 | 11.599219 |
| 600 | sigma_120 | fast | 843.466146 | 823.870573 | 818.852604 | 810.055469 | 8.797135 | 13.815104 | 0.000000 | 8.797135 |
| 600 | sigma_120 | sumo | 843.466146 | 823.870573 | 818.852604 | 810.055469 | 8.797135 | 13.815104 | 0.000000 | 8.797135 |

Exact agreement requires equality of every common metric, all decision and terminal records keyed by vehicle and stop, and every passenger’s boarding time, alighting time and denial count. JSON retains both passenger ledger digests. The premature count checks minimum dwell, commanded release and three seconds from last exchange. SUMO stop and trip XML were reconciled independently with live events.

| H | Exact episodes | Visits | Passenger differences | Premature | Missed | Teleports | Warnings | Max absolute ΔY | Verification |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 360 | 16/16 | 22400 | 0/89600 | 0 | 0 | 0 | 0 | 0.000000000 | PASS |
| 600 | 16/16 | 13440 | 0/53760 | 0 | 0 | 0 | 0 | 0.000000000 | PASS |


These synthetic development estimates do not establish transfer to a real city or qualify a learned controller.
