# Changsha holding limits, trajectory failures and accounting bridge

**Two different road blockages account for 4/24 inherited failures.** The b9101 bus queued behind a car inside signalized J385. The b9102 bus yielded at an upstream priority merge with a backed-up receiving lane. Both had zero hold at their preceding stops. The earlier holding history may have affected exposure. A1’s eight-cell core Y is bounded by [1,968.11, 9,500.40] s per entrant.

**The refit kept the timetable offsets and MPC settings.** The selected timetable’s voted floor changed from 1,205 to 927 cells. Across 24 paired fast cells, refit minus original mean core Y in seconds per entrant was F -0.019, L0 -0.049, L -0.158. Relative to A0 on the same schedule, the number of cells requiring more vehicles was F 24, L0 21, L 24 out of 24 each. The three arms missed 2,606 connections in the frozen A0 assignments. The cap alone does not establish fleet neutrality.

**The metric change alone cannot measure a rider benefit.** Native SUMO supplies 19 exact decompositions out of 21 controller–demand pairs. Failed simulations leave 2 paths undefined. The legacy statistic weights sampled completed legs. Route A counts all entrants and doubles the weight of waiting. The categorical SAC study uses a separate corridor.

This audit uses native SUMO and libsumo 1.25.0 alongside the calibrated Route A simulator. Controller comparisons are paired within each engine. The only cross-engine differences shown are fidelity checks. Changsha RL remains deferred.

## J385 live SUMO trajectory audit

SUMO 1.25.0 via libsumo, service_v2, s_0, no shock or trip cap. Common h_H after 18000 s in continued operations. Jitter 120 s. This forensic grid is distinct from the cap refit.

The inherited panel retains **4/24 failures**, all four nominal A1 runs. These are two days, each observed with two horizons. A1 failed 4/8 across both demand levels, A0 failed 0/4, A2 failed 0/8 and F failed 0/4. The extra A0 continued and F finite runs are paired checks outside that denominator.

The inherited XML marks `J385` as a traffic light. Program 0 cycles through six phases over 90 s. The direct approaches include `E_J422_J385.210` and `E_J389_J385.210`. The earlier dossier's `E_J389_J385.150_1` is the bus-only lane serving `406X23`. Its next junction is a separate priority merge before the 334.36 m approach to the light. The JSON geometry retains exact XML for both junctions, their connections and the signal program.

### Paired replays

| Block | Horizon (s) | Arm | End tick | 60 s crossings | Local teleports (all vehicles) | 705X_9 peak wait | 406X_14 peak wait | Core Y |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 9101 | 24000 | `A0_zero` | 24000 | 841 | 2 | 30 | 0 | 2279.877 |
| 9101 | 28800 | `A0_zero` | 28800 | 841 | 2 | 30 | 0 | 2289.734 |
| 9101 | 24000 | `A1_h_H` | 11024 | 957 | 5 | 300 | unobserved | failed |
| 9101 | 28800 | `A1_h_H` | 11024 | 957 | 5 | 300 | unobserved | failed |
| 9101 | 24000 | `A2_causal_h_H_60` | 24000 | 848 | 1 | 0 | 0 | 2169.461 |
| 9101 | 28800 | `A2_causal_h_H_60` | 28800 | 848 | 1 | 0 | 0 | 2182.152 |
| 9101 | 24000 | `F_closed_v2` | 24000 | 909 | 2 | 210 | 0 | 2176.278 |
| 9101 | 28800 | `F_closed_v2` | 28800 | 909 | 2 | 210 | 0 | 2191.649 |
| 9102 | 24000 | `A1_h_H` | 12510 | 1753 | 27 | 142 | 300 | failed |
| 9102 | 28800 | `A1_h_H` | 12510 | 1753 | 27 | 142 | 300 | failed |

Counts are local to the recorded lanes and end at the strict guard or horizon. The b9102 recorder additionally covers the upstream merge. Waits are in seconds.

### Isolated sensitivity on the unmodified map

The negative control inserts a pair of buses simultaneously 25 m upstream on the two straight-through movements at each of the 90 signal offsets. It uses the native Bus type at speed factor 1 and removes stops, holds and other traffic. There were 0/180 teleports and a maximum wait of 51 s. This tests whether the crossing alone is sufficient. It neither identifies every incident cause nor changes any inherited outcome.

### Conservative accounting

Hard failure on any bus teleport. Bounds use all original cohort members. Each lower endpoint keeps only valid accrued 2W+V and completions. Upper welfare adds 2 seconds per unresolved person-second until the horizon, starting at the later of cutoff or floored entry. Upper completion is 1. No recovery or subsequent service is imputed.

| A1 block | Horizon (s) | Bus | Actual approach | Teleport / abort (s) | Core Y envelope (s/person) | Core completion |
|---|---:|---|---|---:|---:|---:|
| 9101 | 24000 | `705X_9` | `E_J422_J385.210_1` | 11023 / 11024 | [633.27, 14,109.09] | [32.57%, 100.00%] |
| 9101 | 28800 | `705X_9` | `E_J422_J385.210_1` | 11023 / 11024 | [633.27, 20,582.51] | [32.57%, 100.00%] |
| 9102 | 24000 | `406X_14` | `E_J389_J385.150_1` | 12509 / 12510 | [857.05, 11,521.12] | [42.66%, 100.00%] |
| 9102 | 28800 | `406X_14` | `E_J389_J385.150_1` | 12509 / 12510 | [857.05, 17,026.21] | [42.66%, 100.00%] |

| Continued A1 | Background N | Background Y | Combined Y |
|---|---:|---:|---:|
| 9101 | 9066 | [0.00, 14,338.13] | [395.49, 18,237.86] |
| 9102 | 9092 | [0.00, 14,346.31] | [534.67, 16,018.16] |

Weighting the eight inherited A1 episodes equally gives a core Y interval of [1,968.11, 9,500.40] s/person and completion [66.30%, 97.50%]. These deterministic bounds express missing outcomes. They are not confidence intervals.

Each `j385_b{block}_{arm}_{horizon}.jsonl.gz` contains time-ordered frames. The matching `.json.gz` holds full routes, insertion and arrival records, stop decisions, guard status and warnings. The summary records both SHA-256 digests and defines tuple fields under `trace_fields`. Null arrivals indicate censoring. The live elapsed-time convention places a teleport on the tick immediately before it is reported by TraCI.

Reproduce from the project root using `LIBSUMO_AS_TRACI=1 OPENBLAS_NUM_THREADS=1 python -B -m bus_h2o.phase3_changsha_bridge.j385_forensics --workers 6`.

### Why the two buses stopped

| Block | Bus | XML junction type | Last stop / depart / hold (s) | Prior hold ticks | 60 s tick | m / m per s at 60 s | Riders | Leader / ticks | Gap (m) | Foes | Teleport tick |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9101 | 705X_9 | traffic_light | 705X16 / 10541 / 0 | 118 | 10783 | 422.634821 / 0.00 | 50 | 34376 / 299 | 0.016819 | 2 | 11023 |
| 9102 | 406X_14 | priority | 406X23 / 12208 / 0 | 12 | 12269 | 29.573397 / 0.00 | 30 | 46500 / 300 | 0.436603 | 23 | 12509 |

**b9101.** 705X_9 faced a straight movement on link 5. SUMO reported 139 protected-green ticks in its last 300 s of waiting. Social vehicle 34376 occupied `:J385_5_0` in front of it for 299 ticks. That car teleported due to a jam at 11022 s. The bus still faced red at 11023 s. Its teleport ended on `E_J385_J370_1` in the same tick. The ledger ends before the teleport, so no credit is given for later service.

**b9102.** 406X_14 had a minor straight movement at the upstream merge. Its next signal was 364.937 m away at the 60 s threshold. Social vehicle 46500 occupied the priority movement for 300 observations. The receiving lane `E_J389_J385.210_0` had 44 of 44 vehicles below 0.1 m/s at the threshold. The queue later eased. A reported open link alone does not ensure room to enter. The bus remained behind the same car when SUMO began teleporting it. The guard stopped observation before re-entry.

The b9101 finite zero-hold replay also recorded 2 local social-vehicle teleports. Both failed buses had left their stops. Neither was in a service visit during its 300 s road wait. The fault mechanism is consistent with an occupied intersection and queue spillback. Earlier holds could change arrival times and local traffic, so these observations cannot isolate a particular earlier action or establish a permanent network defect. No map edit was evaluated.

For each block, SHA-256 over the complete uncompressed trace agreed across the two horizons. The joint JSON retains the 300 one-second observations per failure prefix, routes, five witness frames per bus, and the full local XML. The raw archives include every observed wait from 59 s and every local teleport. SUMO measures the reported leader gap relative to the minimum clearance. A foe is a potential conflict.

#### Inherited XML for the affected movements

Network SHA-256 `498b59d067d94b44ff5f204e1fd3df1860d29ad74dfe5586cc71713a7b1cdd9b`. The JSON preserves original line endings.

```xml
<junction id="J385" type="traffic_light" x="20103.43" y="14801.05" incLanes="E_J389_J385.210_0 E_J389_J385.210_1 E_J422_J385.210_0 E_J422_J385.210_1 E_J422_J385.210_2 E_J401_J385.1410_0 E_J401_J385.1410_1 E_J370_J385_0 E_J370_J385_1 E_J370_J385_2" intLanes=":J385_0_0 :J385_1_0 :J385_1_1 :J385_14_0 :J385_4_0 :J385_5_0 :J385_15_0 :J385_7_0 :J385_8_0 :J385_8_1 :J385_16_0 :J385_11_0 :J385_12_0 :J385_17_0" shape="20095.25,14817.55 20112.58,14816.93 20113.23,14814.53 20114.13,14813.66 20115.41,14813.01 20117.06,14812.59 20119.10,14812.39 20118.17,14788.96 20115.21,14788.63 20114.20,14788.10 20113.50,14787.35 20113.12,14786.35 20113.05,14785.12 20094.78,14783.97 20093.64,14787.23 20092.40,14788.39 20090.71,14789.24 20088.57,14789.78 20085.99,14790.01 20086.66,14813.79 20089.25,14813.82 20091.38,14814.10 20093.04,14814.61 20094.24,14815.35 20094.97,14816.33">
        <request index="0"  response="00000000000000" foes="00000000000000" cont="0"/>
        <request index="1"  response="11100001100000" foes="11110001100000" cont="0"/>
        <request index="2"  response="11100001100000" foes="11110001100000" cont="0"/>
        <request index="3"  response="10001101100000" foes="10001101100000" cont="1"/>
        <request index="4"  response="00000000000000" foes="00001100000000" cont="0"/>
        <request index="5"  response="00000000001000" foes="10001100001110" cont="0"/>
        <request index="6"  response="01010000001000" foes="11011100001110" cont="1"/>
        <request index="7"  response="00000000000000" foes="00000000000000" cont="0"/>
        <request index="8"  response="11000001110000" foes="11000001111000" cont="0"/>
        <request index="9"  response="11000001110000" foes="11000001111000" cont="0"/>
        <request index="10" response="11000001000110" foes="11000001000110" cont="1"/>
        <request index="11" response="00000000000000" foes="00000000000110" cont="0"/>
        <request index="12" response="00010000000000" foes="00011101000110" cont="0"/>
        <request index="13" response="00010001101000" foes="00011101101110" cont="1"/>
    </junction>
<tlLogic id="J385" type="static" programID="0" offset="0">
        <phase duration="38" state="rrrrGGgrrrrGGg"/>
        <phase duration="3"  state="rrrryygrrrryyg"/>
        <phase duration="6"  state="rrrrrrGrrrrrrG"/>
        <phase duration="3"  state="rrrrrryrrrrrry"/>
        <phase duration="37" state="GGGgrrrGGGgrrr"/>
        <phase duration="3"  state="yyyyrrryyyyrrr"/>
    </tlLogic>
<connection from="E_J422_J385.210" to="E_J385_J370" fromLane="1" toLane="1" via=":J385_5_0" tl="J385" linkIndex="5" dir="s" state="O"/>
<junction id="cluster_E_J389_J385.180_E_J389_J385.210" type="priority" x="20112.71" y="15166.51" incLanes="E_J389_J385.150_0 E_J389_J385.150_1 E_J389_J385.150_2 E_J389_J385.150_3" intLanes=":cluster_E_J389_J385.180_E_J389_J385.210_0_0 :cluster_E_J389_J385.180_E_J389_J385.210_0_1 :cluster_E_J389_J385.180_E_J389_J385.210_0_2" shape="20098.79,15181.96 20113.18,15181.50 20112.23,15151.52 20105.83,15151.72 20105.45,15158.27 20104.12,15163.01 20100.50,15170.67 20099.17,15175.41">
        <request index="0" response="010" foes="010" cont="0"/>
        <request index="1" response="000" foes="001" cont="0"/>
        <request index="2" response="000" foes="000" cont="0"/>
    </junction>
<connection from="E_J389_J385.150" to="E_J389_J385.210" fromLane="1" toLane="0" via=":cluster_E_J389_J385.180_E_J389_J385.210_0_0" dir="s" state="m"/>
<connection from="E_J389_J385.150" to="E_J389_J385.210" fromLane="2" toLane="0" keepClear="0" via=":cluster_E_J389_J385.180_E_J389_J385.210_0_1" dir="s" state="M"/>
<connection from="E_J389_J385.150" to="E_J389_J385.210" fromLane="3" toLane="1" keepClear="0" via=":cluster_E_J389_J385.180_E_J389_J385.210_0_2" dir="s" state="M"/>
```

## Holding limits inside the Changsha optimization

The refitted `s_star` is `s*_cap180`, and `s_0` is the published schedule. F, L0 and L in the refit rows stand for `F_closed_v2_cap180`, `L0_MPC_cap180` and `L_MPC_cap180`. Original rows use the earlier policy with a 180 s execution limit. A0 and A1 isolate the schedule and common control rules.

Training uses days 9801–9806. The 12 dispatch cells cross demand with no shock, two translated pulses and the primary speed drop. Each of ten candidate timetables is scored with the trip account already active. The mean interior and background increases must each stay within 5 s per passenger relative to the zero shift. Lowest eligible mean core Y wins. Offsets apply to the two original median-headway groups, with the last slot tapered to protect the fixed tail. The dispatch shift does not count as a stop hold.

| Fit | Plan | Offsets (s) | F cells | Overlay | Core launch SHA-256 |
| --- | --- | --- | --- | --- | --- |
| refit | s_0 | (0, 0) | 926 | vote | 51a5b6ecead197aa9d98c30041ff57c6d68577b017ed6ac914d606bd0faef255 |
| refit | s_star | (0, 150) | 927 | vote | 0efcb53eeeb1e3fc2922f74babbb69958edf6046d6172d38b85e3f5bed19ad0a |
| original | s_0 | (0, 0) | 1207 | vote | 51a5b6ecead197aa9d98c30041ff57c6d68577b017ed6ac914d606bd0faef255 |
| original | s_star | (0, 150) | 1205 | vote | 0efcb53eeeb1e3fc2922f74babbb69958edf6046d6172d38b85e3f5bed19ad0a |

On each schedule, a closed-loop A2 activation earns one vote only when 60 seconds remain available. Three or more of six nominal training days qualify. A trip retains full cells by descending vote count, breaking ties at earlier stops. The overlay search evaluates zero, the voted table and five profiles under the same account. F denotes the voted table and P the selected overlay. The 420 fast runs supply 504 rows because 84 P rows share the identical F policy. A0 requests zero and A1 uses the raw headway rule. A0 also follows the common tail policy.

The original artifacts fit dispatch and floors uncapped. Their MPC search already evaluated both unlimited and 180 s budgets and debited future actions in its beam. The original comparison replays those frozen choices with the execution mask. The new fit evaluates every candidate only at 180 s. Both use the original six-day MPC design, eight forecast tapes, 900 s horizon and beam width eight. Each twin minimizes worst positive excess above 5 s of interior or background harm by demand, then core Y. Positive excess flags a missed target. Training means use different budget mixtures and are not paired effects.

| Fit | Twin | Grid | Price | Reserve H | Reserve s | Excess | Training Y |
| --- | --- | --- | --- | --- | --- | --- | --- |
| refit | L0_MPC | 15 | 0.0 | 12 | 0 | 0.000 | 2428.844 |
| refit | L_MPC | 15 | 0.0 | 12 | 0 | 0.000 | 2426.849 |
| original | L0_MPC | 15 | 0.0 | 12 | 0 | 5.832 | 2421.589 |
| original | L_MPC | 15 | 0.0 | 12 | 0 | 6.208 | 2418.435 |

The restricted twin L0 observes the schedule, raw headways, clock, remaining budget and frozen prior. L additionally observes current load, eligible queues and their arrival histories, measured link speed and other bus positions. Live SUMO uses stop and vehicle subscriptions and physical AVL distances. Both use the same nominal link calibration. A 60 s offline solver timeout prevents a preempted worker from changing the selected action. Scoring checks for zero fallback. No real-time latency claim follows.

### Matched 180 s comparisons

The primary fast panel uses the independently selected s_star for each fit. Each demand averages two blocks × four shocks equally. The pulse moves departures in [6900,7500) by −600 or +600 seconds. The speed intervention multiplies progress by 0.70 on the registered trunk during [8400,9300). Jittered demand uses seeds 9201 and 9202. Background entries resample the unshocked last core hour twice, with seeds 109201 and 109202. Each trial runs all 389 core and 144 common tail trips. From 18,000 s every arm executes h_H with its remaining trip account. Each requested second or fraction consumes one tick. Mandatory exchange and road delays do not spend this budget.

Y is (2W + V) per fixed entrant through 28,800 s. Interior covers core entries in [3600,10800). Background covers entries in [18000,25200). U counts unfinished journeys and R measures physical completion. Decimals in counts, peak and fleet columns are cell means. The JSON retains exact counts, accrued seconds, completion at 24,000 s and final completion. ΔY subtracts the corresponding original arm. Negative changes favor the refit. Clips count commands altered by the actuator across all cells.

| Arm | Fit | Demand | Y | Interior | Background | U core | U bg | R core % | R bg % | Hours | Peak | K | K route | ΔY | Clips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | original | 0.75 | 1833.76 | 1639.20 | 2108.41 | 0.00 | 137.50 | 100.00 | 97.98 | 373.62 | 74.00 | 89.62 | 91.62 | — | 308 |
| A0 | original | 1.0 | 2285.02 | 1700.89 | 3223.81 | 88.88 | 889.00 | 99.41 | 90.21 | 379.13 | 74.50 | 88.88 | 93.00 | — | 264 |
| A0 | original | 1.25 | 3296.30 | 1882.39 | 4598.52 | 540.25 | 2315.38 | 97.12 | 79.54 | 385.01 | 74.50 | 89.50 | 94.00 | — | 93 |
| A0 | refit | 0.75 | 1833.76 | 1639.20 | 2108.41 | 0.00 | 137.50 | 100.00 | 97.98 | 373.62 | 74.00 | 89.62 | 91.62 | +0.000 | 0 |
| A0 | refit | 1.0 | 2285.02 | 1700.89 | 3223.81 | 88.88 | 889.00 | 99.41 | 90.21 | 379.13 | 74.50 | 88.88 | 93.00 | +0.000 | 0 |
| A0 | refit | 1.25 | 3296.30 | 1882.39 | 4598.52 | 540.25 | 2315.38 | 97.12 | 79.54 | 385.01 | 74.50 | 89.50 | 94.00 | +0.000 | 0 |
| A1 | original | 0.75 | 1830.04 | 1641.19 | 2093.21 | 0.00 | 135.50 | 100.00 | 98.01 | 377.71 | 75.50 | 91.00 | 92.50 | — | 376 |
| A1 | original | 1.0 | 2279.60 | 1702.29 | 3207.96 | 89.12 | 882.75 | 99.41 | 90.28 | 383.37 | 76.00 | 90.00 | 93.12 | — | 452 |
| A1 | original | 1.25 | 3270.93 | 1871.90 | 4572.45 | 529.75 | 2293.62 | 97.18 | 79.74 | 389.32 | 76.00 | 91.00 | 94.50 | — | 288 |
| A1 | refit | 0.75 | 1830.04 | 1641.19 | 2093.21 | 0.00 | 135.50 | 100.00 | 98.01 | 377.71 | 75.50 | 91.00 | 92.50 | +0.000 | 0 |
| A1 | refit | 1.0 | 2279.60 | 1702.29 | 3207.96 | 89.12 | 882.75 | 99.41 | 90.28 | 383.37 | 76.00 | 90.00 | 93.12 | +0.000 | 0 |
| A1 | refit | 1.25 | 3270.93 | 1871.90 | 4572.45 | 529.75 | 2293.62 | 97.18 | 79.74 | 389.32 | 76.00 | 91.00 | 94.50 | +0.000 | 0 |
| F | original | 0.75 | 1819.39 | 1646.41 | 2073.16 | 0.00 | 124.50 | 100.00 | 98.17 | 391.03 | 78.50 | 92.00 | 95.88 | — | 7864 |
| F | original | 1.0 | 2253.18 | 1700.42 | 3148.83 | 81.88 | 843.25 | 99.46 | 90.71 | 396.56 | 79.00 | 93.00 | 96.50 | — | 7802 |
| F | original | 1.25 | 3206.92 | 1868.84 | 4490.17 | 497.50 | 2225.62 | 97.35 | 80.34 | 402.39 | 79.50 | 93.38 | 96.62 | — | 7976 |
| F | refit | 0.75 | 1819.32 | 1646.26 | 2073.16 | 0.00 | 124.50 | 100.00 | 98.17 | 391.02 | 78.50 | 92.00 | 95.88 | -0.071 | 0 |
| F | refit | 1.0 | 2253.17 | 1700.42 | 3148.83 | 81.88 | 843.25 | 99.46 | 90.71 | 396.55 | 79.00 | 93.00 | 96.50 | -0.012 | 0 |
| F | refit | 1.25 | 3206.95 | 1868.93 | 4490.17 | 497.50 | 2225.62 | 97.35 | 80.34 | 402.38 | 79.50 | 93.38 | 96.62 | +0.027 | 0 |
| P | original | 0.75 | 1819.39 | 1646.41 | 2073.16 | 0.00 | 124.50 | 100.00 | 98.17 | 391.03 | 78.50 | 92.00 | 95.88 | — | 7864 |
| P | original | 1.0 | 2253.18 | 1700.42 | 3148.83 | 81.88 | 843.25 | 99.46 | 90.71 | 396.56 | 79.00 | 93.00 | 96.50 | — | 7802 |
| P | original | 1.25 | 3206.92 | 1868.84 | 4490.17 | 497.50 | 2225.62 | 97.35 | 80.34 | 402.39 | 79.50 | 93.38 | 96.62 | — | 7976 |
| P | refit | 0.75 | 1819.32 | 1646.26 | 2073.16 | 0.00 | 124.50 | 100.00 | 98.17 | 391.02 | 78.50 | 92.00 | 95.88 | -0.071 | 0 |
| P | refit | 1.0 | 2253.17 | 1700.42 | 3148.83 | 81.88 | 843.25 | 99.46 | 90.71 | 396.55 | 79.00 | 93.00 | 96.50 | -0.012 | 0 |
| P | refit | 1.25 | 3206.95 | 1868.93 | 4490.17 | 497.50 | 2225.62 | 97.35 | 80.34 | 402.38 | 79.50 | 93.38 | 96.62 | +0.027 | 0 |
| L0 | original | 0.75 | 1813.74 | 1632.84 | 2073.16 | 0.00 | 124.50 | 100.00 | 98.17 | 386.57 | 76.00 | 90.00 | 94.50 | — | 852 |
| L0 | original | 1.0 | 2249.08 | 1691.49 | 3148.32 | 82.00 | 843.12 | 99.46 | 90.71 | 391.98 | 77.00 | 89.88 | 94.00 | — | 695 |
| L0 | original | 1.25 | 3197.59 | 1855.67 | 4492.02 | 495.75 | 2228.00 | 97.36 | 80.32 | 397.77 | 77.50 | 90.50 | 94.62 | — | 753 |
| L0 | refit | 0.75 | 1813.50 | 1632.23 | 2073.16 | 0.00 | 124.50 | 100.00 | 98.17 | 386.54 | 76.00 | 90.00 | 94.50 | -0.246 | 0 |
| L0 | refit | 1.0 | 2248.72 | 1690.34 | 3148.32 | 82.00 | 843.12 | 99.46 | 90.71 | 391.94 | 77.00 | 89.88 | 94.00 | -0.363 | 0 |
| L0 | refit | 1.25 | 3198.06 | 1856.06 | 4492.19 | 495.62 | 2228.12 | 97.36 | 80.31 | 397.74 | 77.50 | 90.50 | 94.62 | +0.462 | 0 |
| L | original | 0.75 | 1810.73 | 1626.31 | 2073.16 | 0.00 | 124.50 | 100.00 | 98.17 | 391.17 | 78.50 | 93.50 | 97.50 | — | 852 |
| L | original | 1.0 | 2243.65 | 1680.10 | 3147.89 | 81.88 | 842.75 | 99.46 | 90.72 | 395.71 | 78.50 | 93.38 | 97.62 | — | 694 |
| L | original | 1.25 | 3190.28 | 1841.52 | 4491.93 | 494.62 | 2227.12 | 97.36 | 80.32 | 400.78 | 78.50 | 93.00 | 96.88 | — | 762 |
| L | refit | 0.75 | 1810.47 | 1625.49 | 2073.16 | 0.00 | 124.50 | 100.00 | 98.17 | 391.13 | 78.50 | 93.50 | 97.50 | -0.266 | 0 |
| L | refit | 1.0 | 2243.54 | 1680.02 | 3147.89 | 81.88 | 842.75 | 99.46 | 90.72 | 395.69 | 78.50 | 93.38 | 97.62 | -0.109 | 0 |
| L | refit | 1.25 | 3190.19 | 1841.43 | 4491.93 | 494.62 | 2227.12 | 97.36 | 80.32 | 400.76 | 78.50 | 93.00 | 96.88 | -0.099 | 0 |

#### No-shock comparisons by block

All entries use the 180 s account. Each pair evaluates the original clipped plan and the refitted plan on the same passengers. The A1 rows also separate the effect of the timetable from the effect of changing the floor.

| Block | Demand | Arm | Core Y | Interior | Background | U core | U bg | Hours | Peak | K route | Refit ΔY vs s_0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9101 | 0.75 | A0 | 1816.27 / 1816.27 | 1623.65 / 1623.65 | 2037.95 / 2037.95 | 0.00 / 0.00 | 91.00 / 91.00 | 373.46 / 373.46 | 74.00 / 74.00 | 92.00 / 92.00 | -10.77 |
| 9101 | 0.75 | A1 | 1811.98 / 1811.98 | 1632.11 / 1632.11 | 2017.48 / 2017.48 | 0.00 / 0.00 | 88.00 / 88.00 | 377.42 / 377.42 | 76.00 / 76.00 | 93.00 / 93.00 | -16.19 |
| 9101 | 0.75 | F | 1800.39 / 1800.36 | 1634.22 / 1634.18 | 1993.94 / 1993.94 | 0.00 / 0.00 | 80.00 / 80.00 | 390.74 / 390.72 | 79.00 / 79.00 | 96.00 / 96.00 | -10.36 |
| 9101 | 0.75 | L0 | 1796.58 / 1796.45 | 1622.21 / 1621.80 | 1993.94 / 1993.94 | 0.00 / 0.00 | 80.00 / 80.00 | 386.42 / 386.39 | 76.00 / 76.00 | 94.00 / 94.00 | -10.86 |
| 9101 | 0.75 | L | 1793.43 / 1793.13 | 1616.84 / 1616.25 | 1993.94 / 1993.94 | 0.00 / 0.00 | 80.00 / 80.00 | 391.05 / 391.00 | 79.00 / 79.00 | 98.00 / 98.00 | -10.65 |
| 9101 | 1.00 | A0 | 2271.70 / 2271.70 | 1683.44 / 1683.44 | 3157.00 / 3157.00 | 88.00 / 88.00 | 819.00 / 819.00 | 379.02 / 379.02 | 75.00 / 75.00 | 93.00 / 93.00 | -32.56 |
| 9101 | 1.00 | A1 | 2268.05 / 2268.05 | 1691.92 / 1691.92 | 3138.23 / 3138.23 | 87.00 / 87.00 | 812.00 / 812.00 | 383.18 / 383.18 | 76.00 / 76.00 | 93.00 / 93.00 | -39.93 |
| 9101 | 1.00 | F | 2235.38 / 2235.27 | 1686.01 / 1685.77 | 3071.28 / 3071.28 | 82.00 / 82.00 | 773.00 / 773.00 | 396.39 / 396.38 | 80.00 / 80.00 | 95.00 / 95.00 | -28.55 |
| 9101 | 1.00 | L0 | 2231.73 / 2231.17 | 1675.59 / 1673.99 | 3071.28 / 3071.28 | 82.00 / 82.00 | 773.00 / 773.00 | 391.88 / 391.84 | 78.00 / 78.00 | 94.00 / 94.00 | -24.56 |
| 9101 | 1.00 | L | 2226.34 / 2226.13 | 1664.87 / 1664.43 | 3071.28 / 3071.28 | 82.00 / 82.00 | 773.00 / 773.00 | 395.57 / 395.54 | 79.00 / 79.00 | 98.00 / 98.00 | -26.38 |
| 9101 | 1.25 | A0 | 3266.71 / 3266.71 | 1847.05 / 1847.05 | 4575.94 / 4575.94 | 532.00 / 532.00 | 2305.00 / 2305.00 | 385.00 / 385.00 | 74.00 / 74.00 | 94.00 / 94.00 | -16.48 |
| 9101 | 1.25 | A1 | 3262.56 / 3262.56 | 1859.77 / 1859.77 | 4555.44 / 4555.44 | 527.00 / 527.00 | 2289.00 / 2289.00 | 389.18 / 389.18 | 76.00 / 76.00 | 95.00 / 95.00 | -22.00 |
| 9101 | 1.25 | F | 3187.31 / 3187.50 | 1852.11 / 1852.61 | 4461.41 / 4461.41 | 503.00 / 503.00 | 2205.00 / 2205.00 | 402.36 / 402.35 | 80.00 / 80.00 | 96.00 / 96.00 | -62.09 |
| 9101 | 1.25 | L0 | 3179.82 / 3179.69 | 1837.71 / 1837.11 | 4462.21 / 4462.21 | 504.00 / 504.00 | 2206.00 / 2206.00 | 397.76 / 397.73 | 78.00 / 78.00 | 94.00 / 94.00 | -59.07 |
| 9101 | 1.25 | L | 3176.94 / 3176.97 | 1830.13 / 1830.20 | 4462.31 / 4462.31 | 502.00 / 502.00 | 2206.00 / 2206.00 | 400.68 / 400.66 | 79.00 / 79.00 | 97.00 / 97.00 | -59.62 |
| 9102 | 0.75 | A0 | 1848.50 / 1848.50 | 1647.32 / 1647.32 | 2178.86 / 2178.86 | 0.00 / 0.00 | 184.00 / 184.00 | 373.64 / 373.64 | 74.00 / 74.00 | 91.00 / 91.00 | -9.56 |
| 9102 | 0.75 | A1 | 1845.12 / 1845.12 | 1643.03 / 1643.03 | 2168.94 / 2168.94 | 0.00 / 0.00 | 183.00 / 183.00 | 377.84 / 377.84 | 75.00 / 75.00 | 92.00 / 92.00 | -7.05 |
| 9102 | 0.75 | F | 1834.94 / 1834.82 | 1650.00 / 1649.72 | 2152.39 / 2152.39 | 0.00 / 0.00 | 169.00 / 169.00 | 391.15 / 391.14 | 78.00 / 78.00 | 96.00 / 96.00 | -8.80 |
| 9102 | 0.75 | L0 | 1827.08 / 1826.86 | 1633.74 / 1633.27 | 2152.39 / 2152.39 | 0.00 / 0.00 | 169.00 / 169.00 | 386.59 / 386.57 | 76.00 / 76.00 | 95.00 / 95.00 | -8.94 |
| 9102 | 0.75 | L | 1826.30 / 1825.95 | 1631.49 / 1630.11 | 2152.39 / 2152.39 | 0.00 / 0.00 | 169.00 / 169.00 | 391.12 / 391.09 | 78.00 / 78.00 | 97.00 / 97.00 | -7.68 |
| 9102 | 1.00 | A0 | 2280.98 / 2280.98 | 1699.67 / 1699.67 | 3288.71 / 3288.71 | 86.00 / 86.00 | 958.00 / 958.00 | 379.10 / 379.10 | 74.00 / 74.00 | 93.00 / 93.00 | -30.88 |
| 9102 | 1.00 | A1 | 2275.92 / 2275.92 | 1692.11 / 1692.11 | 3277.95 / 3277.95 | 86.00 / 86.00 | 954.00 / 954.00 | 383.39 / 383.39 | 76.00 / 76.00 | 93.00 / 93.00 | -35.69 |
| 9102 | 1.00 | F | 2255.93 / 2256.02 | 1691.59 / 1691.82 | 3218.87 / 3218.87 | 82.00 / 82.00 | 914.00 / 914.00 | 396.52 / 396.51 | 78.00 / 78.00 | 98.00 / 98.00 | -12.02 |
| 9102 | 1.00 | L0 | 2249.05 / 2248.77 | 1684.05 / 1683.10 | 3218.05 / 3218.05 | 81.00 / 81.00 | 914.00 / 914.00 | 391.90 / 391.87 | 76.00 / 76.00 | 94.00 / 94.00 | -8.11 |
| 9102 | 1.00 | L | 2247.19 / 2247.13 | 1675.74 / 1675.86 | 3216.99 / 3216.99 | 82.00 / 82.00 | 913.00 / 913.00 | 395.63 / 395.62 | 78.00 / 78.00 | 97.00 / 97.00 | -9.91 |
| 9102 | 1.25 | A0 | 3294.60 / 3294.60 | 1879.26 / 1879.26 | 4623.29 / 4623.29 | 535.00 / 535.00 | 2332.00 / 2332.00 | 384.88 / 384.88 | 75.00 / 75.00 | 94.00 / 94.00 | -54.04 |
| 9102 | 1.25 | A1 | 3266.00 / 3266.00 | 1859.59 / 1859.59 | 4589.67 / 4589.67 | 525.00 / 525.00 | 2301.00 / 2301.00 | 389.25 / 389.25 | 76.00 / 76.00 | 94.00 / 94.00 | -58.69 |
| 9102 | 1.25 | F | 3196.09 / 3195.95 | 1844.58 / 1844.26 | 4515.55 / 4515.55 | 485.00 / 485.00 | 2244.00 / 2244.00 | 402.21 / 402.20 | 79.00 / 79.00 | 97.00 / 97.00 | -74.98 |
| 9102 | 1.25 | L0 | 3182.69 / 3182.18 | 1830.40 / 1830.20 | 4519.47 / 4520.46 | 480.00 / 479.00 | 2249.00 / 2250.00 | 397.57 / 397.56 | 77.00 / 77.00 | 95.00 / 95.00 | -70.24 |
| 9102 | 1.25 | L | 3175.28 / 3174.85 | 1814.41 / 1813.65 | 4518.93 / 4518.93 | 480.00 / 480.00 | 2247.00 / 2247.00 | 400.55 / 400.53 | 78.00 / 78.00 | 97.00 / 97.00 | -73.57 |

### Fleet use and terminal connections

Hours and peak use all actual trip intervals [launch, retirement). K is the original minimum path cover with 300 s recovery and zero deadhead on the same line or its reverse. K route uses the same matching restrictions plus the ceiling of the fastest bus-permitted empty move, including internal links. SUMO uses the final route edge end and next first edge start. The fast simulation uses the downstream ends of the terminal stop berths. K route requires readiness by the published successor launch, without credit for late road insertion. Free-flow paths omit congestion, signal delays and driver rules. Both calculations use observed retirement times. The original timetable does not identify a binding vehicle roster.

The table counts increases across all 24 paired s_star cells per arm. A0 uses the same schedule and budget. Original uses the corresponding pre-refit policy. Misses test one deterministic reference matching with its successor IDs fixed, allowing the candidate’s published launch slots. An increased K route requires more vehicles under this model. A missed connection alone may be repairable by changing blocks.

| Arm | Ref | Cells | Mean Δhours | Hours ↑ | Peak ↑ | K ↑ | K route ↑ | Cells with misses | Missed connections |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | Original | 24 | +0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| A0 | A0 | 24 | +0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | Original | 24 | +0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | A0 | 24 | +4.214 | 24 | 24 | 24 | 12 | 24 | 285 |
| F | Original | 24 | -0.011 | 0 | 0 | 0 | 0 | 0 | 0 |
| F | A0 | 24 | +17.397 | 24 | 24 | 24 | 24 | 24 | 989 |
| P | Original | 24 | -0.011 | 0 | 0 | 0 | 0 | 0 | 0 |
| P | A0 | 24 | +17.397 | 24 | 24 | 24 | 24 | 24 | 989 |
| L0 | Original | 24 | -0.029 | 0 | 0 | 0 | 0 | 4 | 4 |
| L0 | A0 | 24 | +12.824 | 24 | 24 | 15 | 21 | 24 | 630 |
| L | Original | 24 | -0.022 | 0 | 0 | 0 | 0 | 0 | 0 |
| L | A0 | 24 | +16.611 | 24 | 24 | 24 | 24 | 24 | 987 |

### Budget sensitivity

Freeze the cap-180 fit, vary only the budget available to decisions and search, and repeat both blocks at all three demands without shocks. The unlimited case retains the 60 s per-decision bound. Each row averages six cells. Increases compare against A0 at the same budget. The 180 s row here is the no-shock subset.

| Arm | Budget | Y | Interior | Background | U core | U bg | R core % | R bg % | Hours | Peak | K | K route | Max s/trip | Max peak | K route ↑ /6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | 60 | 2461.48 | 1730.05 | 3301.38 | 206.33 | 1115.17 | 98.86 | 89.23 | 378.61 | 74.33 | 89.33 | 92.83 | 60 | 75 | 0 |
| A0 | 120 | 2462.85 | 1730.06 | 3308.26 | 206.83 | 1114.83 | 98.86 | 89.24 | 379.07 | 74.33 | 89.33 | 92.83 | 120 | 75 | 0 |
| A0 | 180 | 2463.13 | 1730.07 | 3310.29 | 206.83 | 1114.83 | 98.86 | 89.24 | 379.18 | 74.33 | 89.33 | 92.83 | 180 | 75 | 0 |
| A0 | 300 | 2463.15 | 1730.07 | 3310.81 | 206.83 | 1114.83 | 98.86 | 89.24 | 379.22 | 74.33 | 89.33 | 92.83 | 300 | 75 | 0 |
| A0 | ∞ | 2463.15 | 1730.07 | 3310.90 | 206.83 | 1114.83 | 98.86 | 89.24 | 379.24 | 74.33 | 89.33 | 92.83 | 501 | 75 | 0 |
| A1 | 60 | 2450.38 | 1725.25 | 3286.82 | 204.00 | 1106.33 | 98.88 | 89.32 | 381.69 | 75.17 | 90.33 | 93.33 | 60 | 76 | 3 |
| A1 | 120 | 2453.92 | 1729.41 | 3289.65 | 204.17 | 1104.67 | 98.87 | 89.34 | 383.12 | 75.83 | 90.67 | 93.33 | 120 | 76 | 3 |
| A1 | 180 | 2454.94 | 1729.76 | 3291.29 | 204.17 | 1104.50 | 98.87 | 89.34 | 383.37 | 75.83 | 90.67 | 93.33 | 180 | 76 | 3 |
| A1 | 300 | 2455.07 | 1730.03 | 3291.73 | 204.17 | 1104.50 | 98.87 | 89.34 | 383.44 | 75.83 | 90.67 | 93.33 | 300 | 76 | 3 |
| A1 | ∞ | 2455.07 | 1730.03 | 3291.82 | 204.17 | 1104.50 | 98.87 | 89.34 | 383.46 | 75.83 | 90.67 | 93.33 | 501 | 76 | 3 |
| F | 60 | 2441.06 | 1723.08 | 3270.57 | 201.50 | 1098.00 | 98.89 | 89.40 | 384.56 | 76.17 | 90.83 | 94.33 | 60 | 77 | 6 |
| F | 120 | 2430.14 | 1721.06 | 3253.43 | 198.83 | 1079.17 | 98.91 | 89.59 | 391.17 | 78.00 | 92.00 | 95.50 | 120 | 79 | 6 |
| F | 180 | 2418.32 | 1726.39 | 3235.57 | 192.00 | 1064.17 | 98.94 | 89.74 | 396.55 | 79.00 | 92.83 | 96.33 | 180 | 80 | 6 |
| F | 300 | 2412.19 | 1722.98 | 3227.80 | 189.67 | 1058.67 | 98.95 | 89.81 | 398.71 | 79.50 | 93.33 | 97.33 | 300 | 80 | 6 |
| F | ∞ | 2412.29 | 1723.52 | 3228.08 | 189.67 | 1058.83 | 98.95 | 89.81 | 398.83 | 79.50 | 93.33 | 97.33 | 501 | 80 | 6 |
| P | 60 | 2441.06 | 1723.08 | 3270.57 | 201.50 | 1098.00 | 98.89 | 89.40 | 384.56 | 76.17 | 90.83 | 94.33 | 60 | 77 | 6 |
| P | 120 | 2430.14 | 1721.06 | 3253.43 | 198.83 | 1079.17 | 98.91 | 89.59 | 391.17 | 78.00 | 92.00 | 95.50 | 120 | 79 | 6 |
| P | 180 | 2418.32 | 1726.39 | 3235.57 | 192.00 | 1064.17 | 98.94 | 89.74 | 396.55 | 79.00 | 92.83 | 96.33 | 180 | 80 | 6 |
| P | 300 | 2412.19 | 1722.98 | 3227.80 | 189.67 | 1058.67 | 98.95 | 89.81 | 398.71 | 79.50 | 93.33 | 97.33 | 300 | 80 | 6 |
| P | ∞ | 2412.29 | 1723.52 | 3228.08 | 189.67 | 1058.83 | 98.95 | 89.81 | 398.83 | 79.50 | 93.33 | 97.33 | 501 | 80 | 6 |
| L0 | 60 | 2438.23 | 1716.53 | 3270.48 | 201.33 | 1098.00 | 98.89 | 89.40 | 383.94 | 76.00 | 89.50 | 94.00 | 60 | 77 | 4 |
| L0 | 120 | 2423.71 | 1710.42 | 3252.88 | 198.00 | 1078.33 | 98.91 | 89.59 | 388.59 | 76.83 | 90.17 | 94.33 | 120 | 78 | 5 |
| L0 | 180 | 2410.85 | 1713.25 | 3236.39 | 191.00 | 1065.33 | 98.95 | 89.73 | 391.99 | 76.83 | 90.17 | 94.33 | 180 | 78 | 5 |
| L0 | 300 | 2412.27 | 1716.02 | 3229.69 | 191.33 | 1059.83 | 98.94 | 89.80 | 393.29 | 76.83 | 90.17 | 94.33 | 300 | 78 | 5 |
| L0 | ∞ | 2412.31 | 1716.15 | 3229.95 | 191.17 | 1060.00 | 98.95 | 89.79 | 393.33 | 76.83 | 90.17 | 94.33 | 501 | 78 | 5 |
| L | 60 | 2437.61 | 1716.07 | 3270.16 | 201.33 | 1097.67 | 98.89 | 89.41 | 384.42 | 76.00 | 90.83 | 94.50 | 60 | 77 | 6 |
| L | 120 | 2421.93 | 1707.59 | 3252.84 | 197.67 | 1078.33 | 98.91 | 89.59 | 390.77 | 77.50 | 91.67 | 95.00 | 120 | 78 | 6 |
| L | 180 | 2407.36 | 1705.08 | 3235.97 | 191.00 | 1064.67 | 98.95 | 89.74 | 395.74 | 78.50 | 93.33 | 97.33 | 180 | 79 | 6 |
| L | 300 | 2406.55 | 1703.75 | 3229.33 | 190.83 | 1059.50 | 98.95 | 89.80 | 398.96 | 79.67 | 93.83 | 99.00 | 300 | 81 | 6 |
| L | ∞ | 2407.30 | 1704.66 | 3229.59 | 190.83 | 1059.67 | 98.95 | 89.80 | 401.08 | 82.67 | 95.83 | 102.50 | 1717 | 84 | 6 |

Raising the budget from 180 to 300 s changed mean core Y by -6.13 s for F, +1.41 for L0 and -0.81 for L. For L, removing the cap changed Y by -0.05 s relative to 180 s and added 5.34 active bus-hours. One uncapped L trip accumulated 1,717 hold ticks. The frontier describes a fixed controller under different budgets. No separate optimization was run at the other budgets.

### Live SUMO 1.25.0 at b9101, demand 1.25×

Both schedules use the exact same people, no shock and the same service and handover clocks. The 180 s limit includes all tail decisions. Any failed trial remains in the grid with an undefined point score. The s_0 twins also serve as the native continued bridge cells. The other bridge arms have uncapped accounts.

| Plan | Arm | Status | Y | Interior | Background | U core | U bg | R core % | R bg % | Hours | Peak | K | K route | Max s/trip | A0 turn misses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s_star | A0 | ok | 3221.15 | 1828.84 | 4517.67 | 527.00 | 2291.00 | 97.19 | 79.81 | 380.81 | 74.00 | 89.00 | 94.00 | 180 | 0 |
| s_star | F | ok | 3156.77 | 1814.67 | 4426.97 | 508.00 | 2202.00 | 97.29 | 80.59 | 397.69 | 79.00 | 93.00 | 98.00 | 180 | 31 |
| s_star | L0 | ok | 3155.02 | 1815.24 | 4431.46 | 506.00 | 2212.00 | 97.30 | 80.50 | 393.53 | 76.00 | 90.00 | 94.00 | 180 | 26 |
| s_star | L | ok | 3154.95 | 1802.84 | 4446.19 | 503.00 | 2218.00 | 97.32 | 80.45 | 396.51 | 77.00 | 92.00 | 96.00 | 180 | 41 |
| s_0 | A0 | ok | 3267.08 | 1838.68 | 4590.26 | 543.00 | 2345.00 | 97.10 | 79.33 | 380.59 | 75.00 | 89.00 | 94.00 | 180 | 0 |
| s_0 | F | ok | 3226.15 | 1838.42 | 4488.31 | 530.00 | 2262.00 | 97.17 | 80.06 | 398.11 | 79.00 | 93.00 | 98.00 | 180 | 38 |
| s_0 | L0 | ok | 3218.97 | 1840.41 | 4485.57 | 528.00 | 2261.00 | 97.18 | 80.07 | 393.40 | 76.00 | 91.00 | 97.00 | 180 | 23 |
| s_0 | L | ok | 3208.30 | 1823.62 | 4497.86 | 522.00 | 2266.00 | 97.21 | 80.03 | 396.99 | 80.00 | 92.00 | 98.00 | 180 | 37 |

8 of 8 native runs completed all 533 trips. Successful runs recorded 0 missed exits and 0 actuator clips. Each run used 18,741 core and 11,346 background entrants. Native minus fast core Y ranged from -45.56 to -16.12 s per entrant. On the selected schedule, L minus L0 was -0.074 core seconds per entrant in the single native 1.25× cell. Such a small difference on one tape gives little evidence for a live-information advantage. With routed deadheads, A0, F, L0 and L required 94, 98, 94 and 96 vehicles. F, L0 and L missed 31, 26 and 41 of the 439 A0 connections. L0 matched A0’s minimum fleet after reassigning trips, while F and L required more vehicles in this model. The 180 s account did not protect the original turns.

#### Matched native and fast simulation

The two engines share scheduled launches, policy parameters and entrant tapes. The table reports native minus fast differences. Different traffic and passenger dynamics can change feedback, holds, and realized trip intervals.

| Plan | Arm | Fast Y | Native Y | ΔY | ΔInterior | ΔBackground | ΔU core | ΔU bg | ΔR core % | ΔR bg % | ΔHours | ΔPeak | ΔK | ΔK route |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s_star | A0 | 3266.71 | 3221.15 | -45.56 | -18.20 | -58.28 | -5.00 | -14.00 | 0.03 | 0.12 | -4.18 | 0.00 | 0.00 | 0.00 |
| s_star | F | 3187.50 | 3156.77 | -30.73 | -37.94 | -34.44 | 5.00 | -3.00 | -0.03 | 0.03 | -4.66 | -1.00 | -1.00 | 2.00 |
| s_star | L0 | 3179.69 | 3155.02 | -24.67 | -21.87 | -30.76 | 2.00 | 6.00 | -0.01 | -0.05 | -4.20 | -2.00 | -1.00 | 0.00 |
| s_star | L | 3176.97 | 3154.95 | -22.02 | -27.36 | -16.12 | 1.00 | 12.00 | -0.01 | -0.11 | -4.15 | -2.00 | -1.00 | -1.00 |
| s_0 | A0 | 3283.19 | 3267.08 | -16.12 | -9.76 | -40.52 | 5.00 | 5.00 | -0.03 | -0.04 | -4.36 | -1.00 | -1.00 | -1.00 |
| s_0 | F | 3249.59 | 3226.15 | -23.44 | -9.60 | -38.93 | 5.00 | -2.00 | -0.03 | 0.02 | -4.13 | -3.00 | -2.00 | 2.00 |
| s_0 | L0 | 3238.75 | 3218.97 | -19.79 | -1.22 | -40.52 | 4.00 | 1.00 | -0.02 | -0.01 | -4.28 | -1.00 | -1.00 | 1.00 |
| s_0 | L | 3236.59 | 3208.30 | -28.30 | -9.28 | -28.92 | -1.00 | 5.00 | 0.01 | -0.04 | -3.82 | 1.00 | -2.00 | -1.00 |

The [interval archive](cap_trip_intervals.json.gz) maps each trip digest to the actual departure and retirement times by ID. The JSON includes all terminal paths, absolute scores and matched differences for both blocks, plus all candidate scores. Two blocks provide descriptive checks only. Changsha RL remains deferred.

## Panel 1. What the four projects share

The two Zhang et al. studies share authors and a holding-control question. Only the [offline study](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf#page=5) uses the Changsha SUMO inputs. The [categorical SAC study](https://academic.oup.com/tse/article/8/2/tdag005/8530551) uses a separate Python corridor.

| Evidence | Original setting | What was verified here | Boundary for Route A |
|---|---|---|---|
| [tdag059, Tables 2–6](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf#page=5) | 12 directional services, 389 trips, ten 18,000 s SUMO episodes per checkpoint. WSRL selected return −710,544 ± 17,162. WSRL completed-leg time 1,266 ± 18 s, schedule 1,167 ± 11 s. | Reaggregated 3,220 frozen episodes and checked every selected, final and rule mean and SD for six metrics. Checkpoint labels split across some shards. | The 24,000 s bridge uses common controls, demand perturbations and strict sensors. Its starting score borrows the completed-leg definition. |
| [tdag005, abstract and §§4–5](https://academic.oup.com/tse/article/8/2/tdag005/8530551) | Shared categorical SAC on a bidirectional line. Approximate shaped returns −430k versus −530k. | Four workbooks, 28 raw implementation fields. The single archived reward value lacks a run identity and the model directory has no policy weights. No numerical reproduction of that paper is claimed. | No Changsha OD, map, action stream or comparable passenger-time endpoint. |
| Frozen H2Oplus `e5f1f4fb` | Historical v19/v20 on the same map, different traffic and passenger seeds. | Verified five parent checkpoint digests and recomputed the historical reserve scores from Git-verified episode records. | Replacing the realized-demand sensor or replaying holds on changed stop times would change the policy experiment. |
| Route A `c9acb2cf` | Strict event timing, causal arrival prior, full entry cohort. | Rebuilt private nominal XML for both blocks, all three demands and both horizons. | Only the matched controller comparisons enter Panel 2. No Changsha RL fitting. |

### Input lineage and SHA-256

The offline working copy's `eval_revision_metrics.py` selects `sumo-rl/_standalone_f543609/SUMO_ruiguang`. It also reads `offline-sumo/env/network_data/a_sorted_busline_edge.xml`, verified against the matching map below. Route A resolves the separate `sumo-rl/SUMO_ruiguang` tree. The Git snapshots reference external data. For frozen master the evidence is the archived runtime input, demand-source and source-code hash dictionaries. The v19 and v20 development records cover 14 files. The v20 formal records also cover the edge map. The two Git branches have identical archive blobs.

| Shared source path under SUMO_ruiguang | SHA-256 in both trees and historical records |
|---|---|
| `b_network/3_bus_station.add.xml` | `5dc252e76de744add0b6e4d561536546da91a4de83829b5e668360cded29c909` |
| `b_network/5g_changsha_bus_network_with_signal_d.net.xml` | `498b59d067d94b44ff5f204e1fd3df1860d29ad74dfe5586cc71713a7b1cdd9b` |
| `c_social_vehicle_rou/5_design_social_vehicle.rou.xml` | `a9a03ad19c3fb33f4834c908054de314760c5eddf099ec25f4a34f6aa029b8d3` |
| `c_social_vehicle_rou/5_design_social_vehicle_add_addline_lesscar.rou.xml` | `71ee6c18edfcc661f6a7f6d2753b041345c79ce8640025a8f9109e7f2bb62101` |
| `d_bus_rou/2_bus_timetable.rou.xml` | `d3a95542ec58c6347e42b59f0e7839b1f78ff4e13f753eaacebef3bed2b8c680` |
| `e_passenger_rou/3_modified_period_workday_passenger_VC_0805.rou.xml` | `ed15a19b482a2b8e31180ce42cce86f9daa496597de1e596dca9dc72146b859d` |
| `e_passenger_rou/3_modified_transfer_passenger_0805.rou.xml` | `053498bc893e6d79da7efd5eaae96bdf747dcccf865eb5515983d9c8f05c50a0` |
| `online_control/control_sim_traci_period.sumocfg` | `49b2b97e0e6ea41af100cfe5cc169f75f98eca5a7d6540a9b77e62c434c07023` |
| `online_control/initialize_obj/save_obj_bus.add.xml` | `1d12e7e8bcbe552a98757da85ba05a2e7f3232649d017f2e625c25918476a1dd` |
| `online_control/initialize_obj/save_obj_lane.add.xml` | `6d083e597fc8b19cfde874488a4c0921abee738ea3ea1ba1f154611f7f9ccc03` |
| `online_control/initialize_obj/save_obj_line.add.xml` | `3436791192adf67e927873637a61718471dabe1afc03b1b679db4ba0327560aa` |
| `online_control/initialize_obj/save_obj_passenger.add.xml` | `405b6e0d8dd00fe5b03aecd4d67d58076bf33d0c68bc05b1a807ff4aa76fd3ef` |
| `online_control/initialize_obj/save_obj_signal.add.xml` | `4ee961a5d9263b9fc2c8e5ced272f7bb06c80636ffe15bf2b7fae0fa013a4240` |
| `online_control/initialize_obj/save_obj_stop.add.xml` | `afd2d4099971465258e5acc86943ae34ef9191638b72665516b4888687c392b8` |
| `online_control/intersection_delay/a_sorted_busline_edge.xml` | `7d26e30d1a1b81a4a94363dfd6788566ba746a4deb8fef5d73fbca8e051d2332` |

These are the source bytes. The v20 passenger realizations use their own jittered files. The JSON records all historical realization digests and 144 direct checks against cached XML. Route A also rewrites the timetable, bus, line and passenger objects in temporary directories. Finite service preserves the original launches even though the XML serialization changes. Continued service adds 144 launches and background riders. The next table gives the nominal bridge inputs at the published schedule. Shock and dispatch variants are separate from this inventory.

| Block | Demand | Trips | Core + background | Direct XML SHA-256 | Transfer XML SHA-256 |
|---|---:|---:|---:|---|---|
| 9101 | 0.75 | 389 | 11340 + 0 | `b2c4ba57eda9f3863b3043570d2393f65980f2f286d992d4fd43c11abe8070bf` | `6254d73ba08046f0e92b720b8f3b2ee5187112ab2fe9c02cc996bce6815546b8` |
| 9101 | 0.75 | 533 | 11340 + 6826 | `9cc7a080d2ae8d8c9873635b0b19fd1030d8192b13a8f39fd43d79937693a5ff` | `a18b1f8ed3f92135bb73893c81e9a3083787d64d8d8c8a5f1ccbc1db7d05f9ee` |
| 9101 | 1.00 | 389 | 15079 + 0 | `639204230e74c258798391339a0bb85eada04b9352c26e1424f8e9a6299a4fdc` | `3d8d252eb70a12f899fcb8e9584433c142541e20f5bba25e694f33f9ce5f6677` |
| 9101 | 1.00 | 533 | 15079 + 9066 | `406c4e08d69aac4f76711989c784fc62a82dfba3ac56eb7ef86de17522e5b79b` | `d2178d2688e3e266e2e6ee97840a2b7a6001a66d6b909b774444f7217df72b94` |
| 9101 | 1.25 | 389 | 18741 + 0 | `088725b50598a04cdffb0520b11b28e0cd196abf4f18054f0d917eae061f2993` | `7195787d8c8451012f28fcf354514e040816347c47a6df9aebd8000a1b460483` |
| 9101 | 1.25 | 533 | 18741 + 11346 | `511ab1c8a92ffed9859d3df9051ecb2317b864916300ac26b7aedfefbc122bbf` | `f9f12625c80ddae08391f8f4febadeacf01d511c49e95556131175d376fdf919` |
| 9102 | 0.75 | 389 | 11310 + 0 | `b266a585926fbf22a08b7bcd1759dd9a3f0944e5d2ec6b3c3e5f9e728801f25d` | `7c1f4fe60a8b81f5410617a8e1b609a40b61298c96d0abcfca7721b461e32275` |
| 9102 | 0.75 | 533 | 11310 + 6798 | `46e3fcd3370cf7dc3a91539dafff644689664b0acc9ae93e1ce55fe699a17085` | `888223dc7498b3fcac1ddab5d9d0f0a3e4702614d92c6cfe6d2d8b0939a46363` |
| 9102 | 1.00 | 389 | 15079 + 0 | `6596842454bb9d731612cdf7a3f792420fa90731a4f93fdec5e0a2399ef49c91` | `c088c4bcec5fb81c35a1086daa8e9ea1b82f136442c5428bf5e6b8d584c7ece0` |
| 9102 | 1.00 | 533 | 15079 + 9092 | `de78b699c4f8e6fa09ecc61545597f765d595a4677e9ae76135dc06e2d3edf67` | `e0ebb0946d6edcd9206f0e31fdbbb07af4e9e5020148e62bb3d89ab85e4b4132` |
| 9102 | 1.25 | 389 | 18796 + 0 | `e5dee70dfb5445b77c2fa6cc7b727f942bc8b05939ff62d84b537b7d583bcb60` | `e35f61802367bbc4a8550649ac7739f8e97ed186b9a357129d91690c91a62074` |
| 9102 | 1.25 | 533 | 18796 + 11292 | `e4e3379d139895896dfd6c4fcec9dd5b81666277ebb8633948233e36642a41b6` | `bb92e526d86e86195c5f78c16c5716696fb04c0ace7a380e7dc5db9de7f7b062` |

- The 389-trip timetable has SHA-256 `68d1384f2cb7b29ddbd56f9e8f9d623aea2b971f64e03dcad5189a8a3d9c9d69`.
- The 533-trip timetable has SHA-256 `8d48cd3b1c4310b27a23b66b527dbdb22d4e0e12cd144926bd9d756a68ecbf18`.

The separate corridor repository contains no SUMO configuration, network or route XML. Its first worksheet in each workbook gives the following counts excluding the header.

| Python corridor input | Rows | SHA-256 |
|---|---:|---|
| `env/data/passenger_OD.xlsx` | 280 | `a3f19134c14e0930cf8ed0da500b1d7ebfacc2b88676df56049817a10badc59b` |
| `env/data/route_news.xlsx` | 42 | `64b834622655060e749c8990634ef7822020999ede0eed24d1c578d5c27b922b` |
| `env/data/stop_news.xlsx` | 22 | `fd5e83e64a1320294e0f7221e40a97fb873a403564eac50a7b77c9ea15afc9d6` |
| `env/data/time_table.xlsx` | 262 | `f70185306a48ba52b264026706980cd5b7e66b9096c43b57718081e9a54fd1f8` |

### Frozen episode reconstruction

Source `offline-sumo/experiment_output/revision_hold_v3_20260718/analysis/full_episode_eval_data.csv`, SHA-256 `c1ac31de1ab8d4f77d4b199c42d15e5f951a3e31683d387833dbf291c1e37297`. All 2,970 learned episodes reached 18,000 s. Each of the five rules had ten SUMO seeds with five identical policy-seed checks apiece. The independent rule sample size is ten. The reconstruction reads the working copy's v3 manifests and shards directly. It runs no sibling code or checkpoint. The JSON records the source hashes, including files outside the sibling's committed HEAD.

**Checkpoint grouping affects selected results.** `scripts/analyze_revision_results.py` reads shards separately, then groups by `checkpoint_label`. Purely numeric files infer integers. Files containing `final` infer strings. One epoch can consequently have two group means. The observed 313 groups collapse to 297 complete ten-seed groups after matching on the text label. 6 training runs selected partial seed sets. For WSRL seed 42 and online SAC seed 456, the selected epoch 300 fragment included only SUMO seed 2031. All retained shard metrics reconcile with the full-episode file. This difference arises during aggregation.

Published values come from [Tables 3 and 4](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf#page=5). Literal columns preserve the shard-derived types. The ten-seed sensitivity joins the two fragments before maximizing the training seed's mean return. Both use the same episodes. Final checkpoints and rule results have no such split. Bracketed dispersion is the sample SD across training seeds. Times are seconds per completed leg.

| Method | Seeds | Published selected / final | Literal selected [SD] | Ten-seed selected [SD] | Literal final | Selected W+V, literal / ten-seed |
|---|---:|---:|---:|---:|---:|---:|
| BC | 5 | -1,209,223 / -1,449,793 | -1,209,223.2 [204,750.5] | -1,209,223.2 [204,750.5] | -1,449,792.8 | 1227.74 / 1227.74 |
| CQL | 5 | -1,017,335 / -1,137,603 | -1,017,335.3 [28,608.6] | -1,017,335.3 [28,608.6] | -1,137,602.6 | 1253.32 / 1253.32 |
| OnlineSAC | 5 | -789,432 / -796,868 | -789,432.5 [31,164.9] | -794,659.1 [32,322.3] | -796,868.2 | 1357.87 / 1361.23 |
| RE-SAC | 5 | -727,432 / -735,626 | -727,431.9 [5,256.5] | -727,431.9 [5,256.5] | -735,625.5 | 1260.47 / 1260.47 |
| RLPD-0.25 | 3 | Sensitivity | -741,321.6 [1,894.2] | -741,916.5 [1,098.1] | -746,556.8 | 1263.44 / 1262.43 |
| RLPD-0.50 | 5 | -729,183 / -740,084 | -729,183.0 [19,676.3] | -729,183.0 [19,676.3] | -740,083.5 | 1282.75 / 1282.75 |
| RLPD-0.75 | 3 | Sensitivity | -736,652.8 [30,168.8] | -736,652.8 [30,168.8] | -739,924.6 | 1259.21 / 1259.21 |
| RLPD-E10 | 5 | -722,980 / -732,784 | -722,979.6 [10,870.1] | -726,276.1 [7,249.0] | -732,784.0 | 1258.87 / 1260.04 |
| RLPD-E10-UTD4 | 5 | Sensitivity | -692,068.8 [13,941.0] | -695,370.5 [9,160.2] | -701,401.0 | 1273.44 / 1273.05 |
| WSRL | 5 | -710,544 / -730,584 | -710,543.9 [17,161.7] | -715,695.5 [10,903.0] | -730,584.0 | 1265.82 / 1266.32 |
| WSRL-E10 | 5 | -772,436 / -778,954 | -772,436.2 [19,491.9] | -772,987.2 [18,746.2] | -778,953.6 | 1260.93 / 1260.72 |

The implementation uses BC imitation, CQL with twin critics and RE-SAC with ten critics, a mean minus two standard deviations penalty and a 0.005 cloning term (100,000 offline steps). Online SAC starts from scratch. WSRL uses a seed-matched 100,000-step advantage-weighted regression warm start. RLPD draws 50% offline samples in its primary replay batches. Their online budgets are 30,000 SUMO decisions. E10 denotes ten critics, UTD4 four updates per new decision. The 0.25 and 0.75 RLPD rows vary the offline fraction. The JSON gives each script and seed from `manifest/train_jobs.json`.

| Rule | Return | W | V | W+V | Recorded legs | TraCI arrivals |
|---|---:|---:|---:|---:|---:|---:|
| adaptive_headway | -731,430.13 | 306.36 | 925.66 | 1,232.02 | 711.90 | 12,560.10 |
| daganzo | -739,124.50 | 301.35 | 926.77 | 1,228.12 | 708.10 | 12,555.40 |
| heuristic_best | -755,663.58 | 299.28 | 936.54 | 1,235.81 | 706.10 | 12,491.10 |
| nohold | -1,653,989.10 | 311.08 | 860.11 | 1,171.18 | 731.30 | 12,666.00 |
| schedule_hold | -1,636,082.25 | 310.95 | 856.41 | 1,167.37 | 732.40 | 12,672.10 |

### Observation, action and outcome contracts

**tdag059.** The offline HDF5 SHA-256 is `f0d9613798b82f868f56c68981fe201a2ce6d9e6d2308ae01ee0c6db88566c49`, matching `paper/revision_evidence_map.md`. It has 3,374,285 transitions and 307,372 observations later than 18,000 s (maximum 22,970 s). No terminal or timeout flag is set. The evaluation horizon therefore does not describe all training rows.

Input order in `env/envs/sumo_gym_env.py` and `eval_revision_metrics.py` is line, bus, within-line stop ordinal, hour index, direction, forward headway, backward headway, waiting, line headway, base dwell, sim time, dynamic forward target minus headway if present else 0, co-line forward headway, co-line backward headway, segment mean speed, previous raw action for same bus else 0. The five category cardinalities are 12, 389, 47, 7 and 2. The 16 raw values become 39 embedding coordinates plus 11 numeric values in `agents/model.py`. The 533-trip configuration exceeds the bus vocabulary. Unknown-ID substitution would conflate buses.

Legacy action timing uses the first eligible stop tick at or after predicted exchange `4 + max(1.5 alighters, 2.5 boarders)`. The bridge skips isolated buses, uses the follower's last recorded forward gap or target, and sets the duration to base plus `clip(30a+30,0,60)` seconds with speed factor 1. Same-bus transitions close at the next distinct station. Return sums those next-event rewards and omits unmatched final actions. Let H and T denote the observed and target headways.

`d_i=abs(H_i-T_i), w=d_f/(d_f+d_b+1e-6), R=T_f/max(T_b,1e-6), P_i=20*tanh((d_i-0.5*T_i)/30) if present and T_i>0 else 0. -w*d_f-(1-w)*d_b-abs(H_f-R*H_b)/(1+R)-max(0,P_f+P_b). One neighbor gives -d_i-max(0,P_i), neither gives -50.`

A leg requires six native fields, numeric board, alight, wait and travel values, and nonnegative wait and travel times. The total averages recorded wait plus `max(0,alight−board)` over such records. A completed transfer leg can count even if the journey is unfinished. A TraCI fallback exists if the native list is empty.

**The archived record set is unusually small.** Across 3,220 rows the number of distinct people with a recorded leg equals the leg count exactly. The native count ranges from 612 to 738 against 12,062 to 12,758 TraCI person arrivals and 15,079 registered people. The sibling bridge removes arrived people before its ten-second passenger update and stores their elapsed time separately. It never calls `passenger_end` to append final legs. The active-passenger updater records a leg on an observed return to a stop. Aggregate counts alone cannot identify every recorded journey. Strict Route A's legacy path appends final on-bus arrivals directly (`bus_h2o/sumo_env/rl_bridge.py`, lines 1246–1266). Native Step 0 in Panel 2 instead copies the ten-second active-rider sampling rule on the strict 24,000 s trajectory. A second ledger counts all observed completed legs. Neither replays the published 18,000 s experiment.

The [printed adaptive formula](https://academic.oup.com/tse/advance-article-pdf/doi/10.1093/tse/tdag059/71188784/tdag059.pdf#page=5) clips `0.75 e_f − 0.35 e_b` to 0–60 s for `e=T−H`. The implementation rectifies each deficit first. For deficits 10 and −20 s the printed hold is 14.5 s and the implemented hold is 7.5 s. The schedule rule instead clips scheduled arrival minus actual arrival before dwell. The reference heuristic clips the forward deficit when a leader exists. The Daganzo-inspired variant scales it by 0.6.

**tdag005.** [Sections 4 and 5](https://academic.oup.com/tse/article/8/2/tdag005/8530551) describe bus, station, time period, direction, two headways and segment velocity. The supplied shared SAC implementation embeds the first four categories. Its actual observation is bus, last station, floor(t/3600), direction, Hf, Hb, 1.5*queue_next + segment_length/speed_limit, 21 directional speeds. Trips are spaced 360 s apart per direction with a 180 s offset. The last workbook launch is at 46,980 s. Demand updates every 20 s and speeds every 300 s. Reverse-direction OD at X13–X15 is multiplied by 0.4. An eligible bus receives 0–60 s extra dwell after modeled service `4+max(alighters,2 boarders)`. Replay pairs different stations of the same bus. The episode ends when all trips have launched and no buses remain on route.

`d_i=abs(H_i-360), w=d_f/(d_f+d_b+1e-6), -w*d_f-(1-w)*d_b-0.5*abs(H_f-H_b)-20*I(max(d_f,d_b)>180). One neighbor uses -d_i before the same outlier test. Cases with neither neighbor are skipped.`

### Frozen H2Oplus compatibility

The v7 HDF5 SHA-256 is `6724dc9fd00f983d93fe5216bf559ccbdf4bbb70f1f31b7fc1b5146387b93899`. Its 3,284,718 chronological transitions encode 245 raw and 229 canonical fields. Five global fields cover time, simultaneous decision count, within-batch index and network waiting and onboard counts. Each of 16 slots carries activity, line, station, two gaps and targets, stranded and onboard counts, eligible arrival rate, base dwell, presence flags, capacity and previous action. Capacity enters the normalized ratios. The JSON lists exact order and scales. Reward integrates negative `2W+V` between consecutive network decisions. Historical Y divides accrued generalized seconds by departed passengers. The table recomputes it from W and V in every reserve and parent episode, then averages episodes equally.

| Historical archive | SUMO seeds | Reserve | Episodes | Y per departed passenger | Completion |
|---|---|---|---:|---:|---:|
| v19_completion_safety | 7301–7303 | baseline | 45 | 2397.2128 | 96.6927% |
| v19_completion_safety | 7301–7303 | quarter-load-fifty | 45 | 2318.2135 | 97.0464% |
| v19_completion_safety | 7301–7303 | quarter-load-sixty | 45 | 2310.3856 | 97.1135% |
| v20_full_control | 7501–7503 | baseline | 45 | 2400.4491 | 96.6701% |
| v20_full_control | 7501–7503 | quarter-load-sixty | 45 | 2313.5019 | 97.1003% |
| v20_formal_confirmation | 8101–8110 | baseline | 150 | 2484.8581 | 96.1849% |
| v20_formal_confirmation | 8101–8110 | quarter-load-sixty | 150 | 2392.7342 | 96.6504% |

The frozen v19 reserve reuses v14 actors trained with 25,000 simulator events and a v17 20 s floor. v20 wraps v19. The quarter-load guard requires a leader, no active follower, positive estimated arrivals, at most 25% load and progress in [0.15,0.75) of 24,000 s. Frozen `rl_bridge.py` lines 483 and 1193–1230 obtain the rate from the evaluation day's entire OD list. `sim_obj/stop.py` lines 43–59 bin even later entries by hour. Reusing that feature would expose future demand. Substituting the causal prior or changing the progress denominator alters a guard input. No archived row covers block 9101. The causal A2 arm uses physical headways and the frozen prior and must be identified separately from these actors.

**Route A.** Each registered journey contributes all observed waiting at twice weight and all observed riding once, including unfinished riders. For service v2 the action follows observed serial exchange with due exits resolved, a four-second minimum dwell and protection through three seconds after the last exchange. The controls use physical headway feedback, except zero and the independent schedule rule. Headway inputs include the observed gaps, targets and presence flags. A2 adds causal rate and load. MPC shares line, trip, stop, clock, launch, headway, h_H, overlay, budget, handover slack and downstream prior. L0 imputes corridor inputs. L uses load, speed, queues, recent eligible arrivals and competing service ETAs. The JSON includes source paths for each contract. The bridge isolates accounting, door service and continuation within the common controls. It cannot estimate a change in learning performance between these studies.

## Panel 2. Changsha accounting bridge

Block 9101 fixes SUMO and calibrated motion seed 9101, core selection seed 9201, departure jitter ±120 s, background seed 109201, published timetable s_0 and no shock. All four steps keep each controller and intervention cutoff fixed. At 18,000 s all arms switch to h_H. Terminal holds are zero. F uses the frozen Batch 002 table. Only the MPC twins use the refitted overlay and 180 s trip account. Both use the same 18,000 s handover forecast and published tail slots even in finite runs. Each row changes the evaluation protocol within one controller. Differences between controllers can also reflect different trip budgets.

Step 0 applies the tdag059 completed-leg statistic to a 24,000 s legacy trajectory. The numerator sums recorded wait plus nonnegative alight-minus-board time over valid completed legs. A transfer may count twice and an unfinished journey may contribute its first leg. The inherited dwell prediction is 4 + max(1.5 A, 2.5 B). A recorded completion can mask a missed physical exit. This comparison keeps the Route A controller and horizon design. The published tdag059 experiment ran for 18,000 s with its own observations. Its sibling code removes arrived riders before sampling active riders every 10 s.

Step 1 reuses that exact run. It counts every registered core entrant before 18,000 s, including unfinished riders. Y is the sum of twice waiting time plus onboard time divided by this fixed count. The ledger stops accruing at the horizon. Walking is outside W and V. The JSON separates leg-clock coverage, the wait weight, completed-journey accounting and inclusion of unfinished journeys. Both-complete is a separate matched subset of journey IDs, with weighted time divided by its own count. Its contribution divided by all entrants is recorded separately.

Step 2 measures D_service by changing service to mandatory serial exchange with physical exits, a four-second minimum and protection through the last exchange. The same controller acts at the resulting service-ready epoch. Step 3 changes the operating window to include the common two-hour continuation, 144 additional trips on top of 389 core trips, a separate background cohort through 25,200 s and accounting through 28,800 s. The JSON separates tail effects by 24,000 s from subsequent accrual. No background riders enter the core denominator.

The bridge fixes the SUMO route lookup interval at 1 s and ride timeout at −1 in both door modes. The schedule baseline A6 uses scheduled minus physical arrival, clipped to [0, 60] s. Legacy SUMO records the observation tick while v2 records the preceding physical tick. A6 and the MPC adapter correct the legacy timestamp offset. Published historical sensor streams and action epochs are not interchangeable. The v19/v20 realized arrival-rate and horizon inputs prevent an unchanged causal replay. Panel 1 accounts for those archives separately.

Step 0 uses seconds per completed leg. Steps 1–3 use seconds per core entrant. The metric difference crosses denominators and cannot be interpreted as a rider benefit. The remaining differences are new minus old on the same registered cohort. For every complete path, Step 0 + Δmetric + Δservice + Δcontinuation = Step 3 exactly. The JSON stores integer numerators against one denominator for the four recorded endpoints and their differences. Table differences use the displayed endpoints, rounded to 0.01 s, so each printed row also adds exactly. A failed cell has no point estimate. All failures remain in the grid.

### Native SUMO 1.25.0

4 failures among 63 scheduled trajectories. Exact addition holds for 19 controller paths and 51 paired contrasts. Failures leave 2 paths and 12 contrasts undefined. The three unfinished counts and rates refer to Steps 1, 2 and 3.

Native Step 0 uses a passive copy of the sibling's active-rider observer at 0, 10, …, 23,990 s. The observer tracks lane and vehicle states without changing routing or decisions. The recording and filters follow offline-sumo/env/sumo_env/sim_obj/passenger.py, lines 42–81, and offline-sumo/env/sumo_env/rl_bridge.py, lines 254–309 and 600–634. Final arrivals leave the active set before sampling. These records therefore strongly favor observed transfers. The all-completed-leg alternative independently integrates every stop and vehicle subscription interval by ID on the same run. Its completed and unresolved intervals must reproduce both full ledger totals. Legacy completion refers to SUMO person arrival. A v2 completion requires a physical final exit.

A direct read of Route A's legacy travel_data_l is unsafe. passenger_activate leaves the first stop arrival at zero until passenger_run, which the strict bridge replaces with stop-boundary synchronization. A recorded first wait can include the entire day before entry. The JSON quarantines these readings under invalid_object_diagnostic. Neither bridge uses them.

The native series reuses compatible Batch 002 A1 and A2 finite results, A1, A2 and F continued results, and the independent J385 replays. Archive labels appear on the individual JSON rows. The counterpart passenger files and departure hashes match. The archived native summary contains aggregates, so individual trajectories cannot be rechecked from that summary alone. Finite A0 and F need fresh runs because of the common handover.

The continued 1.25× cells for L0_MPC_cap180, L_MPC_cap180 share the identical published-plan cap sentinel trajectories. Each is a single observation.

| Demand | Arm | Legs | Legacy misses | Step 0 | Δmetric | Step 1 | Δservice | Step 2 | Δcontinuation | Step 3 | Unfinished 1 / 2 / 3 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.75 | A0_zero | 613 | 314 | 1140.82 | +762.52 | 1903.34 | -44.01 | 1859.33 | -56.19 | 1803.14 | 134 (1.18%) / 115 (1.01%) / 0 (0.00%) |
| 0.75 | A1_h_H | 604 | 304 | 1125.05 | +769.05 | 1894.10 | -35.99 | 1858.11 | -57.10 | 1801.01 | 114 (1.01%) / 110 (0.97%) / 0 (0.00%) |
| 0.75 | A2_causal_h_H_60 | 608 | 271 | 1141.83 | +713.53 | 1855.36 | -42.53 | 1812.83 | -35.03 | 1777.80 | 82 (0.72%) / 74 (0.65%) / 0 (0.00%) |
| 0.75 | F_closed_v2 | 612 | 280 | 1156.42 | +701.84 | 1858.26 | — | failed | — | failed | 91 (0.80%) / failed / failed |
| 0.75 | A6_schedule_earliness | 601 | 309 | 1138.44 | +758.22 | 1896.66 | -43.31 | 1853.35 | -57.59 | 1795.76 | 132 (1.16%) / 115 (1.01%) / 0 (0.00%) |
| 0.75 | L0_MPC_cap180 | 611 | 307 | 1142.90 | +731.10 | 1874.00 | -46.50 | 1827.50 | -37.69 | 1789.81 | 99 (0.87%) / 84 (0.74%) / 0 (0.00%) |
| 0.75 | L_MPC_cap180 | 599 | 310 | 1170.83 | +712.58 | 1883.41 | -71.15 | 1812.26 | -38.03 | 1774.23 | 100 (0.88%) / 82 (0.72%) / 0 (0.00%) |
| 1.00 | A0_zero | 803 | 671 | 1295.57 | +1086.50 | 2382.07 | -100.13 | 2281.94 | +7.79 | 2289.73 | 506 (3.36%) / 453 (3.00%) / 105 (0.70%) |
| 1.00 | A1_h_H | 805 | 632 | 1279.70 | +1082.42 | 2362.12 | — | failed | — | failed | 475 (3.15%) / failed / failed |
| 1.00 | A2_causal_h_H_60 | 793 | 625 | 1283.06 | +1010.10 | 2293.16 | -123.70 | 2169.46 | +12.69 | 2182.15 | 397 (2.63%) / 342 (2.27%) / 73 (0.48%) |
| 1.00 | F_closed_v2 | 787 | 658 | 1306.19 | +986.80 | 2292.99 | -115.76 | 2177.23 | +14.42 | 2191.65 | 398 (2.64%) / 343 (2.27%) / 72 (0.48%) |
| 1.00 | A6_schedule_earliness | 795 | 646 | 1279.51 | +1101.09 | 2380.60 | -103.41 | 2277.19 | +6.20 | 2283.39 | 500 (3.32%) / 452 (3.00%) / 103 (0.68%) |
| 1.00 | L0_MPC_cap180 | 807 | 649 | 1297.09 | +1044.46 | 2341.55 | -113.64 | 2227.91 | +16.41 | 2244.32 | 437 (2.90%) / 380 (2.52%) / 85 (0.56%) |
| 1.00 | L_MPC_cap180 | 789 | 670 | 1305.20 | +1012.49 | 2317.69 | -105.95 | 2211.74 | +15.02 | 2226.76 | 430 (2.85%) / 386 (2.56%) / 86 (0.57%) |
| 1.25 | A0_zero | 924 | 1271 | 1398.96 | +1887.57 | 3286.53 | -201.62 | 3084.91 | +182.27 | 3267.18 | 1500 (8.00%) / 1345 (7.18%) / 543 (2.90%) |
| 1.25 | A1_h_H | 933 | 1195 | 1373.05 | +1891.42 | 3264.47 | -191.44 | 3073.03 | +186.92 | 3259.95 | 1464 (7.81%) / 1321 (7.05%) / 538 (2.87%) |
| 1.25 | A2_causal_h_H_60 | 937 | 1141 | 1374.32 | +1734.96 | 3109.28 | -160.49 | 2948.79 | +182.28 | 3131.07 | 1303 (6.95%) / 1195 (6.38%) / 491 (2.62%) |
| 1.25 | F_closed_v2 | 932 | 1206 | 1387.67 | +1725.73 | 3113.40 | -157.18 | 2956.22 | +183.30 | 3139.52 | 1291 (6.89%) / 1187 (6.33%) / 489 (2.61%) |
| 1.25 | A6_schedule_earliness | 935 | 1259 | 1393.44 | +1894.25 | 3287.69 | -201.72 | 3085.97 | +187.73 | 3273.70 | 1508 (8.05%) / 1343 (7.17%) / 547 (2.92%) |
| 1.25 | L0_MPC_cap180 | 929 | 1243 | 1398.28 | +1810.11 | 3208.39 | -193.57 | 3014.82 | +204.15 | 3218.97 | 1378 (7.35%) / 1249 (6.66%) / 528 (2.82%) |
| 1.25 | L_MPC_cap180 | 935 | 1233 | 1395.47 | +1810.22 | 3205.69 | -195.74 | 3009.95 | +198.35 | 3208.30 | 1375 (7.34%) / 1248 (6.66%) / 522 (2.79%) |

The all-leg alternative changes only the first metric on the same legacy run. The last column counts first legs stamped at zero despite a positive person departure.

| Demand | Arm | Sampled legs | All closed legs | All-leg W + V | Δmetric from all legs | Invalid zero origins |
|---:|---|---:|---:|---:|---:|---:|
| 0.75 | A0_zero | 613 | 11845 | 1334.54 | +568.80 | 11232 |
| 0.75 | A1_h_H | 604 | 11865 | 1347.70 | +546.40 | 11250 |
| 0.75 | A2_causal_h_H_60 | 608 | 11900 | 1351.70 | +503.66 | 11270 |
| 0.75 | F_closed_v2 | 612 | 11892 | 1351.23 | +507.02 | 11268 |
| 0.75 | A6_schedule_earliness | 601 | 11845 | 1332.96 | +563.70 | 11234 |
| 0.75 | L0_MPC_cap180 | 611 | 11879 | 1346.52 | +527.48 | 11262 |
| 0.75 | L_MPC_cap180 | 599 | 11878 | 1356.25 | +527.16 | 11261 |
| 1.00 | A0_zero | 803 | 15406 | 1429.13 | +952.94 | 14609 |
| 1.00 | A1_h_H | 805 | 15436 | 1445.92 | +916.20 | 14646 |
| 1.00 | A2_causal_h_H_60 | 793 | 15516 | 1456.89 | +836.26 | 14716 |
| 1.00 | F_closed_v2 | 787 | 15514 | 1458.34 | +834.65 | 14713 |
| 1.00 | A6_schedule_earliness | 795 | 15410 | 1429.32 | +951.28 | 14613 |
| 1.00 | L0_MPC_cap180 | 807 | 15474 | 1455.19 | +886.35 | 14683 |
| 1.00 | L_MPC_cap180 | 789 | 15476 | 1444.31 | +873.38 | 14688 |
| 1.25 | A0_zero | 924 | 18206 | 1558.68 | +1727.85 | 17329 |
| 1.25 | A1_h_H | 933 | 18246 | 1563.94 | +1700.52 | 17365 |
| 1.25 | A2_causal_h_H_60 | 937 | 18416 | 1554.50 | +1554.78 | 17498 |
| 1.25 | F_closed_v2 | 932 | 18432 | 1567.05 | +1546.35 | 17517 |
| 1.25 | A6_schedule_earliness | 935 | 18206 | 1555.62 | +1732.07 | 17328 |
| 1.25 | L0_MPC_cap180 | 929 | 18335 | 1567.70 | +1640.69 | 17438 |
| 1.25 | L_MPC_cap180 | 935 | 18340 | 1566.55 | +1639.14 | 17442 |

Conservative bounds for F_closed_v2 at 0.75× are step1 [1858.26, 1858.26], step2 [0.00, 48000.00], step3 [0.00, 57600.00], delta_service [-1858.26, 46141.74], delta_continuation [-48000.00, 57600.00] s per entrant. The endpoint differences permit all values inside each envelope.

Conservative bounds for A1_h_H at 1.00× are step1 [2362.12, 2362.12], step2 [633.27, 14109.09], step3 [633.27, 20582.51], delta_service [-1728.85, 11746.97], delta_continuation [-13475.82, 19949.24] s per entrant. The endpoint differences permit all values inside each envelope.

For A2 minus A1, the following comparison shows how changing the denominator changes the reported contrast on the same legacy trajectories. Negative values favor A2. All pairwise contrasts are in the JSON.

| Demand | Matched complete N | ΔW+V per completed leg | ΔY per matched completer | Matched contribution per entrant | ΔY per entrant |
|---:|---:|---:|---:|---:|---:|
| 0.75 | 11224 | +16.78 | -13.50 | -13.36 | -38.73 |
| 1.00 | 14583 | +3.36 | -16.88 | -16.32 | -68.96 |
| 1.25 | 17236 | +1.27 | -79.68 | -73.28 | -155.19 |

### Calibrated event simulator

0 failures among 63 scheduled trajectories. Exact addition holds for 21 controller paths and 63 paired contrasts. Failures leave 0 paths and 0 contrasts undefined. The three unfinished counts and rates refer to Steps 1, 2 and 3.

This separate sensitivity preserves the calibrated travel draws, positions, one-second scheduler, demand tapes and decision clocks across both door models. The legacy variant uses Pilot 1B door and terminal handling. Completed legs use event-simulator timestamps. There is no microscopic road-teleport mechanism. These estimates cannot replace any failed native episode.

| Demand | Arm | Legs | Legacy misses | Step 0 | Δmetric | Step 1 | Δservice | Step 2 | Δcontinuation | Step 3 | Unfinished 1 / 2 / 3 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0.75 | A0_zero | 11837 | 905 | 1422.80 | +605.15 | 2027.95 | -140.86 | 1887.09 | -60.05 | 1827.04 | 147 (1.30%) / 120 (1.06%) / 0 (0.00%) |
| 0.75 | A1_h_H | 11839 | 883 | 1425.61 | +596.08 | 2021.69 | -134.51 | 1887.18 | -58.99 | 1828.19 | 145 (1.28%) / 115 (1.01%) / 0 (0.00%) |
| 0.75 | A2_causal_h_H_60 | 11884 | 819 | 1426.74 | +533.65 | 1960.39 | -110.68 | 1849.71 | -38.97 | 1810.74 | 101 (0.89%) / 80 (0.71%) / 0 (0.00%) |
| 0.75 | F_closed_v2 | 11871 | 818 | 1429.65 | +553.12 | 1982.77 | -129.22 | 1853.55 | -40.96 | 1812.59 | 114 (1.01%) / 84 (0.74%) / 0 (0.00%) |
| 0.75 | A6_schedule_earliness | 11835 | 918 | 1423.53 | +607.53 | 2031.06 | -154.00 | 1877.06 | -54.88 | 1822.18 | 149 (1.31%) / 113 (1.00%) / 0 (0.00%) |
| 0.75 | L0_MPC_cap180 | 11864 | 845 | 1419.22 | +566.29 | 1985.51 | -139.69 | 1845.82 | -38.51 | 1807.31 | 121 (1.07%) / 87 (0.77%) / 0 (0.00%) |
| 0.75 | L_MPC_cap180 | 11863 | 840 | 1417.77 | +565.53 | 1983.30 | -141.02 | 1842.28 | -38.51 | 1803.77 | 122 (1.08%) / 87 (0.77%) / 0 (0.00%) |
| 1.00 | A0_zero | 15301 | 1501 | 1544.87 | +1074.45 | 2619.32 | -314.39 | 2304.93 | -0.53 | 2304.40 | 607 (4.03%) / 462 (3.06%) / 100 (0.66%) |
| 1.00 | A1_h_H | 15344 | 1454 | 1555.75 | +1043.66 | 2599.41 | -296.45 | 2302.96 | +5.25 | 2308.21 | 565 (3.75%) / 452 (3.00%) / 101 (0.67%) |
| 1.00 | A2_causal_h_H_60 | 15449 | 1427 | 1548.05 | +926.76 | 2474.81 | -269.91 | 2204.90 | +16.29 | 2221.19 | 465 (3.08%) / 353 (2.34%) / 76 (0.50%) |
| 1.00 | F_closed_v2 | 15445 | 1412 | 1546.17 | +928.36 | 2474.53 | -264.31 | 2210.22 | +15.40 | 2225.62 | 468 (3.10%) / 356 (2.36%) / 77 (0.51%) |
| 1.00 | A6_schedule_earliness | 15319 | 1492 | 1545.31 | +1055.98 | 2601.29 | -325.90 | 2275.39 | +8.61 | 2284.00 | 589 (3.91%) / 432 (2.86%) / 96 (0.64%) |
| 1.00 | L0_MPC_cap180 | 15379 | 1482 | 1555.33 | +1007.34 | 2562.67 | -330.21 | 2232.46 | +23.26 | 2255.72 | 533 (3.53%) / 375 (2.49%) / 86 (0.57%) |
| 1.00 | L_MPC_cap180 | 15384 | 1471 | 1550.62 | +997.93 | 2548.55 | -319.33 | 2229.22 | +23.28 | 2252.50 | 528 (3.50%) / 376 (2.49%) / 86 (0.57%) |
| 1.25 | A0_zero | 18084 | 2250 | 1665.78 | +1871.46 | 3537.24 | -433.53 | 3103.71 | +179.53 | 3283.24 | 1624 (8.67%) / 1339 (7.14%) / 538 (2.87%) |
| 1.25 | A1_h_H | 18120 | 2193 | 1675.45 | +1846.36 | 3521.81 | -425.38 | 3096.43 | +188.27 | 3284.70 | 1589 (8.48%) / 1318 (7.03%) / 541 (2.89%) |
| 1.25 | A2_causal_h_H_60 | 18304 | 2183 | 1661.26 | +1674.77 | 3336.03 | -366.06 | 2969.97 | +180.46 | 3150.43 | 1415 (7.55%) / 1198 (6.39%) / 497 (2.65%) |
| 1.25 | F_closed_v2 | 18312 | 2206 | 1673.94 | +1675.98 | 3349.92 | -378.36 | 2971.56 | +177.65 | 3149.21 | 1406 (7.50%) / 1189 (6.34%) / 490 (2.61%) |
| 1.25 | A6_schedule_earliness | 18085 | 2243 | 1672.31 | +1874.42 | 3546.73 | -458.67 | 3088.06 | +180.55 | 3268.61 | 1622 (8.65%) / 1317 (7.03%) / 529 (2.82%) |
| 1.25 | L0_MPC_cap180 | 18198 | 2262 | 1675.07 | +1788.36 | 3463.43 | -422.64 | 3040.79 | +197.96 | 3238.75 | 1520 (8.11%) / 1251 (6.68%) / 524 (2.80%) |
| 1.25 | L_MPC_cap180 | 18191 | 2282 | 1678.05 | +1795.34 | 3473.39 | -434.21 | 3039.18 | +197.41 | 3236.59 | 1527 (8.15%) / 1251 (6.68%) / 523 (2.79%) |

For A2 minus A1, the following comparison shows how changing the denominator changes the reported contrast on the same legacy trajectories. Negative values favor A2. All pairwise contrasts are in the JSON.

| Demand | Matched complete N | ΔW+V per completed leg | ΔY per matched completer | Matched contribution per entrant | ΔY per entrant |
|---:|---:|---:|---:|---:|---:|
| 0.75 | 11187 | +1.13 | -20.87 | -20.59 | -61.31 |
| 1.00 | 14498 | -7.70 | -63.55 | -61.10 | -124.60 |
| 1.25 | 17119 | -14.19 | -88.01 | -80.39 | -185.78 |

### Native failures and interpretation

| Demand | Arm | Service window | Guard observation | Entrants | Core Y bounds | Completion bounds |
| --- | --- | --- | --- | --- | --- | --- |
| 0.75 | F_closed_v2 | v2 | SUMO bus teleport at 5658.0: 311S_9 | 11340 | [0.00, 48,000.00] | [0.00%, 100.00%] |
| 0.75 | F_closed_v2 | continued | SUMO bus teleport at 5658.0: 311S_9 | 11340 | [0.00, 57,600.00] | [0.00%, 100.00%] |
| 1.00 | A1_h_H | v2 | SUMO bus teleport at 11024.0: 705X_9 | 15079 | [633.27, 14,109.09] | [32.57%, 100.00%] |
| 1.00 | A1_h_H | continued | SUMO bus teleport at 11024.0: 705X_9 | 15079 | [633.27, 20,582.51] | [32.57%, 100.00%] |

The nominal A1 rows retain the pre-teleport ledgers from the forensic runs. The two F failures at 0.75× use the uncapped Batch 002 floor and fall outside the original 24 sentinels. Their guard messages identify a bus and an observation tick but do not identify a junction. Without a pre-failure passenger snapshot, the conservative range is zero to twice the full horizon per entrant and zero to full completion. A failed horizon contributes no point score. Even when two failures share a prefix, their missing continuation difference cannot be assumed to be zero.

At 1.25×, A0’s active-rider sampler closed 924 legs. The subscription ledger closed 18,206 on the same trajectory with 18,741 entrants. The metric change of +1887.57 combines four changes in sequence. Using all closed legs contributes +159.72, doubling the wait weight contributes +509.48, grouping completed journeys adds +102.31, and including unfinished journeys adds +1116.05. Components are individually rounded. Only the last two steps of the main bridge measure changed operations under a fixed entrant definition.

## Reproduction and verification

To rebuild from the saved Track 3 diagnostics, run these commands from the worktree root. The historical lineage snapshots must agree with each other. Both current snapshots must also agree, including the H2Oplus gitlink. The two standalone repositories, scoped SUMO diff and file inventory must match across runs.

```bash
export PATH=/home/erzhu419/anaconda3/envs/LSTM-RL/bin:$PATH
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 GIT_OPTIONAL_LOCKS=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CC=/usr/bin/gcc LDSHARED="/usr/bin/gcc -shared" CFLAGS="-O3 -ffp-contract=off"
module=bus_h2o.phase3_changsha_bridge
cache="$PWD/bus_h2o/phase3_changsha_bridge/.cache"
python -m "$module.report" --preflight
ROUTE_A_NO_SUMO=1 python -m "$module.verify_route_a"
python -m "$module.report"
git diff --check
```

The wrapper runs the control screen and Track 3 tests in the checkout. It runs the Route A tests with `LIBSUMO_AS_TRACI=1` in a temporary copy of the package under `.cache/`. Only input assets are linked. Pytest temporary files and the generated sidecar stay in the private cache. The joint JSON records both commands and log digests. This run excluded the Route A tests that start native SUMO. Omit `ROUTE_A_NO_SUMO=1` to include them.

To regenerate the study diagnostics, insert the following commands after preflight. They run sequentially with at most six single-threaded workers. Use `--refit` only to regenerate the training artifacts. Interrupted simulations resume from validated per-episode checkpoints in the private cache.

```bash
LIBSUMO_AS_TRACI=1 python -m "$module.j385_forensics" --workers 6
LIBSUMO_AS_TRACI=1 python -m "$module.changsha_cap180_refit" --workers 6 --compile-dir "$cache/fused"
LIBSUMO_AS_TRACI=1 python -m "$module.tdag059_overlap_bridge" --workers 6 --reuse-archives --cap-cache-dir "$cache/cap180" --compile-dir "$cache/fused"
```

The joint JSON contains the raw endpoints, contrasts, input and code digests, test summaries and evidence from the two road failures. Markdown is rendered again after reading the serialized JSON and checked byte for byte. Complete compressed trajectory logs remain local and can be regenerated using the commands above.

## Executive tables

### 1. Road failures and conservative bounds

**Two different road blockages account for 4/24 inherited failures.** The b9101 bus queued behind a car inside signalized J385. The b9102 bus yielded at an upstream priority merge with a backed-up receiving lane. Both had zero hold at their preceding stops. The earlier holding history may have affected exposure. A1’s eight-cell core Y is bounded by [1,968.11, 9,500.40] s per entrant.

| Block | Bus | XML junction type | Last stop / depart / hold (s) | Prior hold ticks | 60 s tick | m / m per s at 60 s | Riders | Leader / ticks | Gap (m) | Foes | Teleport tick |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 9101 | 705X_9 | traffic_light | 705X16 / 10541 / 0 | 118 | 10783 | 422.634821 / 0.00 | 50 | 34376 / 299 | 0.016819 | 2 | 11023 |
| 9102 | 406X_14 | priority | 406X23 / 12208 / 0 | 12 | 12269 | 29.573397 / 0.00 | 30 | 46500 / 300 | 0.436603 | 23 | 12509 |

Equal weighting across all eight inherited A1 cells gives completion [66.30%, 97.50%]. The four other A1 cells contribute their observed outcomes to both endpoints.

| A1 block | Horizon (s) | Bus | Actual approach | Teleport / abort (s) | Core Y envelope (s/person) | Core completion |
|---|---:|---|---|---:|---:|---:|
| 9101 | 24000 | `705X_9` | `E_J422_J385.210_1` | 11023 / 11024 | [633.27, 14,109.09] | [32.57%, 100.00%] |
| 9101 | 28800 | `705X_9` | `E_J422_J385.210_1` | 11023 / 11024 | [633.27, 20,582.51] | [32.57%, 100.00%] |
| 9102 | 24000 | `406X_14` | `E_J389_J385.150_1` | 12509 / 12510 | [857.05, 11,521.12] | [42.66%, 100.00%] |
| 9102 | 28800 | `406X_14` | `E_J389_J385.150_1` | 12509 / 12510 | [857.05, 17,026.21] | [42.66%, 100.00%] |

### 2. Original versus 180 s refit and budget frontier

**The refit kept the timetable offsets and MPC settings.** The selected timetable’s voted floor changed from 1,205 to 927 cells. Across 24 paired fast cells, refit minus original mean core Y in seconds per entrant was F -0.019, L0 -0.049, L -0.158. Relative to A0 on the same schedule, the number of cells requiring more vehicles was F 24, L0 21, L 24 out of 24 each. The three arms missed 2,606 connections in the frozen A0 assignments. The cap alone does not establish fleet neutrality.

| Arm | Fit | Demand | Y | Interior | Background | U core | U bg | R core % | R bg % | Hours | Peak | K | K route | ΔY | Clips |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | original | all | 2471.70 | 1740.83 | 3310.25 | 209.71 | 1113.96 | 98.84 | 89.24 | 379.25 | 74.33 | 89.33 | 92.88 | — | 665 |
| A0 | refit | all | 2471.70 | 1740.83 | 3310.25 | 209.71 | 1113.96 | 98.84 | 89.24 | 379.25 | 74.33 | 89.33 | 92.88 | +0.000 | 0 |
| A1 | original | all | 2460.19 | 1738.46 | 3291.21 | 206.29 | 1103.96 | 98.86 | 89.34 | 383.47 | 75.83 | 90.67 | 93.38 | — | 1116 |
| A1 | refit | all | 2460.19 | 1738.46 | 3291.21 | 206.29 | 1103.96 | 98.86 | 89.34 | 383.47 | 75.83 | 90.67 | 93.38 | +0.000 | 0 |
| F | original | all | 2426.50 | 1738.56 | 3237.39 | 193.12 | 1064.46 | 98.94 | 89.74 | 396.66 | 79.00 | 92.79 | 96.33 | — | 23642 |
| F | refit | all | 2426.48 | 1738.53 | 3237.39 | 193.12 | 1064.46 | 98.94 | 89.74 | 396.65 | 79.00 | 92.79 | 96.33 | -0.019 | 0 |
| P | original | all | 2426.50 | 1738.56 | 3237.39 | 193.12 | 1064.46 | 98.94 | 89.74 | 396.66 | 79.00 | 92.79 | 96.33 | — | 23642 |
| P | refit | all | 2426.48 | 1738.53 | 3237.39 | 193.12 | 1064.46 | 98.94 | 89.74 | 396.65 | 79.00 | 92.79 | 96.33 | -0.019 | 0 |
| L0 | original | all | 2420.14 | 1726.66 | 3237.83 | 192.58 | 1065.21 | 98.94 | 89.73 | 392.10 | 76.83 | 90.12 | 94.38 | — | 2300 |
| L0 | refit | all | 2420.09 | 1726.21 | 3237.89 | 192.54 | 1065.25 | 98.94 | 89.73 | 392.08 | 76.83 | 90.12 | 94.38 | -0.049 | 0 |
| L | original | all | 2414.89 | 1715.97 | 3237.66 | 192.17 | 1064.79 | 98.94 | 89.74 | 395.89 | 78.50 | 93.29 | 97.33 | — | 2308 |
| L | refit | all | 2414.73 | 1715.64 | 3237.66 | 192.17 | 1064.79 | 98.94 | 89.74 | 395.86 | 78.50 | 93.29 | 97.33 | -0.158 | 0 |

| Arm | Ref | Cells | Mean Δhours | Hours ↑ | Peak ↑ | K ↑ | K route ↑ | Cells with misses | Missed connections |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A0 | Original | 24 | +0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| A0 | A0 | 24 | +0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | Original | 24 | +0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| A1 | A0 | 24 | +4.214 | 24 | 24 | 24 | 12 | 24 | 285 |
| F | Original | 24 | -0.011 | 0 | 0 | 0 | 0 | 0 | 0 |
| F | A0 | 24 | +17.397 | 24 | 24 | 24 | 24 | 24 | 989 |
| P | Original | 24 | -0.011 | 0 | 0 | 0 | 0 | 0 | 0 |
| P | A0 | 24 | +17.397 | 24 | 24 | 24 | 24 | 24 | 989 |
| L0 | Original | 24 | -0.029 | 0 | 0 | 0 | 0 | 4 | 4 |
| L0 | A0 | 24 | +12.824 | 24 | 24 | 15 | 21 | 24 | 630 |
| L | Original | 24 | -0.022 | 0 | 0 | 0 | 0 | 0 | 0 |
| L | A0 | 24 | +16.611 | 24 | 24 | 24 | 24 | 24 | 987 |

| Arm | Budget | Y | Interior | Background | U core | U bg | R core % | R bg % | Hours | Peak | K | K route | Max s/trip | Max peak | K route ↑ /6 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F | 60 | 2441.06 | 1723.08 | 3270.57 | 201.50 | 1098.00 | 98.89 | 89.40 | 384.56 | 76.17 | 90.83 | 94.33 | 60 | 77 | 6 |
| F | 120 | 2430.14 | 1721.06 | 3253.43 | 198.83 | 1079.17 | 98.91 | 89.59 | 391.17 | 78.00 | 92.00 | 95.50 | 120 | 79 | 6 |
| F | 180 | 2418.32 | 1726.39 | 3235.57 | 192.00 | 1064.17 | 98.94 | 89.74 | 396.55 | 79.00 | 92.83 | 96.33 | 180 | 80 | 6 |
| F | 300 | 2412.19 | 1722.98 | 3227.80 | 189.67 | 1058.67 | 98.95 | 89.81 | 398.71 | 79.50 | 93.33 | 97.33 | 300 | 80 | 6 |
| F | ∞ | 2412.29 | 1723.52 | 3228.08 | 189.67 | 1058.83 | 98.95 | 89.81 | 398.83 | 79.50 | 93.33 | 97.33 | 501 | 80 | 6 |
| L0 | 60 | 2438.23 | 1716.53 | 3270.48 | 201.33 | 1098.00 | 98.89 | 89.40 | 383.94 | 76.00 | 89.50 | 94.00 | 60 | 77 | 4 |
| L0 | 120 | 2423.71 | 1710.42 | 3252.88 | 198.00 | 1078.33 | 98.91 | 89.59 | 388.59 | 76.83 | 90.17 | 94.33 | 120 | 78 | 5 |
| L0 | 180 | 2410.85 | 1713.25 | 3236.39 | 191.00 | 1065.33 | 98.95 | 89.73 | 391.99 | 76.83 | 90.17 | 94.33 | 180 | 78 | 5 |
| L0 | 300 | 2412.27 | 1716.02 | 3229.69 | 191.33 | 1059.83 | 98.94 | 89.80 | 393.29 | 76.83 | 90.17 | 94.33 | 300 | 78 | 5 |
| L0 | ∞ | 2412.31 | 1716.15 | 3229.95 | 191.17 | 1060.00 | 98.95 | 89.79 | 393.33 | 76.83 | 90.17 | 94.33 | 501 | 78 | 5 |
| L | 60 | 2437.61 | 1716.07 | 3270.16 | 201.33 | 1097.67 | 98.89 | 89.41 | 384.42 | 76.00 | 90.83 | 94.50 | 60 | 77 | 6 |
| L | 120 | 2421.93 | 1707.59 | 3252.84 | 197.67 | 1078.33 | 98.91 | 89.59 | 390.77 | 77.50 | 91.67 | 95.00 | 120 | 78 | 6 |
| L | 180 | 2407.36 | 1705.08 | 3235.97 | 191.00 | 1064.67 | 98.95 | 89.74 | 395.74 | 78.50 | 93.33 | 97.33 | 180 | 79 | 6 |
| L | 300 | 2406.55 | 1703.75 | 3229.33 | 190.83 | 1059.50 | 98.95 | 89.80 | 398.96 | 79.67 | 93.83 | 99.00 | 300 | 81 | 6 |
| L | ∞ | 2407.30 | 1704.66 | 3229.59 | 190.83 | 1059.67 | 98.95 | 89.80 | 401.08 | 82.67 | 95.83 | 102.50 | 1717 | 84 | 6 |

8 of 8 native runs completed all 533 trips. Successful runs recorded 0 missed exits and 0 actuator clips. Each run used 18,741 core and 11,346 background entrants. Native minus fast core Y ranged from -45.56 to -16.12 s per entrant. On the selected schedule, L minus L0 was -0.074 core seconds per entrant in the single native 1.25× cell. Such a small difference on one tape gives little evidence for a live-information advantage. With routed deadheads, A0, F, L0 and L required 94, 98, 94 and 96 vehicles. F, L0 and L missed 31, 26 and 41 of the 439 A0 connections. L0 matched A0’s minimum fleet after reassigning trips, while F and L required more vehicles in this model. The 180 s account did not protect the original turns.

| Plan | Arm | Status | Y | Interior | Background | U core | U bg | R core % | R bg % | Hours | Peak | K | K route | Max s/trip | A0 turn misses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s_star | A0 | ok | 3221.15 | 1828.84 | 4517.67 | 527.00 | 2291.00 | 97.19 | 79.81 | 380.81 | 74.00 | 89.00 | 94.00 | 180 | 0 |
| s_star | F | ok | 3156.77 | 1814.67 | 4426.97 | 508.00 | 2202.00 | 97.29 | 80.59 | 397.69 | 79.00 | 93.00 | 98.00 | 180 | 31 |
| s_star | L0 | ok | 3155.02 | 1815.24 | 4431.46 | 506.00 | 2212.00 | 97.30 | 80.50 | 393.53 | 76.00 | 90.00 | 94.00 | 180 | 26 |
| s_star | L | ok | 3154.95 | 1802.84 | 4446.19 | 503.00 | 2218.00 | 97.32 | 80.45 | 396.51 | 77.00 | 92.00 | 96.00 | 180 | 41 |
| s_0 | A0 | ok | 3267.08 | 1838.68 | 4590.26 | 543.00 | 2345.00 | 97.10 | 79.33 | 380.59 | 75.00 | 89.00 | 94.00 | 180 | 0 |
| s_0 | F | ok | 3226.15 | 1838.42 | 4488.31 | 530.00 | 2262.00 | 97.17 | 80.06 | 398.11 | 79.00 | 93.00 | 98.00 | 180 | 38 |
| s_0 | L0 | ok | 3218.97 | 1840.41 | 4485.57 | 528.00 | 2261.00 | 97.18 | 80.07 | 393.40 | 76.00 | 91.00 | 97.00 | 180 | 23 |
| s_0 | L | ok | 3208.30 | 1823.62 | 4497.86 | 522.00 | 2266.00 | 97.21 | 80.03 | 396.99 | 80.00 | 92.00 | 98.00 | 180 | 37 |

| Plan | Arm | Fast Y | Native Y | ΔY | ΔInterior | ΔBackground | ΔU core | ΔU bg | ΔR core % | ΔR bg % | ΔHours | ΔPeak | ΔK | ΔK route |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s_star | A0 | 3266.71 | 3221.15 | -45.56 | -18.20 | -58.28 | -5.00 | -14.00 | 0.03 | 0.12 | -4.18 | 0.00 | 0.00 | 0.00 |
| s_star | F | 3187.50 | 3156.77 | -30.73 | -37.94 | -34.44 | 5.00 | -3.00 | -0.03 | 0.03 | -4.66 | -1.00 | -1.00 | 2.00 |
| s_star | L0 | 3179.69 | 3155.02 | -24.67 | -21.87 | -30.76 | 2.00 | 6.00 | -0.01 | -0.05 | -4.20 | -2.00 | -1.00 | 0.00 |
| s_star | L | 3176.97 | 3154.95 | -22.02 | -27.36 | -16.12 | 1.00 | 12.00 | -0.01 | -0.11 | -4.15 | -2.00 | -1.00 | -1.00 |
| s_0 | A0 | 3283.19 | 3267.08 | -16.12 | -9.76 | -40.52 | 5.00 | 5.00 | -0.03 | -0.04 | -4.36 | -1.00 | -1.00 | -1.00 |
| s_0 | F | 3249.59 | 3226.15 | -23.44 | -9.60 | -38.93 | 5.00 | -2.00 | -0.03 | 0.02 | -4.13 | -3.00 | -2.00 | 2.00 |
| s_0 | L0 | 3238.75 | 3218.97 | -19.79 | -1.22 | -40.52 | 4.00 | 1.00 | -0.02 | -0.01 | -4.28 | -1.00 | -1.00 | 1.00 |
| s_0 | L | 3236.59 | 3208.30 | -28.30 | -9.28 | -28.92 | -1.00 | 5.00 | 0.01 | -0.04 | -3.82 | 1.00 | -2.00 | -1.00 |

### 3. Overlap and one-change bridge

**The metric change alone cannot measure a rider benefit.** Native SUMO supplies 19 exact decompositions out of 21 controller–demand pairs. Failed simulations leave 2 paths undefined. The legacy statistic weights sampled completed legs. Route A counts all entrants and doubles the weight of waiting. The categorical SAC study uses a separate corridor.

| Study and controllers | Published or archived endpoint | Independent check | Use in Panel 2 |
| --- | --- | --- | --- |
| [tdag059](https://doi.org/10.1093/tse/tdag059) · BC, CQL, RE-SAC, online SAC, WSRL, RLPD | WSRL return -710,544, completed-leg time 1,266 s | 3,220 archived rows, 15 shared files. WSRL -710,543.9 by shard labels, -715,695.5 with complete ten-seed grouping | Borrowed completed-leg clock and metric only. The policy vocabulary ends at 389 buses. |
| [tdag005](https://doi.org/10.1093/tse/tdag005) · categorical SAC | Approximate shaped returns -430,000 and -530,000 | Four corridor workbooks, no Changsha route XML. The publication commit is unverified. | Contract comparison only. No numerical reproduction. |
| Frozen H2Oplus v19/v20 | Accrued 2W + V per departed rider | Archive records and source digests. The observation includes realized OD rates. | Excluded from causal replay because the sensor and horizon change. |
| Route A · A0, A1, A2, F, A6, L0, L | 2W + V per registered entrant | Matched clocks, inputs and controls within each engine | Same trajectory at Steps 0 and 1, new door and continuation runs for Steps 2 and 3. |

| Native demand | Arm | Step 0 | Δmetric | Step 1 | Δservice | Step 2 | Δcontinuation | Step 3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.75 | A0_zero | 1140.82 | +762.52 | 1903.34 | -44.01 | 1859.33 | -56.19 | 1803.14 |
| 0.75 | A1_h_H | 1125.05 | +769.05 | 1894.10 | -35.99 | 1858.11 | -57.10 | 1801.01 |
| 0.75 | A2_causal_h_H_60 | 1141.83 | +713.53 | 1855.36 | -42.53 | 1812.83 | -35.03 | 1777.80 |
| 0.75 | F_closed_v2 | 1156.42 | +701.84 | 1858.26 | — | failed | — | failed |
| 0.75 | A6_schedule_earliness | 1138.44 | +758.22 | 1896.66 | -43.31 | 1853.35 | -57.59 | 1795.76 |
| 0.75 | L0_MPC_cap180 | 1142.90 | +731.10 | 1874.00 | -46.50 | 1827.50 | -37.69 | 1789.81 |
| 0.75 | L_MPC_cap180 | 1170.83 | +712.58 | 1883.41 | -71.15 | 1812.26 | -38.03 | 1774.23 |
| 1.00 | A0_zero | 1295.57 | +1086.50 | 2382.07 | -100.13 | 2281.94 | +7.79 | 2289.73 |
| 1.00 | A1_h_H | 1279.70 | +1082.42 | 2362.12 | — | failed | — | failed |
| 1.00 | A2_causal_h_H_60 | 1283.06 | +1010.10 | 2293.16 | -123.70 | 2169.46 | +12.69 | 2182.15 |
| 1.00 | F_closed_v2 | 1306.19 | +986.80 | 2292.99 | -115.76 | 2177.23 | +14.42 | 2191.65 |
| 1.00 | A6_schedule_earliness | 1279.51 | +1101.09 | 2380.60 | -103.41 | 2277.19 | +6.20 | 2283.39 |
| 1.00 | L0_MPC_cap180 | 1297.09 | +1044.46 | 2341.55 | -113.64 | 2227.91 | +16.41 | 2244.32 |
| 1.00 | L_MPC_cap180 | 1305.20 | +1012.49 | 2317.69 | -105.95 | 2211.74 | +15.02 | 2226.76 |
| 1.25 | A0_zero | 1398.96 | +1887.57 | 3286.53 | -201.62 | 3084.91 | +182.27 | 3267.18 |
| 1.25 | A1_h_H | 1373.05 | +1891.42 | 3264.47 | -191.44 | 3073.03 | +186.92 | 3259.95 |
| 1.25 | A2_causal_h_H_60 | 1374.32 | +1734.96 | 3109.28 | -160.49 | 2948.79 | +182.28 | 3131.07 |
| 1.25 | F_closed_v2 | 1387.67 | +1725.73 | 3113.40 | -157.18 | 2956.22 | +183.30 | 3139.52 |
| 1.25 | A6_schedule_earliness | 1393.44 | +1894.25 | 3287.69 | -201.72 | 3085.97 | +187.73 | 3273.70 |
| 1.25 | L0_MPC_cap180 | 1398.28 | +1810.11 | 3208.39 | -193.57 | 3014.82 | +204.15 | 3218.97 |
| 1.25 | L_MPC_cap180 | 1395.47 | +1810.22 | 3205.69 | -195.74 | 3009.95 | +198.35 | 3208.30 |

| Engine | Demand | Contrast | Step 0 | Δmetric | Step 1 | Δservice | Step 2 | Δcontinuation | Step 3 |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| native | 0.75 | A2 − A1 | 16.78 | -55.51 | -38.73 | -6.55 | -45.28 | +22.07 | -23.21 |
| native | 0.75 | L − L0 | 27.94 | -18.53 | 9.41 | -24.64 | -15.23 | -0.35 | -15.58 |
| native | 1.00 | A2 − A1 | 3.36 | -72.32 | -68.96 | — | failed | — | failed |
| native | 1.00 | L − L0 | 8.11 | -31.97 | -23.86 | +7.70 | -16.16 | -1.40 | -17.56 |
| native | 1.25 | A2 − A1 | 1.27 | -156.46 | -155.19 | +30.95 | -124.24 | -4.64 | -128.88 |
| native | 1.25 | L − L0 | -2.81 | +0.11 | -2.70 | -2.16 | -4.86 | -5.81 | -10.67 |
| calibrated | 0.75 | A2 − A1 | 1.13 | -62.44 | -61.31 | +23.85 | -37.46 | +20.01 | -17.45 |
| calibrated | 0.75 | L − L0 | -1.45 | -0.77 | -2.22 | -1.32 | -3.54 | +0.00 | -3.54 |
| calibrated | 1.00 | A2 − A1 | -7.70 | -116.90 | -124.60 | +26.55 | -98.05 | +11.03 | -87.02 |
| calibrated | 1.00 | L − L0 | -4.71 | -9.41 | -14.12 | +10.87 | -3.25 | +0.03 | -3.22 |
| calibrated | 1.25 | A2 − A1 | -14.19 | -171.59 | -185.78 | +59.32 | -126.46 | -7.81 | -134.27 |
| calibrated | 1.25 | L − L0 | 2.98 | +6.98 | 9.96 | -11.58 | -1.62 | -0.54 | -2.16 |

### 4. Sibling and test verification

The unscoped `git diff --binary` resolves to the parent repository. Its only difference from the manifest is the H2Oplus gitlink from e5f1f4fb to a02e0dbc. The 227-byte diff was identical at preflight and postflight. Git marked the H2Oplus working tree as `-dirty` at both checks. The two standalone repositories and the diff restricted to `SUMO_ruiguang/` match the manifest. All staged diffs are empty. No reset or index update was performed. The independent SUMO inventory covers 165 files, including untracked assets. Its SHA-256 remained `2a0f05f9f61124186905c7f582082b9ff9cfa20cb4fe059b537381592fd28685` from the first inventory through the final check. The original manifest has no untracked-file inventory.

| Git diff scope | Bytes | Manifest SHA-256 | Observed SHA-256 | Manifest equal | Stable this run |
| --- | --- | --- | --- | --- | --- |
| offline-sumo | 21695419 | `978988835809d50b4152bd594887dd6bae26a52838c98c7887500efea62cb432` | `978988835809d50b4152bd594887dd6bae26a52838c98c7887500efea62cb432` | yes | yes |
| Catetorical-Feature-SAC-in-bus-simulation | 11756142 | `80974e4a972862f339d915cc61a86fae6c5660d8a0badb23b98d04d43bb9a780` | `80974e4a972862f339d915cc61a86fae6c5660d8a0badb23b98d04d43bb9a780` | yes | yes |
| SUMO_ruiguang_parent | 227 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | `66e16391b199c362b40c5360a7d95714e63ed3a6185074afa66fca12bd46ad81` | **no** | yes |
| SUMO_ruiguang/ only | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | yes | yes |

The isolated pytest processes reported `54 passed, 3 warnings in 41.47s` and `68 passed, 15 deselected, 3 warnings in 168.07s (0:02:48)`.

| Verification | Passed | Failed | Deselected | Result |
| --- | --- | --- | --- | --- |
| Control screen and Track 3, default TraCI | 54 | 0 | 0 | PASS |
| Route A, LIBSUMO_AS_TRACI=1 | 68 | 0 | 15 | PASS (selected tests) |
| Total | 122 | 0 | 15 | PASS (selected tests) |
| git diff --check | — | — | — | PASS |
