from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from bus_h2o.route_a_control_screen.run_network_b_screen import DAYS, make_tape, run_arm

CASES = [
    (360, "sigma_75", 0.5, 1.0),
    (600, "sigma_120", 0.5, 1.0),
]
PRICES = (0.0, 0.25, 1.0, 4.0)

def eval_one(job):
    h, regime, rho, pressure, coupled, seed, price = job
    tape = make_tape(seed, rho, pressure, regime, coupled, h)
    r0, _ = run_arm(tape, "L0_MPC", price)
    r1, _ = run_arm(tape, "L_MPC", price)
    return (h, regime, coupled, price, seed, r0["Y_core"], r1["Y_core"])

if __name__ == "__main__":
    jobs = [
        (h, reg, rho, p, c, s, pr)
        for h, reg, rho, p in CASES
        for c in (True, False)
        for pr in PRICES
        for s in DAYS
    ]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(eval_one, jobs))
    print("| H / sigma | Fixed Penalty | Coupled L0_MPC | Coupled L_MPC | Coupled G_live | Uncoupled G | DD |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for h, reg, _, _ in CASES:
        for pr in PRICES:
            c_rows = [r for r in rows if r[:4] == (h, reg, True, pr)]
            u_rows = [r for r in rows if r[:4] == (h, reg, False, pr)]
            l0_c = mean(r[5] for r in c_rows)
            l1_c = mean(r[6] for r in c_rows)
            g_c = l0_c - l1_c
            g_u = mean(r[5] - r[6] for r in u_rows)
            print(f"| {h} / {reg} | {pr:.2f} | {l0_c:.3f} | {l1_c:.3f} | {g_c:+.3f} | {g_u:+.6f} | {g_c - g_u:+.3f} |")
