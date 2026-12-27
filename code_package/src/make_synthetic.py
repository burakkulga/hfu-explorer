"""
Generate the synthetic example data set (data/synthetic_plugs.csv).

The file mimics the general behaviour of a laminated, partly unconsolidated
sandstone core (77 plugs, porosity 0.22-0.40, four overlapping flow-zone-indicator
populations, so that the FZI distribution has no empty interval) but is NOT derived from any measured sample: every value comes
from the random draws below. Real core data are not distributed.

A small linear congruential generator (Numerical Recipes constants) and the
Box-Muller transform are used instead of numpy's generator so that the file
can be regenerated bit-for-bit on any platform with plain Python.

    python src/make_synthetic.py
"""
import math
from pathlib import Path

SEED = 20261267
COUNTS = [6, 16, 31, 24]                    # plugs per synthetic population
MU = [-0.75, -0.37, -0.05, 0.25]            # mean log10 FZI (FZI in um)
SD = [0.08, 0.12, 0.09, 0.10]               # st. dev. of log10 FZI
PHI_MIN, PHI_MAX = 0.22, 0.40               # porosity range (fraction)
DEPTH_SPAN = 25.0                           # relative depth span (m)


class LCG:
    def __init__(self, seed):
        self.x = seed % 2**32

    def uniform(self):
        self.x = (1664525 * self.x + 1013904223) % 2**32
        return (self.x + 0.5) / 2**32

    def normal(self):
        u1, u2 = self.uniform(), self.uniform()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def generate(seed=SEED):
    g = LCG(seed)
    rows = []
    for u, n in enumerate(COUNTS):
        for _ in range(n):
            lf = MU[u] + SD[u] * g.normal()
            phi = round(PHI_MIN + (PHI_MAX - PHI_MIN) * g.uniform(), 3)
            fzi = 10 ** lf
            k = 1014.0 * fzi ** 2 * phi ** 3 / (1 - phi) ** 2
            rho = round(2.55 + 0.20 * g.uniform(), 2)
            depth = DEPTH_SPAN * g.uniform()
            rows.append((depth, phi, float(f"{k:.3g}"), rho))
    rows.sort()                                  # order by relative depth
    return rows


def main():
    out = Path(__file__).resolve().parent.parent / "data" / "synthetic_plugs.csv"
    out.parent.mkdir(exist_ok=True)
    lines = ["sample_id,depth_rel_m,poro_frac,perm_mD,grain_density"]
    for i, (z, p, k, r) in enumerate(generate(), 1):
        lines.append(f"S{i:02d},{z:.2f},{p:.3f},{k:g},{r:.2f}")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(lines) - 1} synthetic plugs)")


if __name__ == "__main__":
    main()
