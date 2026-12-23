"""Render manuscript table bodies from the packaged numeric summaries."""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results/e21-e30"


def index(filename, *keys):
    with (DATA / filename).open(encoding="utf-8-sig", newline="") as f:
        rows = {}
        for row in csv.DictReader(f):
            key = tuple(row[k] for k in keys)
            if key in rows:
                raise ValueError(f"Duplicate {key} in {filename}")
            rows[key] = {k: float(v) for k, v in row.items() if k not in keys and v}
    return rows


def line(*cells):
    return " & ".join(map(str, cells)) + r" \\"


if __package__:
    from .joint import joint_rows
else:
    from joint import joint_rows


def tables():
    audit = index("audit.csv", "E", "condition")
    seq = index("sequence.csv", "model", "seq", "k")
    rings = index("summary29.csv", "arm")
    interp = index("means.csv", "seq", "method")
    reg, blocks, other, placement, held, direct = [], [], [], [], [], []
    for model, exp in [("TULIP", "24"), ("ILN", "25")]:
        ref = audit[exp, "0/0"]["iou10"]
        for k in range(4):
            a, b = [audit[exp, f"{k}/{s}"] for s in (0, k)]
            x, y = a["iou10"], b["iou10"]
            closure = f"{100*(y-x)/(ref-x):.1f}" if k else "--"
            errors = [f"{r[c]:.3f}" for c in ("mae_m", "cd_sum_m") for r in (a, b)]
            reg.append(line(model if not k else "", k, f"{x:.4f}", f"{y:.4f}", closure, *errors))
            if not k:
                continue
            stats = seq[model, "ref", str(k)]
            if max(abs(stats["matched"]-y), abs(stats["raw"]-x)) > 1e-6:
                raise ValueError("Sequence 08 replay mismatch")
            gains = [b[c]-a[c] for c in ("iou05", "iou10", "iou20")]
            gains.extend([stats["low"], stats["high"]])
            blocks.append(line(model if k == 1 else "", k, *(f"{g:.4f}" for g in gains)))
            z = seq[model, "seq00", str(k)]
            other.append(line(model, k, f"{z['raw']:.4f}", f"{z['matched']:.4f}",
                              f"{100*z['closure']:.1f}", int(z["wins"])))

    for key, label in [("order9", "Order"), ("warp9", "Warp"), ("linear9", "Linear"),
                       ("idw9", "IDW"), ("gauss9", "Gaussian"), ("edge9", "Edge"),
                       ("linear10", "Linear+")]:
        values = []
        for r in (audit["22", key], audit["26", key+"/full"]):
            values.extend([f"{r['iou']:.5f}", f"{r['mae_m']:.3f}", f"{r['cd_sum_m']:.3f}"])
        placement.append(line(label, *values))

    for (arm,), r in rings.items():
        name = "Linear" if arm == "linear physical" else " / ".join(arm.split()).replace("order","Order").replace("warp","Warp")
        rates = [r[c]*100 for c in ("n_valid","hits10","hits50")]
        labels = [r"$<0.01$" if 0 < v < .005 else f"{v:.2f}" for v in rates]
        extra = r["false_returns"]
        held.append(line(name,*labels,f"{r['sum_abs_all']:.3f}",
                         r"$<0.1$" if 0 < extra < .05 else f"{extra:.1f}"))
    for group, title in [("early","NSH first"), ("late","NSH last"), ("kitti","KITTI bins")]:
        if direct:
            direct.append(r"\midrule")
        for key, name in [("linear","Linear"), ("plane","Plane"), ("edge","Gated")]:
            r = interp[group, key]
            direct.append(line(title if key=="linear" else "", name, f"{100*r['hit10']:.2f}",
                               f"{100*r['hit50']:.2f}", f"{r['mae']:.3f}"))
    return dict(registration=reg, blocks=blocks, newrows=other, placement=placement,
                joint=joint_rows(), realrows=held, rows30=direct)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="Compare with an existing manuscript directory")
    args = parser.parse_args()
    for name, rows in tables().items():
        content = "\n".join(rows) + "\n"
        if args.check:
            file = args.check / (name + ".tex")
            if file.read_text(encoding="utf-8-sig").strip() != content.strip():
                raise SystemExit(f"Mismatch: {file}")
        else:
            out = ROOT / "output"
            out.mkdir(exist_ok=True)
            (out / (name+".tex")).write_text(content, encoding="utf-8")
        print(name, "OK")

