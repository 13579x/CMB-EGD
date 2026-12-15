"""python examples/evaluate_npz.py input.npz metrics.csv"""

import argparse, csv
import numpy as np
from egd import decode
from egd.controls import decode_control, fit_js_background
from egd.evaluation import evaluate, evaluate_change_events

p = argparse.ArgumentParser()
p.add_argument("input")
p.add_argument("output")
a = p.parse_args()
with np.load(a.input, allow_pickle=False) as f:
    p0 = f["p0"]
    z = f["z"]
    reference = f["reference"]
    labels = {"RF": p0.argmax(-1), "EGD": decode(p0, z), "FIX": decode_control(p0), "P-JS": decode_control(p0, "P-JS")}
    if "panel_p0" in f:
        labels["P-JSnorm"] = decode_control(p0, "P-JSnorm", background=fit_js_background(f["panel_p0"]))
rows = [{"method": m, **evaluate(y, reference), **evaluate_change_events(y, reference)} for m, y in labels.items()]
with open(a.output, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
