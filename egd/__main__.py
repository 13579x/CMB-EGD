"""python -m egd input.npz output.npz [--background background.npz]"""

import argparse
import numpy as np
from . import decode, prepare_evidence, change_evidence, load_background


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--background")
    args = p.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        p0 = data["p0"]
        if args.background:
            cubes = prepare_evidence(data["embedding"], data["optical"], data["sar"], data["ndvi_count"])
            z = change_evidence(cubes, load_background(args.background))
        else:
            z = data["z"]
        labels = decode(p0, z)
    np.savez_compressed(args.output, labels=labels)


if __name__ == "__main__":
    main()
