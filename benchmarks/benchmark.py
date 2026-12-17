"""Time standalone Libretto operations on deterministic synthetic SBS96 spectra."""
import argparse
import json
import subprocess
import sys
from time import perf_counter


CASES = ("fit", "match", "refit", "retain")


def spectra(specimens):
    """Common seeded counts, matching profiles and full catalog."""
    import numpy as np
    from libretto import Matrix

    rng = np.random.default_rng(1729)
    C = Matrix(rng.dirichlet(np.full(96, .06), 101).T,
               cols=tuple(f"reference-{j}" for j in range(101)), channel_system="SBS96")
    mixtures = .65*C.values[:, :8:2] + .35*C.values[:, 1:8:2]
    W = np.stack([rng.multinomial(20_000, w)/20_000 for w in mixtures.T], axis=1)
    weights = rng.dirichlet(np.full(8, .35), specimens)
    X = np.stack([rng.multinomial(int(n), C.values[:, :8] @ w)
                  for n, w in zip(rng.integers(1000, 8001, specimens), weights)], axis=1)
    return X, W, C


def _case(case, specimens, draws):
    import resource
    from libretto import fit, match, provenance, refit

    X, W, C = spectra(specimens)
    # Prepare the offered panel before timing either refit.
    if case in ("refit", "retain"):
        panel = match(W, C).panel
    start = perf_counter()
    if case == "fit":
        result = fit(X, C)
    elif case == "match":
        result = match(W, C)
    else:
        result = refit(X, C, panel=panel, draws=draws, retain_draws=case == "retain")
    seconds = perf_counter()-start
    raw = sum(v.nbytes for v in result.bootstrap.draws.values()) if case == "retain" else 0
    # Darwin reports bytes. Linux reports KiB.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = dict(case=case, seconds=round(seconds, 3), panel=len(result.panel),
                  peak_rss_mib=round(rss / (2**20 if sys.platform == "darwin" else 1024), 1),
                  raw_draws_mib=round(raw / 2**20, 1))
    if case == "fit":
        print(provenance())
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specimens", type=int, default=6)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    if min(args.specimens, args.draws) <= 0:
        parser.error("specimens and draws must be positive")
    if args.case:
        _case(args.case, args.specimens, args.draws)
    else:
        # Each process gets its own resident memory high-water mark.
        for case in CASES:
            subprocess.run([sys.executable, __file__, "--case", case, "--specimens",
                            str(args.specimens), "--draws", str(args.draws)], check=True)


if __name__ == "__main__":
    main()
