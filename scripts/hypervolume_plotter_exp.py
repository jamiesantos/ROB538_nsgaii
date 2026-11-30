import pandas as pd
import ast
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from scipy.stats import sem
from pymoo.indicators.hv import HV
import pygmo as pg
import os

from concurrent.futures import ProcessPoolExecutor

# ----------------------------
# 1. Specify experiments here
# ----------------------------
DATA_ROOT = "data"
#SEEDS = {1, 2, 3, 4, 5, 6, 7}   # or "all"
SEEDS = {1,2}

experiments = {
 "no biasing"           : ["A3_P6_S0_2"],
 "biasing - feature"    : ["A3_P6_S0_1"],
 "biasing - 0.5-0.5"    : ["A3_P6_S0_11"],
 "biasing - regularized": ["A3_P6_S0_10"]

}

hv_indicator = HV(ref_point=np.array([0,0]))

def resolve(path):
    """Accept a run folder name, a folder path, or a direct csv path."""
    if path.endswith(".csv"):
        return path
    return os.path.join(DATA_ROOT, path, "savedata.csv")


# ----------------------------
# 2. HV computation
# ----------------------------
def compute_hv(csv):
    df = pd.read_csv(csv, usecols=["gen","raw_fitness"])
    df["fitness"] = df["raw_fitness"].apply(ast.literal_eval)

    hv = {}

    for g in df.gen.unique():
        pts = df[df.gen==g]["fitness"].tolist()

        ndf,_,_,_ = pg.fast_non_dominated_sorting(points=pts)
        F = np.unique(np.array([pts[i] for i in ndf[0]]), axis=0)

        hv[g] = hv_indicator(F)

    return hv

# ----------------------------
# 3. Plot
# ----------------------------
def main_seeds():
    plt.figure(figsize=(10,6))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for i,(label,prefixes) in enumerate(experiments.items()):

        files = []
        for p in prefixes:
            # if plotting all seeds
            if SEEDS == "all":
                pattern = f"{DATA_ROOT}/{p}*/savedata.csv"
                files += glob(pattern)

            # if plotting specific seeds
            else:
                for s in SEEDS:
                    pattern = f"{DATA_ROOT}/{p}{s}/savedata.csv"
                    files += glob(pattern)

        hv_per_gen = {}

        with ProcessPoolExecutor() as ex:
            results = list(ex.map(compute_hv, files))

        for hv in results:
            for g,v in hv.items():
                hv_per_gen.setdefault(g,[]).append(v)

        gens = sorted(hv_per_gen.keys())
        mean = np.array([np.mean(hv_per_gen[g]) for g in gens])
        err  = np.array([sem(hv_per_gen[g])  for g in gens])

        c = colors[i%len(colors)]
        plt.plot(gens,mean,label=label)
        plt.fill_between(gens,mean-err,mean+err,alpha=0.2)

    plt.xlabel("Generation")
    plt.ylabel("Hypervolume")
    plt.title("Pareto Front Hypervolume Over Time")
    plt.grid(True)
    plt.legend()
    plt.show()

def main():
    runs = {}
    for label, spec in experiments.items():
        specs = [spec] if isinstance(spec, str) else list(spec)
        files = [resolve(s) for s in specs]
        missing = [f for f in files if not os.path.exists(f)]
        if missing:
            raise FileNotFoundError(f"[{label}] missing: {missing}")
        runs[label] = files

    # Compute all HVs in parallel in one pass
    all_files = [f for fs in runs.values() for f in fs]
    with ProcessPoolExecutor() as ex:
        hv_by_file = dict(zip(all_files, ex.map(compute_hv, all_files)))

    plt.figure(figsize=(10, 6))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, (label, files) in enumerate(runs.items()):
        c = colors[i % len(colors)]

        if len(files) == 1:
            hv = hv_by_file[files[0]]
            gens = sorted(hv)
            plt.plot(gens, [hv[g] for g in gens], label=label, color=c)
        else:
            hv_per_gen = {}
            for f in files:
                for g, v in hv_by_file[f].items():
                    hv_per_gen.setdefault(g, []).append(v)
            gens = sorted(hv_per_gen)
            mean = np.array([np.mean(hv_per_gen[g]) for g in gens])
            err = np.array([sem(hv_per_gen[g]) for g in gens])
            plt.plot(gens, mean, label=f"{label} (n={len(files)})", color=c)
            plt.fill_between(gens, mean - err, mean + err, alpha=0.2, color=c)

    plt.xlabel("Generation")
    plt.ylabel("Hypervolume")
    plt.title("Pareto Front Hypervolume Over Time")
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()

