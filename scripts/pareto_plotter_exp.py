import pandas as pd
import ast
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import pygmo as pg

DATA_ROOT = "data"

experiments = {
    "no biasing"  : ["A3_P6_S0_2"],
    "biasing"     : ["A3_P6_S0_1"],
    "biasing - 0.5-0.5"    : ["A3_P6_S0_11"],
    "biasing - regularized": ["A3_P6_S0_10"]
}

human_pref_ref = np.array([5.0, 35.0])


# ----------------------------
# Pareto front extraction
# ----------------------------
def get_final_front(csv):

    df = pd.read_csv(csv, usecols=["gen","raw_fitness"])
    df["fitness"] = df["raw_fitness"].apply(ast.literal_eval)

    final_gen = df.gen.max()
    pts = df[df.gen == final_gen]["fitness"].tolist()

    ndf,_,_,_ = pg.fast_non_dominated_sorting(points=pts)
    F = np.unique(np.array([pts[i] for i in ndf[0]]), axis=0)

    return F

# ----------------------------
# Plot
# ----------------------------
def main():

    plt.figure(figsize=(8,6))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for i,(label,prefixes) in enumerate(experiments.items()):

        files = []
        for p in prefixes:
            files += glob(f"{DATA_ROOT}/{p}*/savedata.csv")

        all_fronts = []

        for f in files:
            F = get_final_front(f)
            all_fronts.append(F)

        F = np.vstack(all_fronts)
        c = colors[i % len(colors)]
        
        F = -1 * F  

        plt.scatter(F[:,0], F[:,1], label=label, alpha=0.7)
    
    plt.scatter(human_pref_ref[0],human_pref_ref[1], label="Human preference point")

    plt.xlabel("Objective 1")
    plt.ylabel("Objective 2")
    plt.title("Final Generation Pareto Fronts")
    plt.grid(True)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()
