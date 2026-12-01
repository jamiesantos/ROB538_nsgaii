import argparse
import pandas as pd
import ast
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
import pygmo as pg

DATA_ROOT = "data"

experiments = {
    "no biasing"  : ["A3_P6_S0_1_unbiased"],
}

# ----------------------------
# Pareto front extraction
# ----------------------------
def get_front(csv, generation):

    df = pd.read_csv(csv, usecols=["gen", "raw_fitness"])
    df["fitness"] = df["raw_fitness"].apply(ast.literal_eval)

    if generation is None:
        generation = df.gen.max()
    pts = df[df.gen == generation]["fitness"].tolist()
    if not pts:
        return None

    ndf, _, _, _ = pg.fast_non_dominated_sorting(points=pts)
    F = np.unique(np.array([pts[i] for i in ndf[0]]), axis=0)

    return F


def get_final_front(csv):
    return get_front(csv, generation=None)


# ----------------------------
# Plot
# ----------------------------
def main(generations=None, generation_labels=None):

    plt.figure(figsize=(8,6))
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    has_points = False

    if generations is None:
        for i, (label, prefixes) in enumerate(experiments.items()):

            files = []
            for p in prefixes:
                files += glob(f"{DATA_ROOT}/{p}*/savedata.csv")

            all_fronts = []
            for f in files:
                F = get_final_front(f)
                if F is not None:
                    all_fronts.append(F)

            if not all_fronts:
                continue

            F = -1 * np.vstack(all_fronts)  # Return to the original objective space
            plt.scatter(F[:, 0], F[:, 1], color=colors[i % len(colors)],
                        label=label, alpha=0.7)
            has_points = True

        title = "Final Generation Pareto Fronts"
    else:
        for generation_index, generation in enumerate(generations):
            fronts = []
            for _, prefixes in experiments.items():
                files = []
                for prefix in prefixes:
                    files += glob(f"{DATA_ROOT}/{prefix}*/savedata.csv")

                for csv in files:
                    F = get_front(csv, generation)
                    if F is not None:
                        fronts.append(F)

            if not fronts:
                raise ValueError(f"No data found for requested generation {generation}.")

            label = (
                generation_labels[generation_index]
                if generation_labels is not None
                else f"Generation {generation}"
            )
            F = -1 * np.vstack(fronts)  # Return to the original objective space
            plt.scatter(F[:, 0], F[:, 1],
                        color=colors[generation_index % len(colors)],
                        label=label, alpha=0.7)
            has_points = True

        title = "Pareto Fronts by Generation"

    if not has_points:
        raise ValueError("No Pareto-front points found for the selected experiment(s).")

    plt.xlabel("Objective 1")
    plt.ylabel("Objective 2")
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot experiment Pareto fronts from final or selected generations."
    )
    parser.add_argument(
        "--generations",
        nargs="+",
        metavar="GEN",
        help="Plot these generation numbers instead of final ones (e.g. --generations 999 1999).",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        help="Optional legend labels corresponding to --generations.",
    )
    args = parser.parse_args()

    if args.generations is None and args.labels is not None:
        parser.error("--labels can only be used with --generations.")
    try:
        generation_values = (
            [
                generation.strip()
                for value in args.generations
                for generation in value.split(",")
                if generation.strip()
            ]
            if args.generations is not None
            else None
        )
        if generation_values is not None and not generation_values:
            parser.error("--generations must include at least one generation number.")
        generations = (
            [int(generation) for generation in generation_values]
            if generation_values is not None
            else None
        )
    except ValueError:
        parser.error("--generations must contain integer generation numbers.")
    if args.labels is not None and len(args.labels) != len(generations):
        parser.error("--labels must provide one label for each requested generation.")

    main(generations=generations, generation_labels=args.labels)
