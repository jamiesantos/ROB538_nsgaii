
import ast
import pandas as pd
import numpy as np
import torch
from HumanPreference import (
    AspirationHumanSimulation,
    FeatureAspirationPreference
)

filename = "data/A3_P6_S0_1/savedata.csv"

def load_population(filename, gen=None):
    """Load policies and objective fitnesses from savedata.csv."""

    df = pd.read_csv(filename)

    if gen is not None:
        df = df[df["gen"] == gen]

    # Convert string representations of lists into arrays.
    ids = df["id"].to_numpy()
    fitnesses = np.array([
        ast.literal_eval(f)
        for f in df["raw_fitness"]
    ], dtype=float)

    return ids, fitnesses

filename = "data/A3_P6_S0_1/savedata.csv"

target = np.array([-5.0, -35.0])
scales = np.array([65.0, 65.0])

ids, fitnesses = load_population(filename, gen=1999)

#for num_comparisons in [5, 10, 20, 50, 100, 150, 200]:
for num_comparisons in [100, 150, 200, 500, 1000]:

    human = AspirationHumanSimulation(
        target=target,
        scales=scales,
        noise=0.05,
        seed=42
    )

    comparisons = human.generate_comparisons(
        fitnesses, num_pairs=num_comparisons
    )

    model = FeatureAspirationPreference(
        scales=scales,
        learning_rate=0.01
    )

    # Initialize the learned target near the population center,
    # rather than at (0, 0).
    # with torch.no_grad():
    #     model.target.copy_(
    #         torch.tensor(fitnesses.mean(axis=0), dtype=torch.float32)
    #     )

    loss = model.train(fitnesses, comparisons, epochs=500)

    ranking = model.rank(fitnesses)

    print(f"\nComparisons: {num_comparisons}")
    print("True aspiration point:", human.target)
    print("Learned aspiration point:", model.target)
    print("Training loss:", loss)
    print("Top 5 policies:")
    print(fitnesses[ranking[:5]])

# Compare true and learned preferences
true_utilities = human.utility(fitnesses)
learned_utilities = model.predict(fitnesses)

true_ranking = np.argsort(-true_utilities)
learned_ranking = np.argsort(-learned_utilities)

from scipy.stats import kendalltau

true_ranks = np.argsort(true_ranking)
learned_ranks = np.argsort(learned_ranking)

print("Kendall correlation:",
      kendalltau(true_ranks, learned_ranks).statistic)

print("True top 5:")
print(fitnesses[true_ranking[:5]])

print("Learned top 5:")
print(fitnesses[learned_ranking[:5]])