import random
import torch
import numpy as np
import math
import pygmo as pg
import os
from HumanPreference import (
    AspirationHumanSimulation,
    FeatureAspirationPreference
)

import Algorithm

class NSGAII(Algorithm.CentralisedAlgorithm):
    def __init__(self, alg_config_filename, domain_name, rover_config_filename, data_filename):
        super().__init__(alg_config_filename, domain_name, rover_config_filename, data_filename)

        self.preference_model = None

        # Simulated human parameters
        self.human_target = np.array([-5.0, -35.0])
        self.preference_scales = np.array([65.0, 65.0])
        self.num_comparisons = 1000

    def learn_human_preference(self):
        """Learn human preferences from the current population."""

        fitnesses = np.array([
            ind.raw_fitness for ind in self.pop
        ], dtype=float)

        human = AspirationHumanSimulation(
            target=self.human_target,
            scales=self.preference_scales,
            noise=0.05,
            seed=42
        )

        comparisons = human.generate_comparisons(
            fitnesses,
            num_pairs=self.num_comparisons
        )

        model = FeatureAspirationPreference(
            scales=self.preference_scales,
            learning_rate=0.01
        )

        loss = model.train(
            fitnesses,
            comparisons,
            epochs=500
        )

        self.preference_model = model

        print(f"\nComparisons: {self.num_comparisons}")
        print("True aspiration point:", human.target)
        print("Learned aspiration point:", model.target)
        print("Training loss:", loss)

    def get_preference_order(self):
        """Order population by Pareto rank, then human preference."""

        points = [ind.fitness for ind in self.pop]

        # Obtain nondominated fronts
        fronts, _, _, _ = pg.fast_non_dominated_sorting(
            points=points
        )

        # Get human utility for each individual
        fitnesses = np.array([
            ind.raw_fitness for ind in self.pop
        ], dtype=float)

        utilities = self.preference_model.predict(fitnesses)

        if isinstance(utilities, torch.Tensor):
            utilities = utilities.detach().cpu().numpy()

        utilities = np.asarray(utilities).reshape(-1)

        # Sort individuals within each Pareto front
        ordered_indices = []

        for front in fronts:
            front = list(front)

            front.sort(
                key=lambda i: utilities[i],
                reverse=True
            )

            ordered_indices.extend(front)

        return ordered_indices
 
    def evolve(self, gen=0, traj_write_freq=100):
        """Evolve the population using NSGA-II."""
        # Perform rollout and assign fitness to each individual
        for ind in self.pop:
            # Reset the fitness
            ind.reset_fitness()
            # Conduct rollout
            trajectory, fitness_dict = self.interface.rollout(ind.joint_policy)

            if len(fitness_dict) != self.num_objs:
                raise ValueError(f"[NSGA-II] Expected {self.num_objs} objectives, but got {len(fitness_dict)}.")
            # Store the rollout trajectory
            ind.trajectory = trajectory
            # Store fitness
            raw_fitness_dict = fitness_dict.copy()  # Store the unshaped fitness for evaluation
            for f in fitness_dict:
                ind.fitness[f] = -fitness_dict[f] # NOTE: The fitness sign is flipped to match Pygmo convention
                ind.raw_fitness[f] = -raw_fitness_dict[f]  # unshaped, for evaluation

            # Add this individual's data to the logger
            self.data_logger.add_data(key='gen', value=gen)
            self.data_logger.add_data(key='id', value=ind.id)
            self.data_logger.add_data(key='fitness', value=ind.fitness)
            self.data_logger.add_data(key='raw_fitness', value=ind.raw_fitness)
            if gen == self.num_gens - 1 or gen % traj_write_freq == 0:
                self.data_logger.add_data(key='trajectory', value=ind.trajectory)
            else:
                self.data_logger.add_data(key='trajectory', value=None)
            self.data_logger.write_data()
        
        # Introduce human preference after 1000 unbiased generations
        if gen == 999 and self.preference_model is None:
            self.learn_human_preference()
            print("Human preference model learned and integrated into the selection process.")
    
        # Sort according to Pareto dominance and human preference
        if self.preference_model is not None:
            sorted_indices = self.get_preference_order()
        else:
            sorted_indices = pg.sort_population_mo(
                points=[ind.fitness for ind in self.pop]
            )

        # Keep the top half
        sorted_indices = sorted_indices[:len(sorted_indices)//2]

        parent_set = [self.pop[i] for i in sorted_indices]
        
        # Create empty offpring set
        offspring_set = []

        # Fill up the offspring set to the pop_size via offspring-creation
        while len(parent_set) + len(offspring_set) < self.pop_size:
            # Select 2 parents via binary tournament
            idx1, idx2 = random.sample(range(len(sorted_indices)), 2) # Sample two indices from the list
            parent1 = parent_set[min(idx1, idx2)] # choose the lower (more fit) option
            idx1, idx2 = random.sample(range(len(sorted_indices)), 2) # Sample two indices from the list
            parent2 = parent_set[min(idx1, idx2)] # choose the lower (more fit) option
            # Get the offsprings by crossing over these Individuals
            offspring1, offspring2 = self.utils.crossover(parent1, parent2, self.glob_ind_counter)
            # Mutate the offsprings by adding noise
            offspring1.mutate()
            offspring2.mutate()
            # Add to the offspring set
            offspring_set.extend([offspring1, offspring2])
            # Update the global id counter
            self.glob_ind_counter += 2
        
        # Set the population to the parent + offspring set
        self.pop = parent_set
        self.pop.extend(offspring_set)

        random.shuffle(self.pop) # NOTE: This is so that equally dominnat offpsrings in later indices don't just get thrown out

        # Minimal checkpoint: save latest population state so experiments can be resumed.
        try:
            run_dir = self.interface.rover_env.data_dir
            if run_dir is None and getattr(self, 'data_logger', None) and getattr(self.data_logger, 'target_filename', None):
                run_dir = os.path.dirname(self.data_logger.target_filename)
            if run_dir is not None:
                ckpt = {
                    'gen': gen,
                    'glob_ind_counter': self.glob_ind_counter,
                    'num_gens': self.num_gens,
                    'pop_size': self.pop_size,
                    'population': [],
                    'traj_write_freq': traj_write_freq,
                }
                for ind in self.pop:
                    ind_entry = {
                        'id': ind.id,
                        'fitness': ind.fitness,
                        'raw_fitness': ind.raw_fitness,
                        'policies': [p.state_dict() for p in ind.joint_policy]
                    }
                    ckpt['population'].append(ind_entry)

                latest_path = os.path.join(run_dir, 'latest_checkpoint.pth')
                tmp_path = latest_path + '.tmp'
                torch.save(ckpt, tmp_path)
                try:
                    os.replace(tmp_path, latest_path)
                except Exception:
                    # best-effort move
                    os.rename(tmp_path, latest_path)
        except Exception:
            # Don't interrupt evolution if checkpointing fails
            pass