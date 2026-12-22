import logging

from deap import base, creator, tools
from ..algorithms.operators import random_bit_flip


def new_node_stats():
    """Additive per-node statistics: counts and sums only, so runs can later be merged by adding them."""
    return {"visits": 0, "obs": 0, "fit_sum": 0.0, "value_sum": 0.0, "noisy_feas": 0,
            "nb_evals": 0, "nb_noisy_feas": 0}


def NoisyBinaryCoLON(pert_attempts, len_sol, weights,
                     attr_function=None,
                     n_flips_mut=1,
                     n_flips_pert=2,
                     mutate_function=None,
                     perturb_function=None,
                     improv_method='best',
                     fitness_function=None,       # (func, kwargs); func must support return_violation=True
                     violation_function=None,     # (func, kwargs) TRUE violation v(x); <=0 feasible; annotations only
                     starting_solution=None,
                     true_fitness_function=None,  # accepted for interface parity with BinaryCoLON; unused
                     include_start_nodes: bool = False,
                     target_stop=None,
                     only_improving_perturbations: bool = True,
                     comparison_mode: str = "fitness",
                     re_evaluate_accepted_sol: bool = False):
    """
    Build a constrained LON from noisy evaluations by best-improvement iterated local search.

    Every evaluation is one call fitness_function(ind, return_violation=True), which returns
    ((noisy_fitness,), noisy_value, noisy_violation) from the same noisy draw. The three values are stored
    together on the individual and are never mixed with another evaluation.

    comparison_mode
      "fitness"  search decisions compare penalised noisy fitness only.
      "deb"      Deb's preorder on noisy values: looks-feasible beats looks-infeasible; two looks-infeasible
                 compare noisy violation (lower wins); two looks-feasible compare unpenalised noisy value.
    The true violation (violation_function) is used only for the deterministic true_* annotations, never for a
    search decision.

    Evaluation lifecycle
      An accepted neighbour or perturbation keeps the evaluation it was selected with
      (re_evaluate_accepted_sol=False), or receives one fresh paired evaluation on acceptance (True).
      Neighbours are freshly evaluated in every descent round. A rejected perturbation is discarded: the
      incumbent keeps its evaluation and the next perturbation is tried, with no new descent, visit or edge.
      Every accepted perturbation, including the last attempt, is followed by a descent and a recorded arrival.
      Rejected attempts count towards pert_attempts; with only_improving_perturbations an acceptance resets
      the counter, so the run ends after pert_attempts consecutive rejections. Without it every perturbation
      is accepted and the run makes exactly pert_attempts attempts.

    Recording (at each completed descent, i.e. each arrival at a local optimum)
      node_stats[opt]   visits; obs/fit_sum/value_sum/noisy_feas over distinct evaluations of the arriving
                        incumbent; nb_evals/nb_noisy_feas from the terminating round's neighbour evaluations.
      edges[(a, b)]     traversals between consecutive arrivals (self-loops when a descent returns to a).
      edge_noisy_feas   traversals whose target looked feasible on arrival.
      true_feas, true_neigh_feas   from violation_function on the genotype and its n_flips_mut neighbours.
    These describe the evaluations seen when ILS terminates at a genotype. An accepted sample is the best of
    several noisy draws (biased upwards), and the terminating neighbourhood is conditioned on none of its
    members winning; under "deb" an apparently infeasible optimum therefore always records zero noisy
    neighbourhood feasibility for that arrival. They are not unbiased estimates of expected noisy values.

    Returns a dict of plain built-ins:
      local_optima, edges, edge_noisy_feas, node_stats, true_feas, true_neigh_feas,
      comparison_mode, re_evaluate_accepted_sol
    """
    target_stop = None  # Target stop override (as in BinaryCoLON)
    if comparison_mode not in ("fitness", "deb"):
        raise ValueError(f"comparison_mode must be 'fitness' or 'deb', got {comparison_mode!r}")
    if fitness_function is None:
        raise ValueError("fitness_function is required and must support return_violation=True.")
    if violation_function is None:
        raise ValueError("violation_function is required (true violation v(x); <=0 means feasible).")
    if include_start_nodes:
        raise NotImplementedError("include_start_nodes is not supported by NoisyBinaryCoLON")
    if improv_method != 'best':
        raise NotImplementedError(f"improv_method {improv_method!r} not implemented; only 'best'.")

    # 1) Create Fitness and Individual classes if not existing
    # Check if CustomFitness exists with matching weights; recreate if weights differ
    if hasattr(creator, "CustomFitness"):
        if creator.CustomFitness.weights != weights:
            del creator.CustomFitness
            del creator.Individual
    if not hasattr(creator, "CustomFitness"):
        creator.create("CustomFitness", base.Fitness, weights=weights)
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.CustomFitness)

    # 2) Helper: generate all n_flips bit flips
    def generate_bit_flip_combinations(ind, n_flips):
        import itertools
        indices = range(len(ind))
        combinations = itertools.combinations(indices, n_flips)
        mutants = []
        for combo in combinations:
            mutant = toolbox.clone(ind)
            for index in combo:
                mutant[index] = 1 - mutant[index]
            mutants.append(mutant)
        return mutants

    # ---- Paired noisy evaluation: the only place fitness_function is called ----
    def evaluate(ind):
        out = fitness_function[0](ind, return_violation=True, **fitness_function[1])
        if not (isinstance(out, tuple) and len(out) == 3):
            raise TypeError("fitness_function must return ((noisy_fitness,), noisy_value, noisy_violation) "
                            f"when called with return_violation=True; got {out!r}")
        fit, value, viol = out
        ind.fitness.values = fit
        ind.noisy_value = value
        ind.noisy_violation = float(viol)
        ind.recorded = False  # not yet counted as a node observation

    # ---- Comparators (strict) ----
    def better_fitness(a, b):
        return a.fitness.values[0] > b.fitness.values[0]

    def better_deb(a, b):
        va, vb = a.noisy_violation, b.noisy_violation
        if va <= 0.0 < vb:
            return True
        if vb <= 0.0 < va:
            return False
        if va > 0.0:
            return va < vb                      # both look infeasible
        return a.noisy_value > b.noisy_value    # both look feasible

    better = better_deb if comparison_mode == "deb" else better_fitness

    def accept(candidate):
        if re_evaluate_accepted_sol:
            evaluate(candidate)
        return candidate

    # 3) Toolbox
    toolbox = base.Toolbox()
    toolbox.register("attribute", attr_function)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attribute, n=len_sol)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluate)
    toolbox.register("mutate", (lambda ind: mutate_function[0](ind, **mutate_function[1]))
                     if mutate_function else (lambda ind: ind))
    toolbox.register("perturb", (lambda ind: perturb_function[0](ind, **perturb_function[1]))
                     if perturb_function else (lambda ind: ind))

    # 4) Data
    local_optima = []       # insertion-ordered unique genotypes
    node_stats = {}         # opt -> new_node_stats()
    edges = {}              # (src, dst) -> traversals
    edge_noisy_feas = {}    # (src, dst) -> traversals whose target looked feasible
    true_feas = {}          # opt -> 1/0 from violation_function
    true_neigh = {}         # opt -> proportion of truly feasible n_flips_mut neighbours
    prev_local_opt = None

    def true_violation(bits):
        return float(violation_function[0](creator.Individual(list(bits)), **violation_function[1]))

    def true_annotations(opt):
        if opt not in true_feas:
            true_feas[opt] = 1 if true_violation(opt) <= 0.0 else 0
            neighbours = generate_bit_flip_combinations(creator.Individual(list(opt)), n_flips_mut)
            if neighbours:
                true_neigh[opt] = sum(true_violation(nb) <= 0.0 for nb in neighbours) / float(len(neighbours))
            else:
                true_neigh[opt] = 0.0

    def record_arrival(ind, mutants):
        nonlocal prev_local_opt
        opt = tuple(ind)
        if opt not in node_stats:
            local_optima.append(opt)
            node_stats[opt] = new_node_stats()
            true_annotations(opt)
        st = node_stats[opt]
        st["visits"] += 1
        looks_feasible = int(ind.noisy_violation <= 0.0)
        if not ind.recorded:  # each evaluation is one observation, however often it is presented
            st["obs"] += 1
            st["fit_sum"] += ind.fitness.values[0]
            st["value_sum"] += ind.noisy_value
            st["noisy_feas"] += looks_feasible
            ind.recorded = True
        st["nb_evals"] += len(mutants)
        st["nb_noisy_feas"] += sum(int(m.noisy_violation <= 0.0) for m in mutants)
        if prev_local_opt is not None:
            key = (prev_local_opt, opt)
            edges[key] = edges.get(key, 0) + 1
            edge_noisy_feas[key] = edge_noisy_feas.get(key, 0) + looks_feasible
        prev_local_opt = opt

    # Best-improvement descent from `individual`, then record the arrival. Returns the local optimum.
    def descend(individual):
        while True:
            mutants = generate_bit_flip_combinations(individual, n_flips_mut)
            for m in mutants:
                evaluate(m)
            best = individual
            for m in mutants:
                if better(m, best):
                    best = m
            if best is individual:
                break  # terminating round: `mutants` is the optimum's evaluated neighbourhood
            individual = accept(best)
        record_arrival(individual, mutants)
        return individual

    def target_reached(ind):
        return (target_stop is not None and ind.fitness.values[0] >= target_stop
                and true_feas[tuple(ind)] == 1)

    # 5) Create and evaluate a starting solution, then descend to the first local optimum
    if starting_solution is not None:
        individual = creator.Individual(starting_solution)
    else:
        individual = creator.Individual([toolbox.attribute() for _ in range(len_sol)])
    evaluate(individual)
    individual = descend(individual)

    # 6) Perturbation attempts; only an accepted perturbation leads to another descent and arrival
    pert_attempt = 0
    while pert_attempt < pert_attempts and not target_reached(individual):
        pert_attempt += 1
        perturbed = toolbox.clone(individual)
        perturbed[:], _ = random_bit_flip(perturbed, n_flips=n_flips_pert, exclude_indices=None)
        evaluate(perturbed)

        if pert_attempt % 100 == 0:
            logging.info(f"PertAttmpt: {pert_attempt}")

        if not only_improving_perturbations or better(perturbed, individual):
            individual = accept(perturbed)
            if only_improving_perturbations:
                pert_attempt = 0
                logging.info(f"Accepted perturbation ({comparison_mode}). "
                             f"Curr f={individual.fitness.values[0]:.6f}, v={individual.noisy_violation:.6g}")
            individual = descend(individual)
        # rejected: keep the incumbent and its evaluation; the next iteration tries another perturbation

    return {
        "local_optima": local_optima,
        "edges": edges,
        "edge_noisy_feas": edge_noisy_feas,
        "node_stats": node_stats,
        "true_feas": true_feas,
        "true_neigh_feas": true_neigh,
        "comparison_mode": comparison_mode,
        "re_evaluate_accepted_sol": re_evaluate_accepted_sol,
    }
