"""Constants of the vote and of the choice of whorls. They do not affect the training of the networks."""
THRESHOLDS = tuple(round(0.04 + 0.015 * i, 3) for i in range(38))  # thresholds for the mean chance in a window
LOWEST = {"FI": 0.0, "NO": 0.8, "SE": 0.0}  # lowest whorl (m); no NO tree has a label below 0.85 m
UNBLUR_ROUNDS = 8  # rounds of the Richardson-Lucy method
LOWER_HALF = {"FI": 0.0, "NO": 0.04, "SE": 0.0}  # how much lower the threshold is in the lower half of a tree
PLOT_LEVEL = {"source": "NO", "reach": 0.3, "prior": 0.1, "cap": 0.1}  # m; prior: standard deviation
# HeightTrust: penalty on the squared slopes, every how many rows are used for the fit
TRUST = {"ridge": 2e-4, "every": 3}
# OneStep: distance (rows) below which two whorls are close; cross-entropy method: rounds, drawn and kept settings per
# round, weight of the distance from the start, number of runs that are averaged
ONE_STEP = {"source": "FI", "near": 19, "rounds": 20, "draws": 24, "kept": 7, "pull": 0.0005, "starts": 2}
# F1 of evenly spaced whorls on the test trees, for which the Skill is 0 (from published scores); only used in the log
SKILL_ZERO = {"FI": 0.377, "NO": 0.363, "SE": 0.623}
