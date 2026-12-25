import numpy as np


def bayes_threshold(observed, noise_var):
    clean_sd = np.sqrt(np.maximum(np.asarray(observed) - noise_var, 0))
    return np.divide(noise_var, clean_sd, out=np.full_like(clean_sd, np.inf),
                     where=clean_sd > 0)
