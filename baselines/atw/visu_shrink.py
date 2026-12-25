import numpy as np


def visu_threshold(noise_sd, n):
    return noise_sd * np.sqrt(2 * np.log(n))
