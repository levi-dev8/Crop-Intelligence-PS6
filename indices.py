import torch

# Sentinel-2 band positions
RED = 3      # B04
GREEN = 2    # B03
NIR = 7      # B08
SWIR = 11    # B11


def calculate_ndvi(x):
    red = x[:, RED]
    nir = x[:, NIR]

    return (nir - red) / (nir + red + 1e-6)


def calculate_ndwi(x):
    green = x[:, GREEN]
    nir = x[:, NIR]

    return (green - nir) / (green + nir + 1e-6)


def calculate_ndmi(x):
    nir = x[:, NIR]
    swir = x[:, SWIR]

    return (nir - swir) / (nir + swir + 1e-6)