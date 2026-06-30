def estimate_stress(ndvi,ndwi,ndmi):

    ndvi = ndvi.mean().item()
    ndwi = ndwi.mean().item()
    ndmi = ndmi.mean().item()

    if ndvi > 0.7 and ndwi > 0.2 and ndmi > 0.2:

        return "Low"

    elif ndvi > 0.5 and ndwi > 0.1:

        return "Moderate"

    else:

        return "High"