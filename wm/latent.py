def scale(latents, spread):
    return latents / (2 * spread)


def unscale(latents, spread):
    return latents * (2 * spread)