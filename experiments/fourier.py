import numpy as np


def fourier_notch(images):
    """Attenuate the three nominal carriers and their conjugates with one-bin Gaussian notches."""
    height, width = images.shape[-2:]
    fy = np.fft.fftfreq(height)[:, None] * height
    fx = np.fft.fftfreq(width)[None, :] * width
    response = np.ones((height, width))
    for center_y, center_x in ((0, width / 4.52), (0, width / 9.04), (height / 13.43, 0)):
        for sign in (-1, 1):
            radius_sq = (fy - sign * center_y) ** 2 + (fx - sign * center_x) ** 2
            response *= 1 - np.exp(-0.5 * radius_sq)
    response[0, 0] = 1
    spectrum = np.fft.fft2(images)
    return np.clip(np.fft.ifft2(spectrum * response).real, 0, 1).astype(np.float32)
