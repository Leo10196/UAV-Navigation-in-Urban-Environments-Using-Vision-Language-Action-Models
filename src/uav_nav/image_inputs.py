"""Explicit model-input channel policy; source image files are never rewritten."""
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image

CHANNEL_ORDERS = ('rgb', 'bgr_as_rgb')

def load_model_frames(paths, channel_order='rgb'):
    if channel_order not in CHANNEL_ORDERS:
        raise ValueError(f'Unsupported image channel order: {channel_order}')
    frames, records = [], []
    for source in paths:
        path = Path(source)
        with Image.open(path) as image:
            rgb = image.convert('RGB')
        pixels = np.asarray(rgb)
        if channel_order == 'bgr_as_rgb':
            # Emulate an uncompressed BGR array passed to Image.fromarray
            # without cvtColor, as in the pinned upstream AirSim eval path.
            pixels = pixels[:, :, ::-1].copy()
            frame = Image.fromarray(pixels)
        else:
            frame = rgb
        frames.append(frame)
        records.append({'path':str(path.resolve()), 'file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'shape':list(pixels.shape), 'pil_mode':frame.mode,
                        'input_uint8_sha256':hashlib.sha256(pixels.tobytes()).hexdigest(),
                        'channel_order':channel_order})
    return frames, records
