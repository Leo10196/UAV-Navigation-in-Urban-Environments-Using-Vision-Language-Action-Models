"""Action semantics pinned to OpenFly train/eval.py c075075; no model import."""
import numpy as np
REFERENCE_COMMIT='c075075497a7122bad82f5b76b9be926ad5a81b3'
VECTORS=np.array([[1,0,0,0,0,0,0,0],[0,3,0,0,0,0,0,0],
 [0,0,15,0,0,0,0,0],[0,0,0,15,0,0,0,0],[0,0,0,0,2,0,0,0],
 [0,0,0,0,0,2,0,0],[0,0,0,0,0,0,5,0],[0,0,0,0,0,0,0,5],
 [0,6,0,0,0,0,0,0],[0,9,0,0,0,0,0,0]])


def decode_details(vector, *, protocol='strict_v1'):
    """Describe dictionary matching and the explicitly selected upstream fallback.

    A finite but unmatched vector becomes STOP only under official_eval_v1.
    Callers select the protocol explicitly; official baselines use official_eval_v1.
    """
    if protocol not in ('strict_v1', 'official_eval_v1'):
        raise ValueError('Unknown action decoding protocol')
    action = np.asarray(vector, dtype=float)
    if action.shape != (8,) or not np.isfinite(action).all():
        raise ValueError('Expected finite 8-vector')
    rounded = np.rint(action)
    matches = np.flatnonzero(np.all(VECTORS == rounded, axis=1))
    standard_id = int(matches[0]) if len(matches) == 1 else None
    fallback = standard_id is None and protocol == 'official_eval_v1'
    return {
        'protocol': protocol,
        'reference_commit': REFERENCE_COMMIT,
        'action_id': 0 if fallback else standard_id,
        'standard_action_id': standard_id,
        'matched_standard_action': standard_id is not None,
        'fallback_to_stop': fallback,
        'stop_origin': 'fallback' if fallback else 'explicit' if standard_id == 0 else None,
        'rounded_action': [int(value) for value in rounded],
    }


