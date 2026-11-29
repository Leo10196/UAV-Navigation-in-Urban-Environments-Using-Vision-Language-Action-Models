"""Physical execution scales; model token encodings remain upstream-compatible."""

OFFICIAL = 'official_step_v1'
MICROSTEP = 'microstep_v1'


def execution_spec(name=OFFICIAL):
    """Return a fresh JSON-compatible specification of one execution protocol."""
    if name == OFFICIAL:
        return {'name': OFFICIAL, 'forward_m': {'1': 3., '8': 6., '9': 9.}, 'turn_deg': 30.}
    if name == MICROSTEP:
        return {'name': MICROSTEP, 'forward_m': {'1': 1., '8': 2., '9': 3.}, 'turn_deg': 10.}
    raise ValueError('Unknown execution protocol: '+str(name))


