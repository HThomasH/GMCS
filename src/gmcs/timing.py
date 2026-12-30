"""Duration of one simulation tick."""


def validate_time_step(value: object) -> float:
    """Return a positive finite duration in seconds."""
    if type(value) in (int, float):
        try:
            seconds = float(value)
        except OverflowError:
            pass
        else:
            if 0 < seconds < float("inf"):
                return seconds
    raise ValueError("time_step must be a positive finite number of seconds")
