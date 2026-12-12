"""Time-step and cooldown semantics shared by game transition rules."""

from math import isclose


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


def ready_this_step(cooldown: float, time_step: float) -> bool:
    """A cooldown expiring at the step boundary belongs to the next step."""
    return cooldown < time_step and not isclose(cooldown, time_step, rel_tol=1e-12)


def advance_cooldown(cooldown: float, time_step: float, delay: float = 0) -> float:
    """Advance the clock and optionally add the delay of an accepted action."""
    return max(0.0, delay + (cooldown - time_step))
