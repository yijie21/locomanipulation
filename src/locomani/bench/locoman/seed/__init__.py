"""The seed teacher package for LocoMan (target=truth, controller=native): `parameters(task)` is the default dict, `apply_set`
overrides parameters by name (an unknown name raises), `run(env)` is the teacher's part of one takeover episode. Loaded by path
(run.load_package), frozen for the loop."""


def parameters(task: str = "") -> dict:
    from . import skill as S

    return dict(S.K)


def apply_set(overrides: dict, task: str = "") -> dict:
    """The seed's parameters with `overrides` set. Unknown names raise KeyError (a typo must not run silently)."""
    K = parameters(task)
    unknown = sorted(set(overrides or {}) - set(K))
    if unknown:
        raise KeyError(f"unknown parameters {unknown}")
    K.update(overrides or {})
    return K


def run(env) -> dict:
    """The teacher's part of one episode on the facade `env`, from the takeover root. Returns when it hands back (or the
    episode ends first); what it returns is kept in the row's `flow`."""
    from . import skill as S

    return S.run(env)
