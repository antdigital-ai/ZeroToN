"""ZeroToN evaluation SDK. Importing the API client requires no ML packages."""


def __getattr__(name):
    if name in ("load_model", "evaluate"):
        from . import runtime

        return getattr(runtime, name)
    if name == "register_model":
        from .models import register_model

        return register_model
    raise AttributeError(name)
