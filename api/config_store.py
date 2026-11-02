"""Config persistence shared by write routes."""

import os


def save_config_preserving_secrets(cm) -> None:
    """Persist config, then restore the secrets save_config() strips.

    save_config() deletes main_api_keys and the coingecko key from the *live*
    config dict before writing (so they never reach disk -- correct). But that
    dict is the process-wide singleton the tracker also holds, so the keys are
    put straight back afterwards, leaving the file clean and the running
    process intact.
    """
    try:
        cm.save_config()
    finally:
        cm.config["main_api_keys"] = getattr(cm, "main_api_keys", None)
        cm.config.setdefault("apis", {}).setdefault("coingecko", {})[
            "api_key"
        ] = os.getenv("COINGECKO_API_KEY")
