"""Scientific config inheritance; optional site paths never fall back to a cluster."""
import os
from pathlib import Path
import re
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def merge(left, right):
    result = dict(left)
    for key, value in right.items():
        result[key] = merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def _read(path, seen):
    path = resolve_path(path)
    if path in seen:
        raise ValueError("Configuration inheritance cycle")
    with path.open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    parents = config.pop("extends", [])
    parents = [parents] if isinstance(parents, str) else parents
    if not isinstance(parents, list):
        raise ValueError("extends must be a path or list of paths")
    base = {}
    for parent in parents:
        base = merge(base, _read(path.parent / parent, seen | {path}))
    return merge(base, config)


def load_config(path, _seen=None):
    config = _read(path, set(_seen or []))
    for section in ("dataset", "split", "model", "extraction", "probe"):
        if not isinstance(config.get(section), dict):
            raise ValueError(f"Missing configuration section: {section}")
    return config


def expand_settings(value, context):
    if isinstance(value, dict):
        return {k: expand_settings(v, context) for k, v in value.items()}
    if isinstance(value, list):
        return [expand_settings(v, context) for v in value]
    if not isinstance(value, str):
        return value
    def replace(match):
        key = match[1]
        if key not in context or context[key] is None:
            raise ValueError(f"Unresolved required setting: {key}")
        return str(context[key])
    return re.sub(r"\$\{([^}]+)\}", replace, value)


def load_site(path):
    path = resolve_path(path)
    site = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(site, dict) or site.get("site_version") != 1:
        raise ValueError("Expected site_version: 1")
    context = {}
    for key, alias in (("workspace_root", "workspace"), ("python", "python"), ("hf_home", "hf_home")):
        value = site.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Missing required site setting: {key}")
        if any(c in value for c in "\n\r\0"):
            raise ValueError(f"Invalid control character in site path: {key}")
        value = Path(expand_settings(value, context)).expanduser()
        value = value if value.is_absolute() else path.parent / value
        # A venv's interpreter symlink must retain its environment entry point.
        # Resolving it selects the shared base interpreter without the venv.
        value = Path(os.path.abspath(value)) if key == "python" else value.resolve()
        site[key] = context[alias] = str(value)
    if not isinstance(site.get("scheduler"), dict):
        raise ValueError("Missing required site scheduler mapping")
    cpus = site["scheduler"].get("cpus")
    if type(cpus) is not int or cpus < 1:
        raise ValueError("Missing required positive site scheduler.cpus")
    return expand_settings(site, context)


def portable_config(path, site, run_dir, artifact):
    context = {"code": PROJECT_ROOT, "workspace": site["workspace_root"],
               "run": Path(run_dir).resolve(), "artifact": Path(artifact).resolve(), "hf_home": site["hf_home"]}
    config = expand_settings(load_config(path), context)
    config["dataset"]["path"] = str(resolve_path(config["dataset"]["path"]))
    config["extraction"]["output"] = str(context["artifact"])
    config["extraction"]["plan"] = str(context["artifact"].with_suffix(".plan.json"))
    config["probe"]["output"] = str(context["run"] / "probes")
    return config
