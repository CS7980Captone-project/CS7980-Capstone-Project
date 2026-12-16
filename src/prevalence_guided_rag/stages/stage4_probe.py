"""Independent CPU evaluation, gated by complete source-aligned acceptance."""
from ..config import resolve_path
from . import stage5_ridge, stage6_ols, stage7_mlp
from .stage3_accept import check_hidden_states
from ..artifacts import validate_artifact
from ..probe_legacy import audit_legacy_parameters
from ..probe_cv import PROTOCOL


def run_probes(config, artifact=None, output=None, alphas=None, audit_legacy_source=False, **training_options):
    estimator = config["probe"].get("estimator", "ridge")
    preflight_layers = config["probe"].get("preflight_layers")
    if estimator not in ("ridge", "ols", "mlp"):
        raise ValueError("Unsupported estimator")
    if estimator in ("ols", "mlp") and (config["probe"].get("alphas") or alphas or config["probe"].get("cv") is not None or audit_legacy_source):
        raise ValueError("OLS rejects alpha grids, CV and Ridge imports")
    protocol = config["probe"].get("protocol", "fixed_holdout_v1")
    if estimator == 'mlp':
        if protocol != stage7_mlp.PROTOCOL:
            raise ValueError('MLP requires explicit mlp_fixed_holdout_v1')
    elif protocol == stage7_mlp.PROTOCOL:
        raise ValueError('MLP protocol requires estimator=mlp')
    if protocol not in ("fixed_holdout_v1", PROTOCOL, stage7_mlp.PROTOCOL):
        raise ValueError(f"Unsupported probe protocol: {protocol}")
    if protocol == PROTOCOL:
        if audit_legacy_source or training_options.get("legacy_audit") is not None:
            raise ValueError("CV cannot import old non-CV candidates")
        training_options["cv"] = config["probe"].get("cv", {})
    elif "cv" in config["probe"]:
        raise ValueError("CV settings require the explicit train_only_kfold_v1 protocol")
    artifact = resolve_path(artifact or config["extraction"]["output"])
    check_hidden_states(artifact, config, require_full=True)
    output = resolve_path(output or config["probe"]["output"])
    if audit_legacy_source:
        if training_options.get("legacy_audit") is not None:
            raise ValueError("Choose source audit or an existing audit, not both")
        manifest = validate_artifact(artifact, require_complete=True)["manifest"]
        training_options["legacy_audit"] = audit_legacy_parameters(config, manifest, str(output) + ".legacy-audit.json")
    training_options['preflight_layers'] = preflight_layers
    if estimator == 'mlp':
        return stage7_mlp.run(artifact, output, config['probe'].get('mlp'), **training_options)
    stage = stage5_ridge if estimator == 'ridge' else stage6_ols
    return stage.run(artifact, output, alphas if alphas is not None else config['probe'].get('alphas'), **training_options)
