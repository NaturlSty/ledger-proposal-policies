"""Frozen adaptive-controller semantics for reproducible experiments."""

CONTROLLER_V1_LEGACY = "Controller-V1-legacy"
CONTROLLER_V1_FIXED = "Controller-V1-fixed"
CONTROLLER_V2 = "Controller-V2"

SUCCESS_MECHANISM = "mechanism"
SUCCESS_FINALIZATION = "finalization"

CONTROLLER_SPECS = {
    CONTROLLER_V1_LEGACY: {
        "success_signal": SUCCESS_MECHANISM,
        "double_update": True,
        "persistent_clock": False,
    },
    CONTROLLER_V1_FIXED: {
        "success_signal": SUCCESS_MECHANISM,
        "double_update": False,
        "persistent_clock": True,
    },
    CONTROLLER_V2: {
        "success_signal": SUCCESS_FINALIZATION,
        "double_update": False,
        "persistent_clock": True,
    },
}


def resolve_controller_spec(version=CONTROLLER_V2, success_signal=None):
    if version not in CONTROLLER_SPECS:
        raise ValueError(f"unknown controller version: {version}")
    spec = {"version": version, **CONTROLLER_SPECS[version]}
    requested = success_signal or spec["success_signal"]
    if requested not in (SUCCESS_MECHANISM, SUCCESS_FINALIZATION):
        raise ValueError("controller_success_signal must be 'mechanism' or 'finalization'")
    if requested != spec["success_signal"]:
        raise ValueError(
            f"{version} is frozen to controller_success_signal={spec['success_signal']}"
        )
    return spec
