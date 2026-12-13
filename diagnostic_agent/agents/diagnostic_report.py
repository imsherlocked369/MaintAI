
"""
MaintAI - Structured Diagnostic Report Builder

Constructs machine-readable diagnostic reports directly
from recorded tool evidence.

LLM-generated interpretations remain separate from
deterministically extracted factual information.
"""

from copy import deepcopy


# ============================================================
# 1. REPORT CONFIGURATION
# ============================================================

REPORT_VERSION = "1.0"

COMPONENTS = (
    "comp1",
    "comp2",
    "comp3",
    "comp4"
)

SENSORS = (
    "volt",
    "rotate",
    "pressure",
    "vibration"
)


# ============================================================
# 2. SUCCESSFUL EVIDENCE RETRIEVAL
# ============================================================

def get_successful_evidence(investigation):

    evidence = investigation.get("evidence", [])

    return [

        item

        for item in evidence

        if (
            item.get("status") == "success"
            and isinstance(item.get("result"), dict)
            and item["result"].get("status") == "success"
        )
    ]


def get_tool_evidence(evidence, tool_name):

    return [

        item

        for item in evidence

        if item.get("tool") == tool_name
    ]


def get_latest_tool_evidence(evidence, tool_name):

    matching = get_tool_evidence(
        evidence,
        tool_name
    )

    return matching[-1] if matching else None


# ============================================================
# 3. MISSING EVIDENCE RESPONSE
# ============================================================

def unavailable_section(reason):

    return {

        "status": "not_assessed",

        "evidence_ids": [],

        "reason": reason
    }


# ============================================================
# 4. BUILD DATA QUALITY SECTION
# ============================================================

def build_data_quality(evidence):

    item = get_latest_tool_evidence(

        evidence,

        "validate_sensor_data"
    )

    if item is None:

        return unavailable_section(
            "No successful data quality assessment."
        )

    result = item["result"]

    return {

        "status": "assessed",

        "evidence_ids": [
            item["evidence_id"]
        ],

        "data_quality_status": result.get(
            "data_quality_status"
        ),

        "prediction_allowed": result.get(
            "prediction_allowed"
        ),

        "source_checks": deepcopy(
            result.get("source_checks", {})
        ),

        "eligible_configurations": deepcopy(
            result.get("eligible_configurations", [])
        ),

        "recommended_configuration": result.get(
            "recommended_configuration"
        ),

        "screening_only": result.get(
            "screening_only"
        ),

        "limitations": deepcopy(
            result.get("limitations", [])
        )
    }


# ============================================================
# 5. BUILD PREDICTION SECTION
# ============================================================

def build_prediction_results(evidence):

    item = get_latest_tool_evidence(

        evidence,

        "predict_failure"
    )

    if item is None:

        return unavailable_section(
            "No successful failure prediction."
        )

    result = item["result"]

    component_results = {}

    for component_result in result.get(
        "component_results",
        []
    ):

        component = component_result.get(
            "component"
        )

        if component not in COMPONENTS:
            continue

        component_results[component] = {

            "risk_score": component_result.get(
                "risk_score"
            ),

            "decision_threshold": component_result.get(
                "decision_threshold"
            ),

            "threshold_exceeded": component_result.get(
                "threshold_exceeded"
            ),

            "decision": component_result.get(
                "decision"
            )
        }

    return {

        "status": "assessed",

        "evidence_ids": [
            item["evidence_id"]
        ],

        "configuration": result.get(
            "configuration"
        ),

        "prediction_horizon_hours": result.get(
            "prediction_horizon_hours"
        ),

        "score_type": result.get(
            "score_type"
        ),

        "component_results": component_results,

        "flagged_components": deepcopy(
            result.get("flagged_components", [])
        ),

        "investigation_recommended": result.get(
            "investigation_recommended"
        ),

        "screening_only": result.get(
            "screening_only"
        ),

        "limitations": deepcopy(
            result.get("limitations", [])
        )
    }


# ============================================================
# 6. BUILD MACHINE STATUS SECTION
# ============================================================

def build_machine_status(evidence):

    item = get_latest_tool_evidence(

        evidence,

        "get_machine_status"
    )

    if item is None:

        return unavailable_section(
            "Machine status was not retrieved."
        )

    result = item["result"]

    return {

        "status": "assessed",

        "evidence_ids": [
            item["evidence_id"]
        ],

        "machine_model": result.get(
            "machine_model"
        ),

        "machine_age_years": result.get(
            "machine_age_years"
        ),

        "current_sensor_readings": deepcopy(
            result.get("current_sensor_readings", {})
        ),

        "sensor_data_complete": result.get(
            "sensor_data_complete"
        ),

        "measurement_scale": (
            "Original dataset measurement scale. "
            "Physical units are not independently verified."
        ),

        "limitations": deepcopy(
            result.get("limitations", [])
        )
    }


# ============================================================
# 7. BUILD SENSOR TREND SECTION
# ============================================================

def build_sensor_trends(evidence):

    matching = get_tool_evidence(

        evidence,

        "get_sensor_trends"
    )

    if not matching:

        return unavailable_section(
            "No sensor trend analysis was performed."
        )

    observations = []

    for item in matching:

        result = item["result"]

        for sensor, statistics in result.get(
            "sensor_statistics",
            {}
        ).items():

            if sensor not in SENSORS:
                continue

            observations.append({

                "evidence_id": item["evidence_id"],

                "sensor": sensor,

                "lookback_hours": result.get(
                    "lookback_hours"
                ),

                "coverage_percentage": result.get(
                    "data_coverage_percentage"
                ),

                "observation_count": statistics.get(
                    "observation_count"
                ),

                "first_value": statistics.get(
                    "first_value"
                ),

                "current_value": statistics.get(
                    "current_value"
                ),

                "mean": statistics.get("mean"),

                "standard_deviation": statistics.get(
                    "standard_deviation"
                ),

                "minimum": statistics.get("minimum"),

                "maximum": statistics.get("maximum"),

                "percentage_change": statistics.get(
                    "percentage_change"
                ),

                "linear_slope_per_hour": statistics.get(
                    "linear_slope_per_hour"
                ),

                "trend_direction": statistics.get(
                    "trend_direction"
                ),

                "first_half_mean": statistics.get(
                    "first_half_mean"
                ),

                "second_half_mean": statistics.get(
                    "second_half_mean"
                ),

                "limitations": deepcopy(
                    result.get("limitations", [])
                )
            })

    return {

        "status": "assessed",

        "evidence_ids": [

            item["evidence_id"]

            for item in matching
        ],

        "observations": observations,

        "interpretation_note": (
            "Trend directions and percentage changes "
            "are descriptive. They do not establish "
            "abnormal machine condition or failure."
        )
    }


# ============================================================
# 8. BUILD ERROR HISTORY SECTION
# ============================================================

def build_error_history(evidence):

    matching = get_tool_evidence(

        evidence,

        "get_error_history"
    )

    if not matching:

        return unavailable_section(
            "Error history was unavailable or not retrieved."
        )

    observations = []

    for item in matching:

        result = item["result"]

        observations.append({

            "evidence_id": item["evidence_id"],

            "lookback_hours": result.get(
                "lookback_hours"
            ),

            "error_filter": result.get(
                "error_filter"
            ),

            "total_error_events": result.get(
                "total_error_events"
            ),

            "error_counts": deepcopy(
                result.get("error_counts", {})
            ),

            "repeated_error_types": deepcopy(
                result.get("repeated_error_types", [])
            ),

            "frequency_comparison": deepcopy(
                result.get("frequency_comparison", {})
            ),

            "limitations": deepcopy(
                result.get("limitations", [])
            )
        })

    return {

        "status": "assessed",

        "evidence_ids": [

            item["evidence_id"]

            for item in matching
        ],

        "observations": observations,

        "interpretation_note": (
            "Zero recorded errors does not prove that "
            "no errors occurred. Error identifiers "
            "have no verified physical definitions."
        )
    }


# ============================================================
# 9. BUILD MAINTENANCE HISTORY SECTION
# ============================================================

def build_maintenance_history(evidence):

    matching = get_tool_evidence(

        evidence,

        "get_maintenance_history"
    )

    if not matching:

        return unavailable_section(
            "Maintenance history was unavailable "
            "or not retrieved."
        )

    observations = []

    for item in matching:

        result = item["result"]

        component_details = {}

        for component, details in result.get(
            "component_details",
            {}
        ).items():

            if component not in COMPONENTS:
                continue

            component_details[component] = {

                "replacements_in_window": details.get(
                    "replacements_in_window"
                ),

                "latest_replacement_known": details.get(
                    "latest_replacement_known"
                ),

                "latest_replacement_timestamp": details.get(
                    "latest_replacement_timestamp"
                ),

                "hours_since_latest_replacement": details.get(
                    "hours_since_latest_replacement"
                ),

                "days_since_latest_replacement": details.get(
                    "days_since_latest_replacement"
                ),

                "mean_recorded_replacement_interval_days":
                    details.get(
                        "mean_recorded_replacement_interval_days"
                    )
            }

        observations.append({

            "evidence_id": item["evidence_id"],

            "lookback_days": result.get(
                "lookback_days"
            ),

            "component_filter": result.get(
                "component_filter"
            ),

            "total_replacements_in_window": result.get(
                "total_replacements_in_window"
            ),

            "total_recorded_replacements": result.get(
                "total_recorded_replacements"
            ),

            "component_details": component_details,

            "limitations": deepcopy(
                result.get("limitations", [])
            )
        })

    return {

        "status": "assessed",

        "evidence_ids": [

            item["evidence_id"]

            for item in matching
        ],

        "observations": observations,

        "interpretation_note": (
            "Maintenance records do not independently "
            "establish component health or reduced risk. "
            "Historical replacement intervals are not "
            "recommended maintenance intervals."
        )
    }


# ============================================================
# 10. BUILD BASELINE COMPARISON SECTION
# ============================================================

def build_baseline_comparison(evidence):

    matching = get_tool_evidence(

        evidence,

        "compare_machine_baseline"
    )

    if not matching:

        return unavailable_section(
            "No historical baseline comparison was performed."
        )

    observations = []

    for item in matching:

        observations.append({

            "evidence_id": item["evidence_id"],

            "comparison": deepcopy(
                item["result"]
            )
        })

    return {

        "status": "assessed",

        "evidence_ids": [

            item["evidence_id"]

            for item in matching
        ],

        "observations": observations,

        "interpretation_note": (
            "Historical baseline ranges are descriptive "
            "statistics, not certified operating limits."
        )
    }


# ============================================================
# 11. BUILD COMPONENT SIGNATURE SECTION
# ============================================================

def build_component_signatures(evidence):

    matching = get_tool_evidence(

        evidence,

        "get_component_signature"
    )

    if not matching:

        return unavailable_section(
            "Component signatures were not retrieved."
        )

    signatures = []

    for item in matching:

        result = item["result"]

        for component, details in result.get(
            "component_signatures",
            {}
        ).items():

            if component not in COMPONENTS:
                continue

            failure_mean = details.get(
                "pre_failure_sensor_mean"
            )

            control_mean = details.get(
                "control_sensor_mean"
            )

            # Correct the interpretation of the original
            # knowledge tool's directional terminology.

            mean_relationship = "unknown"

            if (
                isinstance(failure_mean, (int, float))
                and isinstance(control_mean, (int, float))
            ):

                if failure_mean > control_mean:

                    mean_relationship = (
                        "higher_mean_in_pre_failure_windows"
                    )

                elif failure_mean < control_mean:

                    mean_relationship = (
                        "lower_mean_in_pre_failure_windows"
                    )

                else:

                    mean_relationship = "equal_means"

            signatures.append({

                "evidence_id": item["evidence_id"],

                "component": component,

                "associated_sensor": details.get(
                    "associated_sensor"
                ),

                "matched_failure_control_pairs": details.get(
                    "matched_failure_control_pairs"
                ),

                "pre_failure_sensor_mean": failure_mean,

                "control_sensor_mean": control_mean,

                "mean_relationship": mean_relationship,

                "relative_mean_difference_percent":
                    details.get(
                        "relative_mean_difference_percent"
                    ),

                "standardized_mean_difference": details.get(
                    "standardized_mean_difference"
                ),

                "associated_error_ids": deepcopy(
                    details.get("associated_error_ids", [])
                ),

                "temporal_trend_established": False,

                "limitations": deepcopy(
                    result.get("limitations", [])
                )
            })

    return {

        "status": "assessed",

        "evidence_ids": [

            item["evidence_id"]

            for item in matching
        ],

        "signatures": signatures,

        "interpretation_note": (
            "These signatures describe differences "
            "between historical group means. They "
            "do not establish increasing or decreasing "
            "temporal trajectories or physical causation."
        )
    }


# ============================================================
# 12. BUILD DETERMINISTIC ASSESSMENT
# ============================================================

def build_assessment(
    investigation,
    data_quality,
    prediction
):

    if investigation.get("status") == "error":

        outcome = "investigation_interrupted"

    elif data_quality["status"] != "assessed":

        outcome = "insufficient_data_quality_evidence"

    elif data_quality.get("prediction_allowed") is False:

        outcome = "prediction_blocked"

    elif prediction["status"] != "assessed":

        outcome = "prediction_not_completed"

    elif prediction.get("screening_only") is True:

        outcome = "screening_only"

    elif prediction.get("flagged_components"):

        outcome = "model_generated_failure_flags"

    else:

        outcome = "no_model_generated_failure_flags"

    return {

        "outcome": outcome,

        "flagged_components": deepcopy(
            prediction.get("flagged_components")
        ),

        "physical_failure_confirmed": False,

        "machine_safety_established": False,

        "maintenance_action_authorized": False,

        "human_approval_required": True,

        "limitations": [

            "Model predictions are not confirmed diagnoses.",

            "Risk scores are not calibrated probabilities.",

            "No model-generated flag does not establish "
            "that the machine is healthy.",

            "Models were developed using a synthetic dataset.",

            "Operational decisions require authorized "
            "human review."
        ]
    }


# ============================================================
# 13. BUILD EVIDENCE INDEX
# ============================================================

def build_evidence_index(investigation):

    index = []

    for item in investigation.get("evidence", []):

        index.append({

            "evidence_id": item.get("evidence_id"),

            "tool": item.get("tool"),

            "iteration": item.get("iteration"),

            "arguments": deepcopy(
                item.get("arguments")
            ),

            "status": item.get("status")
        })

    return index


# ============================================================
# 14. BUILD COMPLETE STRUCTURED REPORT
# ============================================================

def build_diagnostic_report(investigation):

    if not isinstance(investigation, dict):

        raise ValueError(
            "Investigation must be a dictionary."
        )

    evidence = get_successful_evidence(
        investigation
    )

    data_quality = build_data_quality(
        evidence
    )

    prediction = build_prediction_results(
        evidence
    )

    report = {

        "report_version": REPORT_VERSION,

        "agent": "DiagnosticAgent",

        "investigation_status": investigation.get(
            "status"
        ),

        "report_validation_status": "not_validated",

        "machine_id": investigation.get(
            "machine_id"
        ),

        "simulation_time": investigation.get(
            "simulation_time"
        ),

        "investigation_request": investigation.get(
            "investigation_request"
        ),

        "source_availability": deepcopy(
            investigation.get("source_availability", {})
        ),

        "data_quality": data_quality,

        "prediction": prediction,

        "machine_status": build_machine_status(
            evidence
        ),

        "sensor_trends": build_sensor_trends(
            evidence
        ),

        "error_history": build_error_history(
            evidence
        ),

        "maintenance_history": build_maintenance_history(
            evidence
        ),

        "baseline_comparison": build_baseline_comparison(
            evidence
        ),

        "component_signatures": build_component_signatures(
            evidence
        ),

        "assessment": build_assessment(

            investigation,

            data_quality,

            prediction
        ),

        "llm_interpretation": {

            "status": "unvalidated",

            "text": investigation.get(
                "diagnostic_report"
            ),

            "warning": (
                "LLM-generated interpretation may contain "
                "unsupported conclusions. Do not treat it "
                "as validated factual evidence."
            )
        },

        "evidence_index": build_evidence_index(
            investigation
        ),

        "metrics": deepcopy(
            investigation.get("metrics", {})
        ),

        "operational_restrictions": {

            "decision_support_only": True,

            "automatic_machine_control": False,

            "automatic_maintenance_authorization": False,

            "human_approval_required": True
        }
    }

    return report
