
"""
MaintAI - Diagnostic Evidence Compressor

Deterministically reduces the size of tool results
supplied to the LLM while preserving original evidence.

Compression does not modify the raw tool output.
"""

from copy import deepcopy
import json


# ============================================================
# 1. CONFIGURATION
# ============================================================

COMPRESSOR_VERSION = "1.0"


COMMON_FIELDS = (
    "status",
    "tool",
    "machine_id",
    "timestamp",
    "prediction_timestamp",
    "simulation_time"
)


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def select_fields(data, fields):

    return {

        field: deepcopy(data[field])

        for field in fields

        if field in data
    }


def compact_json(data):

    return json.dumps(

        data,

        ensure_ascii=False,

        separators=(",", ":"),

        allow_nan=False,

        default=str
    )


def build_common_result(result):

    return select_fields(
        result,
        COMMON_FIELDS
    )


def preserve_limitations(compact, original):

    if "limitations" in original:

        compact["limitations"] = deepcopy(
            original["limitations"]
        )

    return compact


# ============================================================
# 3. COMPRESS DATA QUALITY RESULTS
# ============================================================

def compress_data_quality(result):

    compact = build_common_result(result)

    compact.update(

        select_fields(

            result,

            (

                "data_quality_status",

                "prediction_allowed",

                "eligible_configurations",

                "recommended_configuration",

                "screening_only",

                "simulated_unavailable_sources"
            )
        )
    )

    source_checks = {}

    for source, details in result.get(
        "source_checks",
        {}
    ).items():

        source_checks[source] = select_fields(

            details,

            (

                "available_in_scenario",

                "usable",

                "status",

                "recorded_errors",

                "recorded_replacements",

                "logging_completeness_verified",

                "coverage",

                "reason",

                "message",

                "error"
            )
        )

    compact["source_checks"] = source_checks

    configuration_checks = {}

    for configuration, details in result.get(
        "configuration_checks",
        {}
    ).items():

        configuration_checks[configuration] = (
            select_fields(

                details,

                (

                    "eligible",

                    "missing_or_unusable_sources",

                    "feature_row_valid",

                    "feature_count",

                    "reason",

                    "error"
                )
            )
        )

    compact["configuration_checks"] = (
        configuration_checks
    )

    return preserve_limitations(
        compact,
        result
    )


# ============================================================
# 4. COMPRESS FAILURE PREDICTIONS
# ============================================================

def compress_prediction(result):

    compact = build_common_result(result)

    compact.update(

        select_fields(

            result,

            (

                "prediction_horizon_hours",

                "configuration",

                "configuration_description",

                "input_feature_count",

                "component_results",

                "flagged_components",

                "investigation_recommended",

                "screening_only",

                "score_type"
            )
        )
    )

    # component_results already contains the
    # individual scores and decision thresholds.
    #
    # Preserve the separate score dictionary if
    # it is not an exact duplicate.

    component_results = result.get(
        "component_results",
        []
    )

    extracted_scores = {

        item["component"]: item["risk_score"]

        for item in component_results

        if (

            "component" in item

            and "risk_score" in item
        )
    }

    original_scores = result.get(
        "component_risk_scores"
    )

    if (

        original_scores is not None

        and original_scores != extracted_scores
    ):

        compact["component_risk_scores"] = (
            deepcopy(original_scores)
        )

        compact["compression_warning"] = (
            "Prediction score representations differ. "
            "Both representations have been retained."
        )

    return preserve_limitations(
        compact,
        result
    )


# ============================================================
# 5. COMPRESS CURRENT MACHINE STATUS
# ============================================================

def compress_machine_status(result):

    compact = build_common_result(result)

    compact.update(

        select_fields(

            result,

            (

                "machine_model",

                "machine_age_years",

                "current_sensor_readings",

                "available_sensors",

                "sensor_data_complete"
            )
        )
    )

    return preserve_limitations(
        compact,
        result
    )


# ============================================================
# 6. COMPRESS SENSOR TREND ANALYSIS
# ============================================================

def compress_sensor_trends(result):

    compact = build_common_result(result)

    compact.update(

        select_fields(

            result,

            (

                "window_start",

                "window_end",

                "lookback_hours",

                "expected_observations",

                "available_observations",

                "missing_observations",

                "data_coverage_percentage",

                "complete_window",

                "current_reading_available",

                "sensor_statistics"
            )
        )
    )

    sampled_observations = result.get(
        "sampled_observations",
        []
    )

    if sampled_observations:

        compact["sampled_observations_omitted"] = (
            len(sampled_observations)
        )

        compact["compression_note"] = (

            "Sampled observations are retained in "
            "raw evidence. Conclusions should be "
            "based on the supplied sensor statistics."
        )

    return preserve_limitations(
        compact,
        result
    )


# ============================================================
# 7. COMPRESS ERROR HISTORY
# ============================================================

def compress_error_history(result):

    compact = build_common_result(result)

    compact.update(

        select_fields(

            result,

            (

                "window_start_exclusive",

                "window_end_inclusive",

                "lookback_hours",

                "error_filter",

                "total_error_events",

                "error_counts",

                "error_details",

                "repeated_error_types",

                "frequency_comparison",

                "recent_events",

                "returned_event_count",

                "events_truncated"
            )
        )
    )

    return preserve_limitations(
        compact,
        result
    )


# ============================================================
# 8. COMPRESS MAINTENANCE HISTORY
# ============================================================

def compress_maintenance_history(result):

    compact = build_common_result(result)

    compact.update(

        select_fields(

            result,

            (

                "window_start_exclusive",

                "window_end_inclusive",

                "lookback_days",

                "component_filter",

                "total_replacements_in_window",

                "total_recorded_replacements",

                "replacement_counts",

                "component_details",

                "recent_events",

                "returned_event_count",

                "events_truncated"
            )
        )
    )

    return preserve_limitations(
        compact,
        result
    )


# ============================================================
# 9. COMPRESS BASELINE COMPARISON
# ============================================================

def compress_baseline_comparison(result):

    compact = build_common_result(result)

    compact.update(

        select_fields(

            result,

            (

                "baseline_start",

                "baseline_end",

                "recent_start",

                "recent_end",

                "baseline_days",

                "recent_hours",

                "baseline_coverage",

                "recent_coverage",

                "reference_method",

                "sensor_comparisons",

                "sensors_currently_outside_reference"
            )
        )
    )

    return preserve_limitations(
        compact,
        result
    )


# ============================================================
# 10. COMPRESS COMPONENT KNOWLEDGE
# ============================================================

def compress_component_signatures(result):

    compact = build_common_result(result)

    compact.update(

        select_fields(

            result,

            (

                "component_filter",

                "component_signatures"
            )
        )
    )

    knowledge_source = result.get(
        "knowledge_source",
        {}
    )

    compact["knowledge_source"] = select_fields(

        knowledge_source,

        (

            "dataset",

            "analysis",

            "knowledge_representation",

            "training_end_exclusive",

            "sensor_analysis_window_hours",

            "error_analysis_window_hours",

            "total_matched_pairs",

            "validation_data_used",

            "test_data_used"
        )
    )

    return preserve_limitations(
        compact,
        result
    )


# ============================================================
# 11. TOOL-SPECIFIC COMPRESSION REGISTRY
# ============================================================

COMPRESSORS = {

    "validate_sensor_data":
        compress_data_quality,

    "predict_failure":
        compress_prediction,

    "get_machine_status":
        compress_machine_status,

    "get_sensor_trends":
        compress_sensor_trends,

    "get_error_history":
        compress_error_history,

    "get_maintenance_history":
        compress_maintenance_history,

    "compare_machine_baseline":
        compress_baseline_comparison,

    "get_component_signature":
        compress_component_signatures
}


# ============================================================
# 12. MAIN COMPRESSION FUNCTION
# ============================================================

def compress_tool_result(tool_name, result):

    if not isinstance(result, dict):

        raise ValueError(
            "Tool result must be a dictionary."
        )

    # Preserve errors completely so that the LLM
    # can understand and recover from tool failures.

    if result.get("status") != "success":

        return deepcopy(result)

    # Do not compress results whose identity
    # differs from the requested tool.

    if result.get("tool") != tool_name:

        return deepcopy(result)

    compressor = COMPRESSORS.get(tool_name)

    # Unknown tools remain unchanged.

    if compressor is None:

        return deepcopy(result)

    compact = compressor(result)

    # If compression makes the result larger,
    # return an unchanged copy.

    if len(compact_json(compact)) >= len(
        compact_json(result)
    ):

        return deepcopy(result)

    return compact


# ============================================================
# 13. BUILD COMPACT LLM EVIDENCE PAYLOAD
# ============================================================

def build_compact_evidence_payload(evidence):

    if not isinstance(evidence, dict):

        raise ValueError(
            "Evidence must be a dictionary."
        )

    evidence_id = evidence.get(
        "evidence_id"
    )

    tool_name = evidence.get(
        "tool"
    )

    if not isinstance(evidence_id, str):

        raise ValueError(
            "Missing evidence identifier."
        )

    if not isinstance(tool_name, str):

        raise ValueError(
            "Missing tool identifier."
        )

    result = evidence.get("result")

    compressed_result = compress_tool_result(

        tool_name,

        result
    )

    return {

        "evidence_id": evidence_id,

        "tool_result": compressed_result
    }


# ============================================================
# 14. COMPRESSION METRICS
# ============================================================

def measure_evidence_compression(evidence):

    original_payload = {

        "evidence_id": evidence["evidence_id"],

        "tool_result": evidence["result"]
    }

    compressed_payload = (
        build_compact_evidence_payload(
            evidence
        )
    )

    original_text = compact_json(
        original_payload
    )

    compressed_text = compact_json(
        compressed_payload
    )

    original_bytes = len(
        original_text.encode("utf-8")
    )

    compressed_bytes = len(
        compressed_text.encode("utf-8")
    )

    bytes_saved = (
        original_bytes - compressed_bytes
    )

    reduction_percent = (

        100 * bytes_saved / original_bytes

        if original_bytes else 0
    )

    return {

        "compressor_version":
            COMPRESSOR_VERSION,

        "evidence_id":
            evidence["evidence_id"],

        "tool":
            evidence["tool"],

        "original_bytes":
            original_bytes,

        "compressed_bytes":
            compressed_bytes,

        "bytes_saved":
            bytes_saved,

        "reduction_percent":
            round(reduction_percent, 2),

        "metric_note": (

            "Serialized UTF-8 byte reduction is "
            "a payload-size metric, not measured "
            "LLM token reduction."
        )
    }


# ============================================================
# 15. MEASURE COMPLETE INVESTIGATION
# ============================================================

def measure_investigation_compression(
    investigation
):

    evidence = investigation.get(
        "evidence",
        []
    )

    measurements = [

        measure_evidence_compression(item)

        for item in evidence
    ]

    original_bytes = sum(

        item["original_bytes"]

        for item in measurements
    )

    compressed_bytes = sum(

        item["compressed_bytes"]

        for item in measurements
    )

    bytes_saved = (
        original_bytes - compressed_bytes
    )

    reduction = (

        100 * bytes_saved / original_bytes

        if original_bytes else 0
    )

    return {

        "compressor_version":
            COMPRESSOR_VERSION,

        "machine_id":
            investigation.get("machine_id"),

        "simulation_time":
            investigation.get("simulation_time"),

        "evidence_count":
            len(evidence),

        "original_bytes":
            original_bytes,

        "compressed_bytes":
            compressed_bytes,

        "bytes_saved":
            bytes_saved,

        "overall_reduction_percent":
            round(reduction, 2),

        "individual_measurements":
            measurements,

        "metric_note": (

            "These measurements represent "
            "serialized evidence size only. "
            "Actual API token consumption must "
            "be measured in live investigations."
        )
    }
