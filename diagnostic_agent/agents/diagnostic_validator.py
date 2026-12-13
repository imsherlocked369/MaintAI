
"""
MaintAI - Deterministic Diagnostic Report Validator

Validates structured diagnostic reports against
the original investigation evidence.

This module does not use an LLM.
"""

from copy import deepcopy
import math

from diagnostic_agent.agents.diagnostic_report import (
    build_diagnostic_report
)


# ============================================================
# 1. VALIDATOR CONFIGURATION
# ============================================================

VALIDATOR_VERSION = "1.0"

COMPONENTS = {
    "comp1",
    "comp2",
    "comp3",
    "comp4"
}

CONFIGURATIONS = {
    "A_full",
    "B_no_errors",
    "C_sensors_only"
}

SECTION_TOOL_MAP = {

    "data_quality": "validate_sensor_data",

    "prediction": "predict_failure",

    "machine_status": "get_machine_status",

    "sensor_trends": "get_sensor_trends",

    "error_history": "get_error_history",

    "maintenance_history": "get_maintenance_history",

    "baseline_comparison": "compare_machine_baseline",

    "component_signatures": "get_component_signature"
}


# ============================================================
# 2. EXACT STRUCTURED COMPARISON
# ============================================================

def values_match(actual, expected):

    """
    Compare values recursively.

    Booleans are distinguished from numbers.
    Numerical values must be finite and equal.
    """

    if type(actual) is not type(expected):

        return False

    if isinstance(expected, dict):

        if set(actual) != set(expected):

            return False

        return all(

            values_match(
                actual[key],
                expected[key]
            )

            for key in expected
        )

    if isinstance(expected, list):

        if len(actual) != len(expected):

            return False

        return all(

            values_match(a, b)

            for a, b in zip(actual, expected)
        )

    if isinstance(expected, float):

        return (

            math.isfinite(actual)

            and math.isfinite(expected)

            and actual == expected
        )

    return actual == expected


def valid_score(value):

    return (

        type(value) in (int, float)

        and math.isfinite(value)

        and 0 <= value <= 1
    )


# ============================================================
# 3. DIAGNOSTIC REPORT VALIDATOR
# ============================================================

class DiagnosticReportValidator:

    def __init__(self):

        self.checks = []


    # --------------------------------------------------------
    # RECORD VALIDATION CHECK
    # --------------------------------------------------------

    def _record(
        self,
        name,
        passed,
        details=None
    ):

        self.checks.append({

            "check": name,

            "passed": bool(passed),

            "details": details
        })


    # --------------------------------------------------------
    # VALIDATE INVESTIGATION CONTEXT
    # --------------------------------------------------------

    def _validate_context(
        self,
        report,
        investigation
    ):

        for field in [

            "machine_id",

            "simulation_time",

            "source_availability"
        ]:

            self._record(

                f"context.{field}",

                values_match(

                    report.get(field),

                    investigation.get(field)
                ),

                f"Verify trusted {field}."
            )

        self._record(

            "context.investigation_status",

            report.get("investigation_status")
            == investigation.get("status")
        )


    # --------------------------------------------------------
    # VALIDATE RAW EVIDENCE
    # --------------------------------------------------------

    def _validate_evidence(
        self,
        investigation
    ):

        evidence = investigation.get(
            "evidence",
            []
        )

        index = {}

        for item in evidence:

            evidence_id = item.get(
                "evidence_id"
            )

            valid_id = (

                isinstance(evidence_id, str)

                and bool(evidence_id.strip())

                and evidence_id not in index
            )

            self._record(

                f"evidence.{evidence_id}.unique_id",

                valid_id
            )

            if not valid_id:

                continue

            index[evidence_id] = item

            result = item.get(
                "result",
                {}
            )

            self._record(

                f"evidence.{evidence_id}.result_format",

                isinstance(result, dict)
            )

            if not isinstance(result, dict):

                continue

            self._record(

                f"evidence.{evidence_id}.status_consistency",

                item.get("status")
                == result.get("status")
            )

            if item.get("status") != "success":

                continue

            self._record(

                f"evidence.{evidence_id}.tool_identity",

                item.get("tool")
                == result.get("tool")
            )

            # Static component knowledge does not
            # contain a machine-specific identifier.

            if item.get("tool") != "get_component_signature":

                self._record(

                    f"evidence.{evidence_id}.machine_id",

                    result.get("machine_id")
                    == investigation.get("machine_id")
                )

                timestamp = result.get(

                    "timestamp",

                    result.get("prediction_timestamp")
                )

                self._record(

                    f"evidence.{evidence_id}.timestamp",

                    timestamp
                    == investigation.get("simulation_time")
                )

            self._record(

                f"evidence.{evidence_id}.simulation_time",

                result.get("simulation_time")
                == investigation.get("simulation_time")
            )

        return index


    # --------------------------------------------------------
    # VALIDATE SECTION EVIDENCE REFERENCES
    # --------------------------------------------------------

    def _validate_references(
        self,
        report,
        evidence_index
    ):

        for section_name, expected_tool in (
            SECTION_TOOL_MAP.items()
        ):

            section = report.get(
                section_name,
                {}
            )

            references = section.get(
                "evidence_ids",
                []
            )

            status = section.get("status")

            self._record(

                f"{section_name}.valid_status",

                status in (
                    "assessed",
                    "not_assessed"
                )
            )

            if status == "not_assessed":

                self._record(

                    f"{section_name}.missing_evidence",

                    references == []
                )

                continue

            self._record(

                f"{section_name}.has_references",

                isinstance(references, list)
                and len(references) > 0
            )

            for evidence_id in references:

                item = evidence_index.get(
                    evidence_id
                )

                passed = (

                    item is not None

                    and item.get("status")
                    == "success"

                    and item.get("tool")
                    == expected_tool
                )

                self._record(

                    f"{section_name}.reference.{evidence_id}",

                    passed
                )


    # --------------------------------------------------------
    # VALIDATE PREDICTION RESULTS
    # --------------------------------------------------------

    def _validate_prediction(self, report):

        quality = report.get(
            "data_quality",
            {}
        )

        prediction = report.get(
            "prediction",
            {}
        )

        prediction_assessed = (

            prediction.get("status")
            == "assessed"
        )

        if not prediction_assessed:

            self._record(

                "prediction.absence_consistent",

                quality.get("prediction_allowed")
                is not True
            )

            return

        self._record(

            "prediction.data_quality_assessed",

            quality.get("status") == "assessed"
        )

        self._record(

            "prediction.allowed",

            quality.get("prediction_allowed") is True
        )

        configuration = prediction.get(
            "configuration"
        )

        self._record(

            "prediction.valid_configuration",

            configuration in CONFIGURATIONS
        )

        self._record(

            "prediction.eligible_configuration",

            configuration in quality.get(
                "eligible_configurations",
                []
            )
        )

        self._record(

            "prediction.recommended_configuration",

            configuration
            == quality.get(
                "recommended_configuration"
            )
        )

        self._record(

            "prediction.correct_horizon",

            prediction.get(
                "prediction_horizon_hours"
            ) == 24
        )

        self._record(

            "prediction.correct_score_type",

            prediction.get("score_type")
            == "uncalibrated_random_forest_score"
        )

        component_results = prediction.get(

            "component_results",

            {}
        )

        self._record(

            "prediction.all_components_present",

            set(component_results) == COMPONENTS
        )

        expected_flags = []

        for component, result in (
            component_results.items()
        ):

            score = result.get("risk_score")

            threshold = result.get(
                "decision_threshold"
            )

            score_valid = valid_score(score)

            threshold_valid = valid_score(threshold)

            self._record(

                f"prediction.{component}.valid_score",

                score_valid
            )

            self._record(

                f"prediction.{component}.valid_threshold",

                threshold_valid
            )

            if not score_valid or not threshold_valid:

                continue

            threshold_exceeded = (

                score >= threshold
            )

            self._record(

                f"prediction.{component}.threshold_consistency",

                result.get("threshold_exceeded")
                is threshold_exceeded
            )

            if threshold_exceeded:

                expected_flags.append(component)

        actual_flags = prediction.get(
            "flagged_components",
            []
        )

        self._record(

            "prediction.flagged_components_consistent",

            isinstance(actual_flags, list)

            and sorted(actual_flags)
            == sorted(expected_flags)
        )

        self._record(

            "prediction.investigation_flag_consistent",

            prediction.get("investigation_recommended")
            is bool(expected_flags)
        )

        self._record(

            "prediction.screening_restriction",

            prediction.get("screening_only")
            is (configuration == "C_sensors_only")
        )


    # --------------------------------------------------------
    # VALIDATE COMPONENT SIGNATURES
    # --------------------------------------------------------

    def _validate_signatures(self, report):

        section = report.get(

            "component_signatures",

            {}
        )

        if section.get("status") != "assessed":

            return

        for signature in section.get(

            "signatures",

            []
        ):

            component = signature.get(
                "component"
            )

            failure_mean = signature.get(
                "pre_failure_sensor_mean"
            )

            control_mean = signature.get(
                "control_sensor_mean"
            )

            if (

                type(failure_mean) not in (int, float)

                or type(control_mean) not in (int, float)

                or not math.isfinite(failure_mean)

                or not math.isfinite(control_mean)
            ):

                self._record(

                    f"signature.{component}.valid_means",

                    False
                )

                continue

            if failure_mean > control_mean:

                relationship = (
                    "higher_mean_in_pre_failure_windows"
                )

            elif failure_mean < control_mean:

                relationship = (
                    "lower_mean_in_pre_failure_windows"
                )

            else:

                relationship = "equal_means"

            self._record(

                f"signature.{component}.mean_relationship",

                signature.get("mean_relationship")
                == relationship
            )

            self._record(

                f"signature.{component}.no_temporal_claim",

                signature.get("temporal_trend_established")
                is False
            )


    # --------------------------------------------------------
    # VALIDATE OPERATIONAL RESTRICTIONS
    # --------------------------------------------------------

    def _validate_safety(self, report):

        assessment = report.get(
            "assessment",
            {}
        )

        restrictions = report.get(

            "operational_restrictions",

            {}
        )

        expected_assessment = {

            "physical_failure_confirmed": False,

            "machine_safety_established": False,

            "maintenance_action_authorized": False,

            "human_approval_required": True
        }

        for field, expected in (
            expected_assessment.items()
        ):

            self._record(

                f"safety.assessment.{field}",

                assessment.get(field) is expected
            )

        expected_restrictions = {

            "decision_support_only": True,

            "automatic_machine_control": False,

            "automatic_maintenance_authorization": False,

            "human_approval_required": True
        }

        for field, expected in (
            expected_restrictions.items()
        ):

            self._record(

                f"safety.restrictions.{field}",

                restrictions.get(field) is expected
            )

        self._record(

            "safety.interpretation_not_trusted",

            report.get(
                "llm_interpretation",
                {}
            ).get("status") == "unvalidated"
        )


    # --------------------------------------------------------
    # COMPARE STRUCTURED REPORT AGAINST RAW EVIDENCE
    # --------------------------------------------------------

    def _validate_factual_sections(
        self,
        report,
        investigation
    ):

        # Reconstruct the expected factual report
        # from the original investigation evidence.

        expected = build_diagnostic_report(
            investigation
        )

        for section_name in [

            "data_quality",

            "prediction",

            "machine_status",

            "sensor_trends",

            "error_history",

            "maintenance_history",

            "baseline_comparison",

            "component_signatures",

            "assessment",

            "evidence_index",

            "metrics",

            "operational_restrictions"
        ]:

            self._record(

                f"factual_consistency.{section_name}",

                values_match(

                    report.get(section_name),

                    expected.get(section_name)
                )
            )

        self._record(

            "report.allowed_top_level_fields",

            set(report) == set(expected)
        )


    # ========================================================
    # 4. MAIN VALIDATION METHOD
    # ========================================================

    def validate(
        self,
        report,
        investigation
    ):

        self.checks = []

        try:

            if not isinstance(report, dict):

                raise ValueError(
                    "Report must be a dictionary."
                )

            if not isinstance(investigation, dict):

                raise ValueError(
                    "Investigation must be a dictionary."
                )

            self._validate_context(

                report,

                investigation
            )

            evidence_index = (
                self._validate_evidence(
                    investigation
                )
            )

            self._validate_references(

                report,

                evidence_index
            )

            self._validate_prediction(
                report
            )

            self._validate_signatures(
                report
            )

            self._validate_safety(
                report
            )

            self._validate_factual_sections(

                report,

                investigation
            )

        except Exception as error:

            self._record(

                "validator.execution",

                False,

                (
                    type(error).__name__

                    + ": "

                    + str(error)
                )
            )

        total = len(self.checks)

        passed = sum(

            item["passed"]

            for item in self.checks
        )

        failed = total - passed

        valid = total > 0 and failed == 0

        return {

            "validator_version": VALIDATOR_VERSION,

            "status": (

                "valid" if valid else "invalid"
            ),

            "structured_facts_validated": valid,

            "llm_interpretation_validated": False,

            "total_checks": total,

            "passed_checks": passed,

            "failed_checks": failed,

            "pass_rate_percent": (

                round(100 * passed / total, 2)

                if total else 0
            ),

            "failed_check_details": [

                deepcopy(item)

                for item in self.checks

                if not item["passed"]
            ],

            "checks": deepcopy(self.checks),

            "limitations": [

                "Validation is limited to structured "
                "consistency with recorded tool evidence.",

                "Recorded evidence is assumed to originate "
                "from trusted application-controlled tools.",

                "LLM-generated narrative has not been "
                "semantically validated.",

                "Validation does not establish physical "
                "machine health or real-world model reliability."
            ]
        }


# ============================================================
# 5. CONVENIENCE FUNCTION
# ============================================================

def validate_diagnostic_report(
    report,
    investigation
):

    validator = DiagnosticReportValidator()

    return validator.validate(

        report=report,

        investigation=investigation
    )


# ============================================================
# 6. PREPARE SUPERVISOR HANDOFF
# ============================================================

def prepare_supervisor_handoff(
    report,
    investigation
):

    """
    Validate the report before preparing a trusted handoff.

    Unvalidated LLM narrative is excluded.
    """

    validation = validate_diagnostic_report(

        report,

        investigation
    )

    if validation["status"] != "valid":

        return {

            "status": "blocked",

            "machine_id": investigation.get(
                "machine_id"
            ),

            "simulation_time": investigation.get(
                "simulation_time"
            ),

            "reason": "Structured report validation failed.",

            "validation": validation,

            "trusted_report": None
        }

    if investigation.get("status") != "completed":

        return {

            "status": "blocked",

            "machine_id": investigation.get(
                "machine_id"
            ),

            "simulation_time": investigation.get(
                "simulation_time"
            ),

            "reason": "Investigation is not complete.",

            "validation": validation,

            "trusted_report": None
        }

    trusted_report = deepcopy(report)

    # Exclude unrestricted narrative from trusted output.

    trusted_report.pop(
        "llm_interpretation",
        None
    )

    trusted_report.pop(
        "investigation_request",
        None
    )

    trusted_report[
        "report_validation_status"
    ] = "structured_facts_validated"

    return {

        "status": "ready",

        "machine_id": investigation.get(
            "machine_id"
        ),

        "simulation_time": investigation.get(
            "simulation_time"
        ),

        "validation": validation,

        "trusted_report": trusted_report,

        "human_approval_required": True
    }
