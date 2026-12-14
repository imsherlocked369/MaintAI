"""Fail-closed, deterministic projections. Never run an agent or trust raw prose."""

from collections.abc import Mapping
from dataclasses import asdict
from datetime import datetime
import math
import re
from uuid import UUID

from diagnostic_agent.tools.sensor_tools import validate_request
from .state import InvestigationContext, SourceAvailability, ValidationSummary


class ContractError(ValueError):
    """The message is a fixed application code, never a payload/exception value."""


COMPONENTS = ("comp1", "comp2", "comp3", "comp4")
SENSORS = ("volt", "rotate", "pressure", "vibration")
ERRORS = ("error1", "error2", "error3", "error4", "error5")
CONFIGS = ("A_full", "B_no_errors", "C_sensors_only")
SOURCES = ("telemetry", "errors", "maintenance", "metadata")
SECTION_TOOLS = {
    "data_quality": "validate_sensor_data", "prediction": "predict_failure",
    "machine_status": "get_machine_status", "sensor_trends": "get_sensor_trends",
    "error_history": "get_error_history", "maintenance_history": "get_maintenance_history",
    "baseline_comparison": "compare_machine_baseline",
    "component_signatures": "get_component_signature",
}
RESTRICTIONS = {
    "decision_support_only": True, "automatic_machine_control": False,
    "automatic_maintenance_authorization": False, "human_approval_required": True,
}
ASSESSMENT_SAFETY = {
    "physical_failure_confirmed": False, "machine_safety_established": False,
    "maintenance_action_authorized": False, "human_approval_required": True,
}
LIMITATIONS = (
    "Risk scores are uncalibrated model scores, not failure probabilities.",
    "Model flags are not confirmed physical diagnoses or evidence of machine safety.",
    "Physical units and engineering operating limits are not independently verified.",
    "Error identifiers and training associations do not establish physical causation.",
    "Historical replacement intervals are not recommended maintenance intervals.",
    "Validation concerns structured consistency with trusted tool evidence, not LLM prose.",
    "Human review is mandatory; no automatic machine control or maintenance execution.",
)


def require(condition, code="invalid_contract"):
    if not condition:
        raise ContractError(code)


def mapping(value):
    require(isinstance(value, dict))
    return value


def boolean(value):
    require(type(value) is bool)
    return value


def integer(value, minimum=0):
    require(type(value) is int and value >= minimum)
    return value


def number(value):
    require(type(value) in (int, float) and math.isfinite(value))
    return value


def nullable_number(value):
    return None if value is None else number(value)


def choice(value, options):
    require(type(value) is str and value in options)
    return value


def code(value):
    require(type(value) is str and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", value) is not None)
    return value


def uuid_string(value):
    require(type(value) is str, "invalid_uuid")
    try:
        parsed = str(UUID(value))
    except (ValueError, AttributeError):
        raise ContractError("invalid_uuid") from None
    require(parsed == value, "invalid_uuid")
    return parsed


def items(value, convert):
    require(isinstance(value, list))
    return [convert(v) for v in value]


def unique(values):
    require(len(values) == len(set(values)))
    return values


def fields(value, spec):
    """Copy only explicitly named fields, including every nested object."""
    value = mapping(value)
    require(set(spec) <= set(value), "missing_contract_field")
    return {key:convert(value[key]) for key, convert in spec.items()}


def availability(value=None, *, partial=True):
    if value is None:
        require(partial, "missing_source_availability")
        return SourceAvailability()
    require(isinstance(value, Mapping), "invalid_source_availability")
    require(set(value) <= set(SOURCES), "unknown_source")
    require(partial or set(value) == set(SOURCES), "missing_source_availability")
    return SourceAvailability(**{k:boolean(v) for k,v in value.items()})


def normalize_time(machine_id, value):
    integer(machine_id, 1)
    require(isinstance(value, (str, datetime)), "invalid_simulation_time")
    try:
        timestamp, _ = validate_request(machine_id, value, value)
    except Exception:
        raise ContractError("invalid_simulation_time") from None
    return str(timestamp)


def make_context(machine_id, simulation_time, source_availability=None):
    return InvestigationContext(integer(machine_id, 1), normalize_time(machine_id, simulation_time),
                                availability(source_availability))


def _context_match(payload, context, *, sources=True):
    payload = mapping(payload)
    require(integer(payload.get("machine_id"), 1) == context.machine_id, "context_mismatch")
    require(normalize_time(context.machine_id, payload.get("simulation_time")) == context.simulation_time,
            "context_mismatch")
    if sources:
        require(availability(payload.get("source_availability"), partial=False) == context.source_availability,
                "context_mismatch")


def _safety(payload, expected):
    payload = mapping(payload)
    require(all(payload.get(k) is v for k,v in expected.items()), "unsafe_handoff")


def project_diagnostic(result, context, investigation_id, task_id):
    """Accept current ready handoffs; return only bounded, typed factual fields.

    Validation stamps are assertions from trusted application code, not signatures.
    The existing validator must run before this boundary, on its original evidence.
    """
    result = mapping(result)
    require(result.get("agent") == "DiagnosticAgent", "wrong_agent")
    require(result.get("status") == "completed", "diagnostic_not_completed")
    require(result.get("report_validation_status") == "structured_facts_validated", "invalid_validation")
    handoff = mapping(result.get("supervisor_handoff"))
    require(handoff.get("status") == "ready", "handoff_not_ready")
    require(handoff.get("human_approval_required") is True, "unsafe_handoff")
    validation = mapping(handoff.get("validation"))
    require(validation.get("status") == "valid" and validation.get("structured_facts_validated") is True
            and validation.get("llm_interpretation_validated") is False, "invalid_validation")
    total = integer(validation.get("total_checks"), 1)
    require(integer(validation.get("passed_checks")) == total
            and integer(validation.get("failed_checks")) == 0, "invalid_validation")
    require(validation.get("validator_version") == "1.0", "unsupported_version")
    report = mapping(handoff.get("trusted_report"))
    require(report.get("agent") == "DiagnosticAgent", "wrong_agent")
    require(report.get("report_version") == "1.0", "unsupported_version")
    require(report.get("investigation_status") == "completed"
            and report.get("report_validation_status") == "structured_facts_validated", "invalid_validation")
    for payload, sources in ((result, True), (handoff, False), (report, True)):
        _context_match(payload, context, sources=sources)
    _safety(report.get("operational_restrictions"), RESTRICTIONS)
    _safety(report.get("assessment"), ASSESSMENT_SAFETY)

    def evidence_id(value):
        require(type(value) is str and re.fullmatch(r"E[0-9]{3,}", value) is not None)
        return value

    index = {}; seen = set()
    for entry in items(report.get("evidence_index"), mapping):
        eid = evidence_id(entry.get("evidence_id"))
        require(eid not in seen, "duplicate_evidence_id"); seen.add(eid)
        status = choice(entry.get("status"), ("success", "error"))
        if status == "success":
            tool = choice(entry.get("tool"), tuple(SECTION_TOOLS.values()))
            index[eid] = {"tool":tool, "iteration":integer(entry.get("iteration"), 1)}

    def reference(eid, section):
        eid = evidence_id(eid)
        require(eid in index and index[eid]["tool"] == SECTION_TOOLS[section], "invalid_evidence_reference")
        return {"investigation_id":investigation_id, "diagnostic_task_id":task_id, "evidence_id":eid}

    def section(name):
        raw = mapping(report.get(name))
        status = choice(raw.get("status"), ("assessed", "not_assessed"))
        ids = unique(items(raw.get("evidence_ids"), evidence_id))
        require(bool(ids) if status == "assessed" else not ids, "invalid_evidence_reference")
        return raw, {"status":status, "evidence_refs":[reference(e, name) for e in ids]}

    quality, q = section("data_quality")
    require(q["status"] == "assessed", "missing_data_quality")
    configs = unique(items(quality.get("eligible_configurations"), lambda v:choice(v, CONFIGS)))
    require(configs == [c for c in CONFIGS if c in configs], "invalid_configuration_priority")
    recommended = quality.get("recommended_configuration")
    require(recommended == (configs[0] if configs else None))
    q.update(fields(quality, {"data_quality_status":lambda v:choice(v, ("complete","degraded","screening_only","prediction_blocked")),
                             "prediction_allowed":boolean, "screening_only":boolean}))
    expected_quality = dict(zip(CONFIGS, ("complete","degraded","screening_only"))).get(recommended, "prediction_blocked")
    require(q["data_quality_status"] == expected_quality and q["prediction_allowed"] is bool(configs)
            and q["screening_only"] is (recommended == "C_sensors_only"))
    requirements = {"A_full":SOURCES, "B_no_errors":("telemetry","maintenance","metadata"), "C_sensors_only":("telemetry",)}
    available = asdict(context.source_availability)
    require(all(all(available[s] for s in requirements[c]) for c in configs), "ineligible_configuration")
    q.update(eligible_configurations=configs, recommended_configuration=recommended)
    checks = mapping(quality.get("source_checks"))
    require(set(checks) == set(SOURCES))
    q["source_checks"] = {s:fields(checks[s], {"available_in_scenario":boolean, "usable":boolean, "status":code}) for s in SOURCES}
    for s in SOURCES:
        require(q["source_checks"][s]["available_in_scenario"] is available[s])
        require(available[s] or not q["source_checks"][s]["usable"], "ineligible_source")
    require(all(all(q["source_checks"][s]["usable"] for s in requirements[c]) for c in configs),
            "ineligible_configuration")
    q["limitations"] = list(LIMITATIONS)

    prediction, p = section("prediction")
    flags = []
    if p["status"] == "assessed":
        require(q["prediction_allowed"], "prediction_not_allowed")
        require(prediction.get("configuration") == recommended, "ineligible_configuration")
        require(prediction.get("score_type") == "uncalibrated_random_forest_score")
        require(integer(prediction.get("prediction_horizon_hours"), 1) == 24)
        results = mapping(prediction.get("component_results")); require(set(results) == set(COMPONENTS))
        components = {}
        for component, values in results.items():
            entry = fields(values, {"risk_score":number, "decision_threshold":number, "threshold_exceeded":boolean,
                                   "decision":lambda v:choice(v, ("below_threshold","investigation_recommended"))})
            require(0 <= entry["risk_score"] <= 1 and 0 <= entry["decision_threshold"] <= 1)
            flagged = entry["risk_score"] >= entry["decision_threshold"]
            require(entry["threshold_exceeded"] is flagged)
            require(entry["decision"] == ("investigation_recommended" if flagged else "below_threshold"))
            if flagged:flags.append(component)
            components[component] = entry
        actual_flags = unique(items(prediction.get("flagged_components"), lambda v:choice(v, COMPONENTS)))
        require(set(actual_flags) == set(flags))
        require(prediction.get("screening_only") is (recommended == "C_sensors_only"))
        require(prediction.get("investigation_recommended") is bool(flags))
        p.update(configuration=recommended, prediction_horizon_hours=24, score_type="uncalibrated_random_forest_score",
                 component_results=components, flagged_components=sorted(flags), investigation_recommended=bool(flags),
                 screening_only=recommended == "C_sensors_only")
    else:
        require(not q["prediction_allowed"], "missing_prediction")
        p["reason_code"] = "prediction_not_available"
    p["limitations"] = list(LIMITATIONS)

    def historical_time(value):
        if value is None:return None
        normalized = normalize_time(context.machine_id, value)
        require(normalized <= context.simulation_time, "future_observation")
        return normalized

    def named_numbers(value, allowed, convert=number):
        value = mapping(value); require(set(value) <= set(allowed))
        return {k:convert(v) for k,v in value.items()}

    def coverage(value):
        projected = fields(value, {**{k:integer for k in ("expected_observations","available_observations","missing_observations","unexpected_observations")},
                                   "coverage_percentage":number, "complete_window":boolean})
        require(0 <= projected["coverage_percentage"] <= 100)
        return projected

    # Optional successful quality statistics have their own bounded schemas;
    # error/message fields never cross the boundary.
    if "coverage" in checks["telemetry"]:
        q["source_checks"]["telemetry"]["coverage"] = coverage(checks["telemetry"]["coverage"])
    for source, key in (("errors", "recorded_errors"), ("maintenance", "recorded_replacements")):
        if key in checks[source]:
            q["source_checks"][source][key] = integer(checks[source][key])
    if "logging_completeness_verified" in checks["errors"]:
        q["source_checks"]["errors"]["logging_completeness_verified"] = boolean(checks["errors"]["logging_completeness_verified"])

    trend_numbers = ("first_value","current_value","mean","standard_deviation","minimum","maximum","percentage_change",
                     "linear_slope_per_hour","first_half_mean","second_half_mean")
    result_sections = {}
    for name in ("machine_status","sensor_trends","error_history","maintenance_history","baseline_comparison","component_signatures"):
        raw, out = section(name)
        out["limitations"] = list(LIMITATIONS)
        if out["status"] == "not_assessed":
            out["reason_code"] = "not_assessed"; result_sections[name] = out; continue
        if name == "machine_status":
            out.update(fields(raw, {"machine_model":lambda v:choice(v, ("model1","model2","model3","model4")),
                                    "machine_age_years":integer, "sensor_data_complete":boolean,
                                    "current_sensor_readings":lambda v:named_numbers(v, SENSORS)}))
            out["measurement_scale"] = "original_dataset_scale_units_unverified"
        else:
            projected = []
            source_key = "signatures" if name == "component_signatures" else "observations"
            for observation in items(raw.get(source_key), mapping):
                eid = observation.get("evidence_id")
                require(eid in raw["evidence_ids"], "invalid_evidence_reference")
                entry = {"evidence_ref":reference(eid, name)}
                if name == "sensor_trends":
                    entry.update(fields(observation, {"sensor":lambda v:choice(v,SENSORS), "lookback_hours":integer,
                        "coverage_percentage":number,"observation_count":integer,"trend_direction":code,
                        **{k:nullable_number for k in trend_numbers}}))
                elif name == "error_history":
                    entry.update(fields(observation, {"lookback_hours":integer,"error_filter":lambda v:choice(v,('all',)+ERRORS),
                        "total_error_events":integer,"error_counts":lambda v:named_numbers(v,ERRORS,integer),
                        "repeated_error_types":lambda v:unique(items(v,lambda x:choice(x,ERRORS))),
                        "frequency_comparison":lambda v:fields(v,{'earlier_half_count':integer,'recent_half_count':integer,'trend_direction':code})}))
                elif name == "maintenance_history":
                    entry.update(fields(observation, {"lookback_days":integer,"component_filter":lambda v:choice(v,('all',)+COMPONENTS),
                        "total_replacements_in_window":integer,"total_recorded_replacements":integer}))
                    details = mapping(observation.get("component_details")); require(set(details) <= set(COMPONENTS))
                    entry["component_details"] = {k:fields(v, {"replacements_in_window":integer,"latest_replacement_known":boolean,
                        "latest_replacement_timestamp":historical_time,"hours_since_latest_replacement":nullable_number,
                        "days_since_latest_replacement":nullable_number,"mean_recorded_replacement_interval_days":nullable_number}) for k,v in details.items()}
                elif name == "component_signatures":
                    require(observation.get("temporal_trend_established") is False, "unsafe_signature")
                    entry.update(fields(observation, {"component":lambda v:choice(v,COMPONENTS),"associated_sensor":lambda v:choice(v,SENSORS),
                        "matched_failure_control_pairs":integer,"mean_relationship":lambda v:choice(v,('higher_mean_in_pre_failure_windows','lower_mean_in_pre_failure_windows','equal_means','unknown')),
                        "associated_error_ids":lambda v:unique(items(v,lambda x:choice(x,ERRORS))),
                        **{k:number for k in ('pre_failure_sensor_mean','control_sensor_mean','relative_mean_difference_percent','standardized_mean_difference')}}))
                    entry["temporal_trend_established"] = False
                else:
                    comparison = mapping(observation.get("comparison"))
                    _context_match(comparison, context, sources=False)
                    require(comparison.get('status')=='success')
                    entry["comparison"] = fields(comparison, {**{k:historical_time for k in ('baseline_start','baseline_end','recent_start','recent_end')},
                        "baseline_days":integer,"recent_hours":integer,"baseline_coverage":coverage,"recent_coverage":coverage,
                        "sensors_currently_outside_reference":lambda v:unique(items(v,lambda x:choice(x,SENSORS)))})
                    comparisons = mapping(comparison.get('sensor_comparisons')); require(set(comparisons) <= set(SENSORS))
                    numeric = ('historical_mean','historical_standard_deviation','historical_5th_percentile','historical_95th_percentile',
                               'recent_mean','current_value','recent_mean_absolute_change','recent_mean_percentage_change','current_z_score',
                               'recent_mean_standardized_shift','recent_readings_outside_percentage')
                    counts = ('recent_readings_below_reference','recent_readings_above_reference','recent_readings_outside_reference')
                    entry['comparison']['sensor_comparisons'] = {k:fields(v, {"sensor":lambda x:choice(x,SENSORS),
                        "current_reference_position":code,**{n:nullable_number for n in numeric},**{n:integer for n in counts}}) for k,v in comparisons.items()}
                projected.append(entry)
            out[source_key] = projected
        result_sections[name] = out

    expected_outcome = 'prediction_blocked' if not q['prediction_allowed'] else 'screening_only' if p['screening_only'] else 'model_generated_failure_flags' if flags else 'no_model_generated_failure_flags'
    assessment = mapping(report['assessment'])
    require(assessment.get('outcome') == expected_outcome)
    require(assessment.get('flagged_components') == (sorted(flags) if p['status']=='assessed' else None))
    findings = {'report_version':'1.0','data_quality':q,'prediction':p,**result_sections,
                'assessment':{'outcome':expected_outcome,'flagged_components':sorted(flags),**ASSESSMENT_SAFETY,'limitations':list(LIMITATIONS)},
                'operational_restrictions':dict(RESTRICTIONS),'limitations':list(LIMITATIONS),
                'evidence_index':[{'evidence_ref':reference(eid, next(s for s,t in SECTION_TOOLS.items() if t==entry['tool'])),
                                   **entry,'status':'success'} for eid,entry in index.items()]}
    return findings, ValidationSummary('1.0','valid',True,False,total,total,0)


def project_plan(plan, findings, investigation_id, diagnostic_task_id):
    """Provisional Maintenance output: coded proposals only, never approvals."""
    plan = mapping(plan)
    require(set(plan) == {'actions'}, 'invalid_plan_fields')
    known = {e['evidence_ref']['evidence_id'] for e in findings['evidence_index']}
    actions = []
    for action in items(plan['actions'], mapping):
        require(set(action) == {'action_id','component','action','priority','evidence_refs'}, 'invalid_action_fields')
        aid = action['action_id']
        require(type(aid) is str and re.fullmatch(r'A[0-9]{3,}',aid) is not None, 'invalid_action_id')
        refs = []
        for ref in items(action['evidence_refs'], mapping):
            require(set(ref)=={'investigation_id','diagnostic_task_id','evidence_id'}, 'invalid_evidence_reference')
            require(ref['investigation_id']==investigation_id and ref['diagnostic_task_id']==diagnostic_task_id
                    and ref['evidence_id'] in known, 'invalid_evidence_reference')
            refs.append({k:ref[k] for k in ('investigation_id','diagnostic_task_id','evidence_id')})
        require(bool(refs), 'missing_evidence_reference')
        actions.append({'action_id':aid,'component':choice(action['component'],('machine',)+COMPONENTS),
                        'action':choice(action['action'],('inspect','collect_data','review','monitor','repair','replace')),
                        'priority':choice(action['priority'],('low','medium','high')),'evidence_refs':refs})
    require(bool(actions), 'empty_plan')
    unique([a['action_id'] for a in actions])
    return {'actions':actions}
