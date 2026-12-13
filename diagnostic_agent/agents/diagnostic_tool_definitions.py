
"""
MaintAI Diagnostic Agent

Tool definitions for the Chat Completions API.

Tool parameter schemas are generated from the
approved ToolGateway registry.
"""

from diagnostic_agent.tools.tool_gateway import TOOL_REGISTRY


# ============================================================
# 1. TOOL DESCRIPTIONS
# ============================================================

TOOL_DESCRIPTIONS = {

    "validate_sensor_data": (
        "Assess data availability and quality for the "
        "assigned machine. Identify usable data sources, "
        "eligible prediction configurations, and the "
        "recommended configuration. Use this before "
        "requesting failure predictions."
    ),

    "predict_failure": (
        "Retrieve component-level machine learning risk "
        "scores for the next 24 hours. Returns model-specific "
        "decision thresholds and flagged components. "
        "Scores are uncalibrated model outputs, not verified "
        "failure probabilities. Use only a configuration "
        "permitted by data quality validation."
    ),

    "get_machine_status": (
        "Retrieve the assigned machine's current sensor "
        "readings, model identifier, and recorded age. "
        "Current readings alone cannot establish machine "
        "health. Requires telemetry and metadata."
    ),

    "get_sensor_trends": (
        "Analyze historical sensor measurements over a "
        "selected lookback period. Returns statistical "
        "summaries, temporal changes, and trend information. "
        "Use to investigate abnormal sensor behaviour. "
        "Requires telemetry and metadata."
    ),

    "get_error_history": (
        "Retrieve historical categorical error records "
        "for the assigned machine. Identify repeated error "
        "events and frequency changes. Error identifiers "
        "do not establish physical meanings or severity. "
        "Requires error records and metadata."
    ),

    "get_maintenance_history": (
        "Retrieve recorded component replacements and "
        "maintenance history. Examine replacement frequency "
        "and time since the last recorded replacement. "
        "Does not estimate remaining useful life. "
        "Requires maintenance records and metadata."
    ),

    "compare_machine_baseline": (
        "Compare recent sensor measurements against the "
        "assigned machine's historical baseline. Identify "
        "statistical deviations and unusual observations. "
        "Historical baseline ranges are descriptive, "
        "not engineering safety limits. "
        "Requires telemetry."
    ),

    "get_component_signature": (
        "Retrieve component failure associations derived "
        "from the training dataset. Identify relevant "
        "sensors and categorical errors for investigation. "
        "These associations do not establish physical "
        "causation or universal failure mechanisms."
    )
}


# ============================================================
# 2. ARGUMENT DESCRIPTIONS
# ============================================================

ARGUMENT_DESCRIPTIONS = {

    "configuration": (
        "Prediction configuration. A_full uses all required "
        "sources. B_no_errors excludes error features. "
        "C_sensors_only is restricted to preliminary screening."
    ),

    "lookback_hours": (
        "Number of historical hours to examine, ending "
        "at the trusted simulation timestamp."
    ),

    "lookback_days": (
        "Number of historical days to examine."
    ),

    "sensor": (
        "Sensor to investigate. Select all for a "
        "combined sensor analysis."
    ),

    "error_type": (
        "Categorical error identifier to investigate. "
        "Select all to retrieve all error categories."
    ),

    "component": (
        "Component identifier to investigate. "
        "Select all to investigate all components."
    ),

    "baseline_days": (
        "Number of historical days used to establish "
        "the machine-specific baseline."
    ),

    "recent_hours": (
        "Number of recent hours compared with the "
        "historical baseline."
    )
}


# ============================================================
# 3. GENERATE ARGUMENT SCHEMA
# ============================================================

def build_argument_schema(argument_name, rules):

    argument_type = rules["type"]

    schema = {
        "type": argument_type,
        "description": ARGUMENT_DESCRIPTIONS.get(
            argument_name,
            argument_name
        )
    }

    if argument_type == "integer":

        schema["minimum"] = rules["minimum"]
        schema["maximum"] = rules["maximum"]

    elif argument_type == "string":

        schema["enum"] = list(rules["choices"])

    else:

        raise ValueError(
            f"Unsupported argument type: {argument_type}"
        )

    schema["default"] = rules["default"]

    return schema


# ============================================================
# 4. GENERATE INDIVIDUAL TOOL DEFINITION
# ============================================================

def build_tool_definition(tool_name, specification):

    if tool_name not in TOOL_DESCRIPTIONS:

        raise ValueError(
            f"Missing description for tool: {tool_name}"
        )

    properties = {}

    for argument_name, rules in (
        specification["arguments"].items()
    ):

        properties[argument_name] = (
            build_argument_schema(
                argument_name,
                rules
            )
        )

    return {

        "type": "function",

        "function": {

            "name": tool_name,

            "description": TOOL_DESCRIPTIONS[
                tool_name
            ],

            "parameters": {

                "type": "object",

                "properties": properties,

                "required": [],

                "additionalProperties": False
            }
        }
    }


# ============================================================
# 5. RETURN ALL APPROVED TOOL DEFINITIONS
# ============================================================

def get_diagnostic_tool_definitions():

    definitions = []

    for tool_name, specification in (
        TOOL_REGISTRY.items()
    ):

        definition = build_tool_definition(
            tool_name,
            specification
        )

        definitions.append(definition)

    return definitions
