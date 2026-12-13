
from copy import deepcopy
from pathlib import Path
import json
import time

import pandas as pd

from diagnostic_agent.tools.prediction_tool import predict_failure

from diagnostic_agent.tools.sensor_tools import (
    get_machine_status,
    get_sensor_trends,
    validate_request
)

from diagnostic_agent.tools.history_tools import (
    get_error_history,
    get_maintenance_history
)

from diagnostic_agent.tools.validation_tools import (
    validate_sensor_data,
    compare_machine_baseline
)

from diagnostic_agent.tools.knowledge_tools import get_component_signature


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SPLIT_FILE = (
    PROJECT_ROOT
    / "results"
    / "failure_analysis"
    / "temporal_split.json"
)

SENSORS = (
    "all",
    "volt",
    "rotate",
    "pressure",
    "vibration"
)

COMPONENTS = (
    "all",
    "comp1",
    "comp2",
    "comp3",
    "comp4"
)

ERROR_TYPES = (
    "all",
    "error1",
    "error2",
    "error3",
    "error4",
    "error5"
)

CONFIGURATIONS = (
    "A_full",
    "B_no_errors",
    "C_sensors_only"
)

DEFAULT_AVAILABILITY = {
    "telemetry": True,
    "errors": True,
    "maintenance": True,
    "metadata": True
}


# ============================================================
# 2. APPROVED TOOL REGISTRY
# ============================================================

TOOL_REGISTRY = {

    "validate_sensor_data": {
        "function": validate_sensor_data,
        "required_sources": (),
        "arguments": {}
    },

    "predict_failure": {
        "function": predict_failure,
        "required_sources": ("telemetry",),
        "arguments": {
            "configuration": {
                "type": "string",
                "choices": CONFIGURATIONS,
                "default": "A_full"
            }
        }
    },

    "get_machine_status": {
        "function": get_machine_status,
        "required_sources": (
            "telemetry",
            "metadata"
        ),
        "arguments": {}
    },

    "get_sensor_trends": {
        "function": get_sensor_trends,
        "required_sources": (
            "telemetry",
            "metadata"
        ),
        "arguments": {
            "lookback_hours": {
                "type": "integer",
                "minimum": 2,
                "maximum": 168,
                "default": 24
            },
            "sensor": {
                "type": "string",
                "choices": SENSORS,
                "default": "all"
            }
        }
    },

    "get_error_history": {
        "function": get_error_history,
        "required_sources": (
            "errors",
            "metadata"
        ),
        "arguments": {
            "lookback_hours": {
                "type": "integer",
                "minimum": 1,
                "maximum": 720,
                "default": 48
            },
            "error_type": {
                "type": "string",
                "choices": ERROR_TYPES,
                "default": "all"
            }
        }
    },

    "get_maintenance_history": {
        "function": get_maintenance_history,
        "required_sources": (
            "maintenance",
            "metadata"
        ),
        "arguments": {
            "lookback_days": {
                "type": "integer",
                "minimum": 1,
                "maximum": 365,
                "default": 90
            },
            "component": {
                "type": "string",
                "choices": COMPONENTS,
                "default": "all"
            }
        }
    },

    "compare_machine_baseline": {
        "function": compare_machine_baseline,
        "required_sources": ("telemetry",),
        "arguments": {
            "baseline_days": {
                "type": "integer",
                "minimum": 1,
                "maximum": 90,
                "default": 30
            },
            "recent_hours": {
                "type": "integer",
                "minimum": 2,
                "maximum": 168,
                "default": 24
            },
            "sensor": {
                "type": "string",
                "choices": SENSORS,
                "default": "all"
            }
        }
    },

    "get_component_signature": {
        "function": get_component_signature,
        "required_sources": (),
        "arguments": {
            "component": {
                "type": "string",
                "choices": COMPONENTS,
                "default": "all"
            }
        }
    }
}


# ============================================================
# 3. SECURE TOOL EXECUTION GATEWAY
# ============================================================

class ToolGateway:

    def __init__(
        self,
        machine_id,
        simulation_time,
        source_availability=None,
        max_tool_calls=20
    ):

        if type(machine_id) is not int:
            raise ValueError(
                "Machine ID must be an integer."
            )

        if type(max_tool_calls) is not int:
            raise ValueError(
                "Invalid tool call limit."
            )

        if max_tool_calls < 1:
            raise ValueError(
                "Tool call limit must be positive."
            )

        # Validate trusted machine and simulation context.

        request_time, _ = validate_request(
            machine_id,
            simulation_time,
            simulation_time
        )

        self._machine_id = machine_id
        self._simulation_time = str(request_time)

        self._max_tool_calls = max_tool_calls
        self._tool_call_count = 0

        self._execution_history = []

        # Restrict replay to the held-out test period.

        self._validate_replay_period(request_time)

        # Configure trusted data source availability.

        self._source_availability = (
            self._validate_availability(
                source_availability
            )
        )


    # --------------------------------------------------------
    # VALIDATE REPLAY PERIOD
    # --------------------------------------------------------

    def _validate_replay_period(self, request_time):

        with open(
            SPLIT_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            split = json.load(file)

        test_start = pd.Timestamp(
            split["validation_end_exclusive"]
        )

        dataset_end = pd.Timestamp(
            split["dataset_end"]
        )

        if request_time < test_start:

            raise ValueError(
                "Simulation must use the held-out test period."
            )

        if request_time > dataset_end:

            raise ValueError(
                "Simulation time exceeds the dataset period."
            )


    # --------------------------------------------------------
    # VALIDATE SOURCE AVAILABILITY
    # --------------------------------------------------------

    def _validate_availability(self, availability):

        result = DEFAULT_AVAILABILITY.copy()

        if availability is None:
            return result

        if not isinstance(availability, dict):

            raise ValueError(
                "Source availability must be a dictionary."
            )

        for source, value in availability.items():

            if source not in result:

                raise ValueError(
                    f"Unknown data source: {source}"
                )

            if type(value) is not bool:

                raise ValueError(
                    f"Availability for {source} must be Boolean."
                )

            result[source] = value

        return result


    # --------------------------------------------------------
    # VALIDATE LLM ARGUMENTS
    # --------------------------------------------------------

    def _validate_arguments(
        self,
        tool_name,
        arguments
    ):

        if not isinstance(arguments, dict):

            raise ValueError(
                "Tool arguments must be a dictionary."
            )

        specification = TOOL_REGISTRY[
            tool_name
        ]["arguments"]

        unexpected = (
            set(arguments)
            - set(specification)
        )

        if unexpected:

            raise ValueError(
                "Unauthorized arguments: "
                + ", ".join(sorted(unexpected))
            )

        validated = {}

        for name, rules in specification.items():

            value = arguments.get(
                name,
                rules["default"]
            )

            if rules["type"] == "integer":

                if type(value) is not int:

                    raise ValueError(
                        f"{name} must be an integer."
                    )

                if not (
                    rules["minimum"]
                    <= value
                    <= rules["maximum"]
                ):

                    raise ValueError(
                        f"{name} is outside the allowed range."
                    )

            elif rules["type"] == "string":

                if not isinstance(value, str):

                    raise ValueError(
                        f"{name} must be a string."
                    )

                if value not in rules["choices"]:

                    raise ValueError(
                        f"Invalid value for {name}."
                    )

            validated[name] = value

        return validated


    # --------------------------------------------------------
    # CHECK REQUIRED DATA SOURCES
    # --------------------------------------------------------

    def _check_sources(self, tool_name):

        required = TOOL_REGISTRY[
            tool_name
        ]["required_sources"]

        unavailable = [

            source

            for source in required

            if not self._source_availability[source]
        ]

        if unavailable:

            raise PermissionError(
                "Required data unavailable: "
                + ", ".join(unavailable)
            )


    # --------------------------------------------------------
    # CHECK PREDICTION CONFIGURATION
    # --------------------------------------------------------

    def _check_prediction_configuration(
        self,
        configuration
    ):

        quality_result = validate_sensor_data(
            machine_id=self._machine_id,
            timestamp=self._simulation_time,
            as_of=self._simulation_time,
            source_availability=(
                self._source_availability.copy()
            )
        )

        if quality_result.get("status") != "success":

            raise PermissionError(
                "Data quality validation failed."
            )

        eligible = quality_result.get(
            "eligible_configurations",
            []
        )

        if not quality_result.get(
            "prediction_allowed",
            False
        ):

            raise PermissionError(
                "Prediction is blocked by data quality checks."
            )

        if configuration not in eligible:

            raise PermissionError(
                f"Configuration {configuration} is "
                "not permitted under current data availability."
            )


    # --------------------------------------------------------
    # STANDARD ERROR RESPONSE
    # --------------------------------------------------------

    def _error_response(
        self,
        tool_name,
        message
    ):

        return {

            "status": "error",
            "tool": tool_name,
            "machine_id": self._machine_id,
            "timestamp": self._simulation_time,
            "error": message
        }


    # --------------------------------------------------------
    # EXECUTE AN APPROVED TOOL
    # --------------------------------------------------------

    def execute(
        self,
        tool_name,
        arguments=None
    ):

        start = time.perf_counter()

        if arguments is None:
            arguments = {}

        if self._tool_call_count >= self._max_tool_calls:

            return self._error_response(
                tool_name,
                "Maximum tool call limit reached."
            )

        self._tool_call_count += 1

        try:

            if (
                not isinstance(tool_name, str)
                or tool_name not in TOOL_REGISTRY
            ):

                raise PermissionError(
                    "Tool is not authorized."
                )

            validated = self._validate_arguments(
                tool_name,
                arguments
            )

            self._check_sources(tool_name)

            if tool_name == "predict_failure":

                self._check_prediction_configuration(
                    validated["configuration"]
                )

            function = TOOL_REGISTRY[
                tool_name
            ]["function"]

            # Knowledge tool does not require machine data.

            if tool_name == "get_component_signature":

                result = function(
                    **validated,
                    as_of=self._simulation_time
                )

            else:

                trusted_arguments = {

                    "machine_id": self._machine_id,
                    "timestamp": self._simulation_time,
                    "as_of": self._simulation_time
                }

                if tool_name == "validate_sensor_data":

                    trusted_arguments[
                        "source_availability"
                    ] = self._source_availability.copy()

                result = function(
                    **trusted_arguments,
                    **validated
                )

            if not isinstance(result, dict):

                raise RuntimeError(
                    "Invalid tool response."
                )

        except (
            ValueError,
            PermissionError
        ) as error:

            result = self._error_response(
                tool_name,
                str(error)
            )

        except Exception as error:

            result = self._error_response(
                tool_name,
                "Tool execution failed: "
                + type(error).__name__
            )

        elapsed_ms = round(
            (time.perf_counter() - start) * 1000,
            2
        )

        self._execution_history.append({

            "call_number": self._tool_call_count,
            "tool": tool_name,
            "arguments": deepcopy(arguments),
            "machine_id": self._machine_id,
            "simulation_time": self._simulation_time,
            "status": result.get("status"),
            "gateway_execution_time_ms": elapsed_ms
        })

        return deepcopy(result)


    # --------------------------------------------------------
    # GET EXECUTION HISTORY
    # --------------------------------------------------------

    def get_execution_history(self):

        return deepcopy(
            self._execution_history
        )


    # --------------------------------------------------------
    # GET TRUSTED INVESTIGATION CONTEXT
    # --------------------------------------------------------

    def get_context(self):

        return {

            "machine_id": self._machine_id,

            "simulation_time": self._simulation_time,

            "source_availability": (
                self._source_availability.copy()
            ),

            "tool_calls_used": self._tool_call_count,

            "max_tool_calls": self._max_tool_calls,

            "remaining_tool_calls": max(
                0,
                self._max_tool_calls
                - self._tool_call_count
            )
        }
