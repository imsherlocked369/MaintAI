# MaintAI Diagnostic Agent

## Predictive Maintenance Multi-Agent System

MaintAI is an AI Engineering course project developed at the University of Oulu.
It combines machine learning, LLM-based diagnostic tools, and human approval for
predictive maintenance decision support using historical synthetic machine data.

## Current development status

- Completed: preprocessing, exploratory analysis, feature engineering, Random
  Forest training, and the ablation study.
- Primary implementation: native Microsoft Agent Framework Diagnostic Agent
  using the Responses API and autonomous framework-managed function tools.
- Retained baseline: original standalone custom Chat Completions/ReAct agent and
  its legacy framework adapter.
- Implemented: eight diagnostic tools, original Tool Gateway, structured reporting,
  report validation, evidence compression, and root-level Shared Memory/contracts.
- Evaluated: standalone diagnostic scenarios under the criteria described below.
- Verified: framework compatibility and native validated delegation boundary.
- Implemented: root-level native Supervisor Agent with bounded dynamic delegation
  and a trusted human-review pause/resume interface.
- Pending: actual Maintenance Agent, complete three-agent integration and application.

The Diagnostic Agent gathers evidence within a trusted machine/time context,
checks data availability, selects eligible prediction models, investigates
flagged components, and prepares a validated structured handoff. A ready handoff
is an output contract; it does not mean a Supervisor Agent is implemented.

The eight tools are `validate_sensor_data`, `predict_failure`,
`get_machine_status`, `get_sensor_trends`, `get_error_history`,
`get_maintenance_history`, `compare_machine_baseline`, and
`get_component_signature`. The gateway validates arguments, restricts source and
time access, enforces execution budgets, and records tool history.

## Installation

Clone the repository and create an isolated Python 3.11 environment from its root:

~~~powershell
git clone https://github.com/imsherlocked369/MaintAI.git
cd MaintAI
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r diagnostic_agent/requirements.txt -r requirements-framework.txt
.\.venv\Scripts\python.exe -B -m pip check
~~~

The development environment uses Python 3.11.18. Keep the pinned dependency
versions in this component's `requirements.txt` when loading the supplied trained
models. The verified framework pins in root `requirements-framework.txt` are
`agent-framework-core==1.27.0`, `agent-framework-openai==1.18.2` and
`openai==3.65.0`. Preserve an existing `maintai` Conda environment; framework
development uses the separate ignored `.venv`.

Unless stated otherwise, run the new framework commands from the MaintAI root.
Datasets, models, configuration, fixtures and results remain relative to this component.
The local `.env` belongs here, not at the MaintAI repository root.

## Integration from the repository root

Use these canonical package imports for future Supervisor integration:

~~~python
from diagnostic_agent.agents.framework_agent import FrameworkDiagnosticAgent
from orchestration import SharedMemory
from orchestration.native_diagnostic import build_native_diagnostic_tool
~~~

`FrameworkDiagnosticAgent.investigate()` is asynchronous and returns the compatible
investigation envelope. The no-argument native delegation tool binds trusted
context, builds and validates the report, updates authoritative Shared Memory and
returns only curated structured findings. See the
[native milestone report](../docs/native_diagnostic_agent.md) and
[communication contract](../docs/agent_communication_contract.md).

Run the four offline suites from the repository root:

~~~powershell
.\.venv\Scripts\python.exe -B -m pytest tests/test_supervisor_agent.py tests/test_shared_memory.py tests/test_framework_integration.py tests/test_native_diagnostic_agent.py -v
~~~

The standalone baseline remains available through
`from diagnostic_agent.agents.diagnostic_agent import DiagnosticAgent`, with
`orchestration.framework_diagnostic.build_diagnostic_tool` as its fallback adapter.

The component uses Python namespace packages, so no additional package install
or import alias is required when running from the repository root. Direct test
and runner scripts bootstrap only the repository root when executed as files.
Use `diagnostic_agent.*` imports rather than importing its child packages as
top-level `agents`, `tools`, or `config` modules.

## API configuration

For a new local setup, copy the credential-free example:

~~~powershell
# From the MaintAI repository root; preserve an existing .env.
if (-not (Test-Path diagnostic_agent/.env)) {
    Copy-Item diagnostic_agent/.env.example diagnostic_agent/.env
}
~~~

If `.env` already exists, preserve its working values. Set `LEHMUS_API_KEY`,
`LEHMUS_BASE_URL`, and `LEHMUS_MODEL` to your provider's current credentials,
OpenAI-compatible API base URL, and model ID. Never commit `.env`.

The native implementation and baseline `config/llm_config.py` load this
component's `.env` independently of the working directory. Values in that file
override process environment values; deployments
without the file can provide the same environment variables directly. The client
uses the installed OpenAI SDK's timeout and retry defaults for the baseline.
The native implementation uses Responses, zero SDK retries, a request timeout of
at most 30 seconds and a default 180-second investigation deadline. It disables
parallel diagnostic tool execution and enforces model/tool budgets. University
network or VPN access may be required for the configured provider.

## Models, schemas, and local data

The repository includes 12 trained Random Forest models, with four
component-specific models per configuration:

- `A_full`: sensors, error history, maintenance history, and machine metadata.
- `B_no_errors`: features without error history.
- `C_sensors_only`: sensor-only features for preliminary screening.

The models produce risk scores for a 24-hour prediction horizon. These are
uncalibrated model outputs, not verified failure probabilities. The full model
registry is in `models/trained/model_registry.json`; the required input schema
is included at `data/processed/training/model_schema.json`.

Large raw and processed datasets remain excluded from Git. Obtain the Microsoft
Azure Predictive Maintenance sample data and the matching prepared artifacts
separately, or reproduce the preparation with the scripts in `preprocessing/`.
Trained models and the schema alone cannot execute the complete Diagnostic
Agent. Preserve these local paths:

~~~text
data/
  raw/
    PdM_telemetry.csv
    PdM_errors.csv
    PdM_maint.csv
    PdM_failures.csv
    PdM_machines.csv
  processed/
    telemetry.parquet
    errors.parquet
    maintenance.parquet
    failures.parquet
    machines.parquet
    features/
      machine_features.parquet
    training/
      model_schema.json       # included; required at runtime
      train.parquet           # local only
      validation.parquet      # local only
      test.parquet            # local only
~~~

The diagnostic tools use processed sensor/history/metadata data and engineered
features. The training splits and failure labels support reproducibility and ML
evaluation. `results/failure_analysis/temporal_split.json` is also required by
the gateway and component-knowledge provenance checks; retain it.

The 12 small `results/final_evaluation/*_predictions.parquet` files are included
as stored evaluation artifacts. The scenario selector reads the four `A_full`
files. Historical results, manifests, schemas, and test fixtures should stay at
their existing paths.

Dataset reference: [Microsoft's predictive-maintenance sample files](https://github.com/microsoft/sqlworkshops/tree/master/SQLServerAndAzureMachineLearning/ML%20Services%20for%20SQL%20Server/data).
The upstream repository's [MIT license](https://github.com/microsoft/sqlworkshops/blob/master/LICENSE)
does not establish the acquisition source or applicable terms for this local copy.
Its acquisition source and license provenance have not been recorded in this
project. Confirm applicable terms and attribution for
that copy and derived artifacts, including trained models, stored predictions,
and result-derived data, before public redistribution. Upload eligibility does
not establish redistribution rights. These are previously published artifacts;
this implementation update adds no datasets, model binaries, stored predictions
or raw development evidence.

## Repository structure

~~~text
MaintAI/diagnostic_agent/
  agents/                   # native framework agent, standalone baseline,
                            # prompt, definitions, reports,
                            # validator, and evidence compression
  config/                   # LLM configuration
  tools/                    # original gateway and diagnostic tool modules
  preprocessing/            # data, feature, and split preparation
  models/
    trained/                # four full-feature models and model registry
    ablation/               # eight alternative-configuration models
    *.py                    # training, ablation, and final ML evaluation
  evaluation/               # scenario selection and evaluation runner
  tests/                    # functional and reliability tests
  data/                     # local data; lightweight schema is included
  results/                  # academic evidence, fixtures, and scenario runs
  simulation/               # empty local scaffold; not tracked by Git
  .env.example
  .gitignore
  requirements.txt
  README.md
~~~

### Root integration layout

The teammate's project plan (v1.1) also proposes:

- `orchestration/` for shared state, delegation, and execution limits.
- `main.py` as the system entry point.

The root `orchestration/` now contains Shared Memory, explicit communication
contracts and native/legacy Diagnostic adapters. It is the authoritative state
service, not a second LLM memory store. `main.py` and `maintenance_agent/` remain
planned. `supervisor_agent/` now implements the native
Supervisor; see the [Supervisor integration guide](../docs/supervisor_integration.md).
The structure above describes the Diagnostic component.

Internal configuration, recovery, and cleanup reviews remain local and ignored.
Internal tooling checkpoint refs are private development metadata. Any eventual
GitHub push must publish only the intended normal `main` branch, without mirroring
tooling refs or their dataset-containing objects.

## Evaluation results and verification

Recorded native/framework results (2026-12-13):

| Verification | Recorded result |
| --- | --- |
| Offline Shared Memory/framework/native regression suite | 132 passed, 0 failed, 0 skipped |
| Framework Responses compatibility | 4/4 probes passed, including both delegation routes |
| Native DEV01 no-flag development case | completed; 4 successful tools; 97 validation checks passed; ready handoff |
| Native DEV02 single-flag development case | completed; comp3 flagged; 8 successful tools; 129 validation checks passed; ready handoff |
| Native trusted context / independent deterministic predictions | Passed for both cases; Shared Memory accepted both |

The native agent selected different tool sequences for the two findings. Raw
results are preserved locally under ignored `results/native_framework_development/`.
Two development cases do not establish general reliability. See the milestone
report for exact sequences, validation and cancellation limitations.

Historical standalone baseline results, separate from native verification:

| Verification | Recorded result | Configuration / date |
| --- | --- | --- |
| Reserved standalone Diagnostic Agent evaluation | 12/12 scenarios passed | Historical LLM configuration, 2026-12-02 |
| Restored Tool Gateway validation | 75/75 checks passed | Original gateway restored; verified 2026-12-12 |
| Diagnostic report reliability suite | 77/77 checks passed | Existing historical fixture; verified 2026-12-12 |
| DEV02 development smoke test | 28/28 scenario checks passed | Updated LLM configuration, 2026-12-12 |
| DEV02 structured fact validation | 129/129 checks passed; supervisor handoff ready | Same updated-LLM development run |

Historical scenarios covered normal operation, single and multiple flagged
components, missing sources, adversarial requests, and tool-budget exhaustion.
The updated LLM also passed API connectivity and a Chat Completions tool-call
round trip. The DEV02 pass is a smoke test; it does not establish that the
historical 12 reserved passes generalize to the updated LLM.

The following legacy commands require local data/API configuration and run from
this `diagnostic_agent/` directory. They contact the LLM; they are not part of
the offline regression command above:

~~~cmd
python -B tests\test_llm_connection.py
python -B tests\test_chat_function_calling.py
python -B evaluation\run_diagnostic_scenarios.py --scenario DEV02
~~~

The scenario runner writes a new timestamped result directory. Some legacy test
entry points write to fixed report paths: preserve historical reports and
redirect their output destinations before rerunning them. In particular, retain
`results/agent_evaluation/first_diagnostic_investigation.json` and the historical
`results/agent_evaluation/scenario_runs/20261202_163124_337537/DEV02_repeat_01.json`; existing tests use
them as fixtures. Reserved evaluation scenarios require the runner's explicit
`--allow-evaluation` flag and should remain separate from development checks.

## Safety and limitations

MaintAI is a research and educational prototype using historical synthetic data.

- No autonomous physical machine control or unauthorized maintenance execution.
- Human approval is required for maintenance actions.
- Diagnostic findings do not establish physical machine safety.
- Model risk scores are not calibrated failure probabilities.
- Structured facts and the trusted handoff are validated; unrestricted LLM prose
  is not semantically validated and is excluded from the trusted handoff.
- Passing scenario checks does not imply perfect prediction accuracy or
  real-world industrial reliability.

## AI assistance

AI-assisted development has been used in this project. Its contribution will be
disclosed in the final submission in accordance with the course requirements.
