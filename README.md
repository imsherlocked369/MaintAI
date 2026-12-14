# MaintAI

MaintAI is a multi-agent predictive maintenance AI Engineering final project at
the University of Oulu. It combines trained machine-learning models,
evidence-based diagnosis, and human approval for maintenance decisions using
historical synthetic machine data.

## Architecture and implementation status

| Component | Role | Status |
| --- | --- | --- |
| Diagnostic Agent | Validate data, predict component risks, investigate evidence, and prepare a structured handoff | Native Microsoft Agent Framework implementation is primary; original standalone baseline retained |
| Supervisor Agent | Coordinate specialists through bounded model-selected delegation and human review | Implemented in `supervisor_agent/`; Maintenance integration remains pending |
| Maintenance Agent | Support maintenance planning and recommendations | Planned; not implemented |
| Shared Memory | Typed investigation state, filtered communication contracts, lifecycle and approval records | Implemented in `orchestration/`; offline controller service |
| Agent orchestration | Hierarchical Supervisor-to-specialist delegation | Native Supervisor/Diagnostic execution verified; complete three-agent orchestration awaits Maintenance |
| Main application | Start and integrate the multi-agent workflow | Planned; not implemented |

A ready diagnostic handoff is consumed through the Supervisor's validated native
delegation tool. Shared Memory records state and
communication; it does not run agents or execute maintenance actions. See the
[agent communication contract](docs/agent_communication_contract.md) for the
provisional Maintenance Agent interface and approval boundary.

Microsoft Agent Framework is the selected execution and orchestration framework.
The primary Diagnostic Agent uses `OpenAIChatClient` and the Responses API for
autonomous tool selection. The original custom Chat Completions/ReAct agent is
retained as the standalone baseline, with its legacy adapter as a fallback.
Both implementations preserve the trusted Tool Gateway and structured validation.
The [native Diagnostic milestone report](docs/native_diagnostic_agent.md) documents
the native interface, bounded execution and development results. The intended
complete system uses three distinct native LLM agents; Supervisor and Diagnostic
are implemented, while the actual Maintenance Agent is still pending. The
[Supervisor integration guide](docs/supervisor_integration.md) covers the injected
Maintenance contract and trusted human-review pause/resume interface.

## Repository layout

The teammate's project plan (v1.1) remains the basis for future integration. The
proposed orchestration and entry-point names are open for discussion; create a
new component directory when its first implementation file is introduced.

~~~text
MaintAI/
  diagnostic_agent/         # native Diagnostic Agent and standalone baseline
    agents/                 # framework_agent.py, baseline, prompt, reporting
    tools/                  # original gateway and eight diagnostic tools
    config/                 # OpenAI-compatible LLM configuration
    models/                 # 12 trained models, registry, training scripts
    data/                   # local datasets; lightweight schema is included
    evaluation/             # scenario selection and evaluation
    tests/                  # functional and reliability tests
    preprocessing/          # data and feature preparation
    results/                # retained academic evidence and fixtures
    docs/                   # local private development reviews
    simulation/             # existing empty local scaffold
    requirements.txt
    .env.example
    .env                    # local-only credentials, ignored
    README.md
  maintenance_agent/        # planned; not created
  supervisor_agent/         # native Supervisor, bound tools and human-review workflow
  orchestration/            # Shared Memory, contracts, native and legacy adapters
  prototypes/               # framework compatibility and native development runners
  tests/                    # 174 offline regression tests
  docs/                     # communication, compatibility and native milestone reports
  requirements-framework.txt
  main.py                   # planned; not created
  .gitignore
  README.md
~~~

The Supervisor, Diagnostic Agent and application-controlled Shared Memory are implemented.
The Diagnostic Agent's existing resources are retained at
their corresponding component-relative paths. There are no placeholder agent
implementations or root application entry point.

## Environment setup

Use Python 3.11 (verified with 3.11.18) and an isolated environment from the
repository root. Preserve the existing `maintai` Conda environment if present:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r diagnostic_agent/requirements.txt -r requirements-framework.txt
.\.venv\Scripts\python.exe -B -m pip check
if (-not (Test-Path diagnostic_agent/.env)) {
    Copy-Item diagnostic_agent/.env.example diagnostic_agent/.env
}
~~~

Verified pins are `agent-framework-core==1.27.0`,
`agent-framework-openai==1.18.2` and `openai==3.65.0`.
Preserve an existing working `.env`; configure
`LEHMUS_API_KEY`, `LEHMUS_BASE_URL`, and `LEHMUS_MODEL` only for a new setup.
The component's `.env` overrides process environment values and stays ignored.
Never commit credentials. Provider access may require a university network or VPN.

Large raw/processed datasets and engineered features are not included in Git.
Obtain matching local data separately before running the full workflow. The
12 trained models, model registry, required model schema, runtime split metadata,
test fixtures, and small stored prediction artifacts are retained. See the
[Diagnostic Agent README](diagnostic_agent/README.md) for exact resource paths,
installation details, commands, and safety limitations.

## Native Diagnostic Agent and communication

Canonical imports from the repository root are:

~~~python
from diagnostic_agent.agents.framework_agent import FrameworkDiagnosticAgent
from orchestration import SharedMemory
from orchestration.native_diagnostic import build_native_diagnostic_tool
~~~

`FrameworkDiagnosticAgent.investigate()` is asynchronous. All eight tools run
through the existing gateway: `validate_sensor_data`, `predict_failure`,
`get_machine_status`, `get_sensor_trends`, `get_error_history`,
`get_maintenance_history`, `compare_machine_baseline`, and
`get_component_signature`. Models cannot supply machine ID, timestamps or source
availability as tool arguments.

The native adapter binds an investigation created by trusted application code,
validates the diagnostic handoff and returns Shared Memory's curated findings.
Raw evidence, rejected arguments and unrestricted LLM narrative remain outside
downstream views. Shared Memory is authoritative and binds human approval to an
exact plan revision and explicit action scope.

The standalone baseline remains importable as
`diagnostic_agent.agents.diagnostic_agent.DiagnosticAgent`; its fallback adapter
is `orchestration.framework_diagnostic.build_diagnostic_tool`.

## Verification

Run only the deterministic offline regression suite with:

~~~powershell
.\.venv\Scripts\python.exe -B -m pytest tests/test_supervisor_agent.py tests/test_shared_memory.py tests/test_framework_integration.py tests/test_native_diagnostic_agent.py -v
~~~

Recorded result: **174 passed, 0 failed, 0 skipped** (42 Supervisor, 85 Shared Memory,
13 framework integration and 34 native Diagnostic tests). Live tests are separate opt-in runs;
the native development command is documented in the milestone report. It contacts
the configured LLM and requires matching local datasets and models. Its private
results remain ignored. Some legacy test scripts have fixed output paths; do not
overwrite historical evidence. Reserved final scenarios remain separate.

| Recorded native development result | DEV01 | DEV02 |
| --- | --- | --- |
| Successful diagnostic tool calls | 4 | 8 |
| Flagged components | None | comp3 |
| Structured validation | 97 passed, 0 failed | 129 passed, 0 failed |
| Validated handoff / Shared Memory | Ready / accepted | Ready / accepted |
| Trusted context and deterministic prediction match | Passed | Passed |

The framework compatibility prototype passed all four Responses probes, including
two native `Agent.as_tool()` delegation routes. See the
[compatibility report](docs/framework_compatibility.md) for its earlier failed
attempts and Chat Completions output-check limitation. Two successful native
development cases demonstrate adaptive behavior, not general reliability.

## Evidence and limitations

The historical standalone Diagnostic Agent passed 12 reserved scenarios with an
earlier LLM configuration. The updated LLM later passed the DEV02 development
smoke test (28 scenario checks and 129 structured-fact checks), with a ready
supervisor handoff. Gateway and report reliability checks passed 75/75 and 77/77.
These are previously recorded results; a smoke test does not establish that the
historical evaluation generalizes to a changed LLM.

The system does not autonomously control physical machines or authorize
maintenance. Human approval remains mandatory. Model risk scores are not
calibrated failure probabilities, and validated structured facts do not validate
unrestricted LLM prose or establish physical machine safety.

Dataset acquisition/license provenance and redistribution clearance for the
previously published 12 model binaries, 12 stored prediction Parquet files and
historical derived evidence remain unresolved. The referenced upstream sample
repository has an [MIT license](https://github.com/microsoft/sqlworkshops/blob/master/LICENSE),
but no acquisition record establishes the applicable terms for the local copy.
This source/documentation update adds no model binaries, datasets or private
diagnostic evidence. Moving or retaining those files locally does not authorize
public redistribution. Internal tooling checkpoint
refs and private development metadata must remain private; do not mirror them
when publishing the intended normal branch.

## AI assistance

AI-assisted development has been used. Its contribution will be disclosed in the
final submission in accordance with the course requirements.
