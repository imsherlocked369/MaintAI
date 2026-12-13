# MaintAI

MaintAI is a multi-agent predictive maintenance AI Engineering final project at
the University of Oulu. It combines trained machine-learning models,
evidence-based diagnosis, and human approval for maintenance decisions using
historical synthetic machine data.

## Architecture and implementation status

| Component | Role | Status |
| --- | --- | --- |
| Diagnostic Agent | Validate available data, predict component risks, investigate evidence, and prepare a structured handoff | Implemented in `diagnostic_agent/` |
| Supervisor Agent | Coordinate agents and review diagnostic handoffs | Planned; not implemented |
| Maintenance Agent | Support maintenance planning and recommendations | Planned; not implemented |
| Shared memory and orchestration | Shared state, delegation, and execution limits | Planned; not implemented |
| Main application | Start and integrate the multi-agent workflow | Planned; not implemented |

A ready diagnostic handoff is an interface for future integration; it does not
mean that the Supervisor Agent or shared memory already exists.

## Repository layout

The teammate's project plan (v1.1) remains the basis for future integration. The
proposed orchestration and entry-point names are open for discussion; create a
new component directory when its first implementation file is introduced.

~~~text
MaintAI/
  diagnostic_agent/         # implemented standalone component
    agents/                 # agent, prompt, definitions, reporting, validator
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
  supervisor_agent/         # planned; not created
  orchestration/            # planned; not created
  main.py                   # planned; not created
  .gitignore
  README.md
~~~

Only `diagnostic_agent/` is implemented. Its existing resources are retained at
their corresponding component-relative paths. There are no placeholder agent
implementations or root application entry point.

## Run the standalone Diagnostic Agent

From a checkout, enter the component and install its dependencies in a Conda
environment:

~~~cmd
cd diagnostic_agent
conda create -n maintai python=3.11.18 -y
conda activate maintai
python -m pip install -r requirements.txt
python -B -m pip check
if not exist .env copy .env.example .env
~~~

For an existing `maintai` environment, activate it and retain the established
package versions. Preserve an existing working `.env`; configure
`LEHMUS_API_KEY`, `LEHMUS_BASE_URL`, and `LEHMUS_MODEL` only for a new setup.
The component's `.env` overrides process environment values and stays ignored.
Never commit credentials. Provider access may require a university network or VPN.

Large raw/processed datasets and engineered features are not included in Git.
Obtain matching local data separately before running the full workflow. The
12 trained models, model registry, required model schema, runtime split metadata,
test fixtures, and small stored prediction artifacts are retained. See the
[Diagnostic Agent README](diagnostic_agent/README.md) for exact resource paths,
installation details, commands, and safety limitations.

From this repository root, future integration can import the public class as:

~~~python
from diagnostic_agent.agents.diagnostic_agent import DiagnosticAgent
~~~

The standalone development scenario can be run from the component directory:

~~~cmd
python -B evaluation\run_diagnostic_scenarios.py --scenario DEV02
~~~

Or run it from the repository root:

~~~cmd
python -B -m diagnostic_agent.evaluation.run_diagnostic_scenarios --scenario DEV02
~~~

These commands contact the configured LLM and write a new scenario result.
Preserve historical evidence when running tests: some legacy test scripts have
fixed output paths. Reserved final evaluation scenarios remain separate from
development smoke tests.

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

Dataset acquisition/license provenance and redistribution clearance for trained
models and derived artifacts remain unresolved. Moving or retaining those files
locally does not authorize public redistribution. Internal tooling checkpoint
refs and private development metadata must remain private; do not mirror them
when publishing the intended normal branch.

## AI assistance

AI-assisted development has been used. Its contribution will be disclosed in the
final submission in accordance with the course requirements.
