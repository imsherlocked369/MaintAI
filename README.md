# MaintAI

Multi-agent predictive maintenance system, AI Engineering final project (University of Oulu).

## Proposed folder structure

From the project plan (v1.1). Open for discussion; each folder is added when its first file is.

    agents/          the three agents: supervisor, diagnostic, maintenance
    tools/           the tools the agents call
    orchestration/   shared state, delegation, limits
    data/            simulated data files; raw/ for the original dataset files
    models/          prediction model training script and metadata
    tests/           unit and end-to-end tests
    evaluation/      test scenarios, traces and results
    main.py          starts the system
