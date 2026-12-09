# Baseball Research

## How to run the application

On Mac:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
export OPENAI_API_KEY="api-key"
python run.py
```

The interactive workflow uses Streamlit 1.56 or later. When updating an existing installation, rerun the dependency installation command above.

## Orchestration

The application uses LangGraph to coordinate agents throughout the research and experimentation process. Agents communicate through shared state managed by a central orchestrator. User feedback, evaluation results and execution errors determine transitions between agents.

Below is a flowchart of the workflow:

```mermaid
flowchart TD
    User([User]) --> Planner[Research Planner]
    Planner --> Literature[Literature Researcher]
    Literature <--> RAG[(RAG)]
    Literature --> Research[Research Evaluator]
    Research --> Data[Data Researcher]
    Data --> EvidenceAudit[Responsible AI: Evidence and data]
    EvidenceAudit --> Scientist[Data Scientist]
    Scientist --> DesignReview[Experiment Evaluator: Design]
    DesignReview --> MethodAudit[Responsible AI: Methodology]
    MethodAudit --> Approval[Methodology approval]
    Approval --> Developer[Python Developer]
    Developer --> Evaluator[Experiment Evaluator]
    Evaluator --> Safety[Quality and pre-execution safety audit]
    Safety --> Execution[Local Execution]
    Execution -->|Verified outputs| Results[Results Evaluator]
    Execution -->|Confinement blocked| Blocked([Stop at Execution])
    Results --> Responsible[Responsible AI Evaluator]
    Responsible --> Writer[Research Writer]
    Writer --> ReportAudit[Final report audit]
    ReportAudit --> Output([Audited Experiment Files])
    Research -. Revision .-> Literature
    EvidenceAudit -. Data correction .-> Data
    EvidenceAudit -. Evidence correction .-> Literature
    DesignReview -. Design correction .-> Scientist
    MethodAudit -. Design correction .-> Scientist
    Evaluator -. Revision .-> Developer
    Execution -. Runtime repair .-> Developer
```

Independent reviews are performed after evidence/data acquisition and methodology development, before the user approves the design. The Experiment Evaluator reviews both the design and the implementation. Responsible AI assessments consider privacy and security, fairness, explainability, robustness, transparency and governance as applicable. Existing pre-execution safety and final-report audits are retained. The reviews use the existing request budget and bounded correction limits.

The application uses public academic indexes and optionally OpenAI web search. Access to full text and direct downloadable datasets depends on provider availability. Limited evidence requires user approval. The workflow screens candidate sources before retrieval, evaluates retrieved evidence and inspects dataset schemas before selection. Research and data discovery allow up to three attempts; code, methodology and report corrections have separate bounded repair limits. The workflow uses independent checks; blocked or unsuccessful execution is explicitly reported. Source categories are not promises of working provider-specific integrations.

## Experiments

Each experiment has its own 32-character UUID and independent Python environment.

```text
experiments/
└── <uuid32>/
    ├── .venv/
    ├── data/
    └── files/
        ├── experiment.py
        ├── experiment.md
        ├── requirements.txt
        ├── data_manifest.json
        ├── metadata.json
        ├── metrics.json
        ├── results.csv
        └── figures/
```

Generated scripts, data profiles, reports and actual results are stored locally. Source URLs and hashes are recorded in the data manifest. Results, figures, research reports, implementation and diagnostics can be inspected directly in the Researcher page; there are no in-app download buttons. LangGraph checkpoints and activity logs are stored locally in a protected `.checkpoints/` directory. Checkpoints preserve workflow state, clarification answers, evaluator feedback, RAG embeddings, repair counters and the OpenAI request count across application restarts. Interrupted experiments with a valid checkpoint can be resumed using Continue; an unfinished operation may be repeated. Experiments created before checkpointing was introduced cannot be resumed unless a compatible checkpoint exists. The trusted launcher checks both the application and experiment confinement policies before research begins. It launches experiment processes under a separate macOS sandbox rather than attempting to nest sandbox initialization inside Streamlit. Generated Python runs without credentials or network access; dependency installation uses a separately confined network-enabled step. If confinement fails, execution is blocked and evaluation cannot start. A compatible blocked-execution checkpoint can be retried using Continue without repeating the approved research and development stages. The confinement probes are minimum checks, not a formal security audit. The application never substitutes invented results for a failed run.

Structured model responses are validated against response-only schemas. Invalid structured responses and transient API failures receive at most one retry within the shared request budget. Literature assessments that cannot be validated are explicitly marked unavailable; successfully validated source assessments are retained when literature synthesis cannot be validated. Evidence sufficiency still requires review before progression.

### Workflow correction limits

Data discovery, methodology revisions and implementation repairs use cumulative limits across decisions and checkpoint restoration. Identical correction requests stop automatic retrying; the graph also has a 120-transition backstop in addition to the 100-request API budget. Essential missing inputs can return the investigation to data discovery; beneficial and optional inputs remain nonblocking. Predictive designs distinguish identifiers, predictors and outcomes and specify information alignment, eligibility, missing-data handling and baselines. Execution requires matching methodology and code approval digests and verifies staged input checksums. Start a new experiment after upgrading from versions without these approval digests.

Local regression tests: `python -m unittest discover -s tests -q`. Routing tests exercise the actual routing method bodies independently of LangGraph; live graph integration and macOS confinement require testing in the installed application environment.

### API timeouts and recovery

Search and selection requests use a 60-second read timeout; planning and literature evaluation use 120 seconds; methodology and independent experimental reviews use 180 seconds; implementation and report writing use 240 seconds. Embeddings use 120 seconds and web discovery uses 90 seconds. These are network read timeouts, not guaranteed wall-clock deadlines. SDK retries are disabled; agent requests have at most one application-level retry and all attempts consume the saved request budget. Methodology is generated in two smaller structured operations (design outline and source mappings), with validated intermediate output saved in the trusted checkpoint directory. Compact methodology context retains exact verified schemas, missingness, coverage and join diagnostics while omitting redundant row samples and retrieval logs. Request logs include schema, read timeout, context character count and elapsed time, not request contents. If a transient failure escapes an agent, the run is marked blocked and can be continued from the saved pending operation when available. The saved request count and correction limits remain in force. A compatible existing checkpoint from the workflow revamp may be continued; older incompatible checkpoints require a new experiment.
