# Baseball Research

Baseball Research is a multi-agent application that uses generative AI to conduct baseball research and statistical experiments. Given a research question, the application reviews existing literature, collects relevant data, develops a statistical methodology, generates and executes Python code, and evaluates the experimental results.

The goal of the application is to automate much of the research process while allowing the user to provide feedback and make decisions at important points throughout an investigation. Rather than relying on a single LLM to conduct an entire investigation, the application uses ten specialized agents, each responsible for a different part of the research process.

## Table of Contents

- [Demonstration Video](#demonstration-video)
- [How to Run the Application](#how-to-run-the-application)
- [How It Works](#how-it-works)
- [Orchestration](#orchestration)
- [Responsible AI](#responsible-ai)
- [Security](#security)
- [Experiment Tracking](#experiment-tracking)
- [Workflow Correction Limits](#workflow-correction-limits)
- [API Timeouts and Recovery](#api-timeouts-and-recovery)
- [Testing](#testing)

## Demonstration Video

*Demonstration video coming soon.*

## How to Run the Application

On macOS, navigate to the project directory and run the following commands:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
export OPENAI_API_KEY="api-key"
python run.py
```

The application requires an OpenAI API key and uses Streamlit 1.56 or later for its interactive interface.

When updating an existing installation, rerun the dependency installation command.

The application currently supports macOS for isolated experiment execution. See the [Security](#security) section for additional information about execution requirements.

## How It Works

The application divides the research process into seven phases. Each phase has a specific objective and involves one or more agents.

The workflow is not strictly sequential. User feedback, independent evaluations, missing data, and execution errors can cause the application to revisit earlier phases.

The following diagram corresponds to the seven phases displayed in the Streamlit interface. Solid arrows represent the primary workflow, while dashed arrows represent feedback and correction loops.

```mermaid
flowchart TD
    U([Research Question]) --> P["1. Planning"]
    P --> R["2. Research"]
    R --> D["3. Data"]
    D --> M["4. Methodology"]
    M --> C["5. Development"]
    C --> E["6. Execution"]
    E --> V["7. Evaluation"]
    V --> O([Research Report])

    P -. User feedback .-> P
    R -. Insufficient evidence .-> R
    D -. Additional research .-> R
    D -. Data correction .-> D
    M -. Missing essential data .-> D
    M -. Review or user feedback .-> M
    C -. Implementation review .-> C
    E -. Execution or output failure .-> C
    V -. Report revision .-> V

    E -->|Confinement failure| B([Blocked])
```

### 1. Planning

The Research Planner analyzes the user's research question and develops a research plan. The plan outlines the objectives, research questions, assumptions, and proposed approach to the investigation.

The user reviews the proposed plan and can approve it or provide feedback before research begins.

### 2. Research

The Literature Researcher searches for existing academic literature and other relevant research.

The application uses retrieval-augmented generation (RAG) to incorporate information from the collected research into subsequent agent responses. Research content is embedded, and cosine similarity is used to identify information relevant to the investigation.

The Research Evaluator independently assesses the relevance and sufficiency of the collected research. If additional evidence is required, the workflow can return to the Literature Researcher.

### 3. Data

The Data Researcher searches for publicly available datasets that can be used to investigate the research question.

Rather than relying solely on dataset descriptions, the application retrieves and inspects available datasets to understand their:

- Available variables and data types.
- Number of observations.
- Missing values.
- Historical coverage.
- Duplicate observations and potential join keys.
- Relevance to the research question.

The Responsible AI Evaluator reviews the collected evidence and data before methodology development. Issues identified during this evaluation can return the workflow to the Research or Data phase.

### 4. Methodology

The Data Scientist develops a statistical methodology based on the research findings and available datasets.

Depending on the research question, this may involve:

- Establishing hypotheses.
- Selecting dependent and independent variables.
- Defining the population and observation unit.
- Developing data processing and feature engineering procedures.
- Selecting statistical or machine learning models.
- Establishing validation strategies, baselines, and evaluation metrics.
- Identifying methodological assumptions and limitations.

The Experiment Evaluator and Responsible AI Evaluator independently review the methodology. If essential data is unavailable, the workflow can return to the Data phase.

The user reviews the proposed methodology and can approve it or request changes before implementation begins.

### 5. Development

The Python Developer generates a Python program that implements the approved statistical methodology and identifies the dependencies required to execute it.

The Experiment Evaluator independently reviews the implementation to determine whether it follows the approved methodology.

The application also performs code quality, syntax, and security checks. Issues identified during these reviews can be returned to the Python Developer for correction.

Library compatibility is checked against the installed experiment dependencies before the generated program is executed.

### 6. Execution

The generated Python program is executed locally in an isolated environment. Each experiment has its own Python environment, datasets, and output files.

If an error occurs during dependency setup, compatibility validation, execution, or output validation, the application provides the Python Developer with the relevant diagnostic information.

The Python Developer attempts to correct the implementation through targeted code changes or complete code regeneration when necessary. Revised implementations undergo validation again before another execution attempt.

This repair loop allows the application to attempt to resolve implementation errors without repeating the entire research process.

Repair attempts are subject to bounded correction limits and the application's API request budget. Unsuccessful experiments are explicitly reported rather than treated as completed investigations.

### 7. Evaluation

Once the experiment successfully executes and produces valid outputs, the Results Evaluator analyzes the experimental results in the context of the original research questions and hypotheses.

The Responsible AI Evaluator assesses the interpretation of the results, potential biases, robustness, limitations, and other responsible AI considerations.

The Research Writer combines the literature, methodology, experimental results, and evaluations into a final research report. The report undergoes a final audit and can be revised if issues are identified.

Throughout the investigation, the user can follow the application's progress and inspect available research findings, datasets, generated Python code, experimental results, figures, and diagnostic information through the Streamlit interface.

## Orchestration

The application uses LangChain to interact with language models and LangGraph to coordinate agents throughout the research and experimentation process.

Agents communicate through shared state managed by a central orchestrator. The shared state contains information such as the research question, collected evidence, dataset information, methodology, generated code, evaluation results, user feedback, and execution errors.

The orchestrator determines which agent should act next based on the current state of the investigation. Conditional transitions allow agents to revisit earlier stages when additional research, data, or corrections are required.

### Agents

The application consists of ten specialized agents:

| Agent | Responsibility |
| --- | --- |
| Research Planner | Develops the research plan and establishes the investigation's objectives. |
| Literature Researcher | Searches for and retrieves relevant research. |
| Research Evaluator | Assesses the relevance and sufficiency of collected evidence. |
| Data Researcher | Identifies, retrieves, and evaluates potential datasets. |
| Data Scientist | Develops the statistical methodology. |
| Python Developer | Implements the methodology and repairs generated code. |
| Experiment Evaluator | Independently reviews the methodology and generated implementation. |
| Results Evaluator | Analyzes the actual experimental results. |
| Responsible AI Evaluator | Assesses responsible AI considerations throughout the investigation. |
| Research Writer | Produces the final research report. |

Some agents participate at multiple points throughout the workflow. For example, the Experiment Evaluator reviews both the statistical methodology and its implementation, while the Responsible AI Evaluator participates during evidence acquisition, methodology development, and results evaluation.

### Agent workflow

The following diagram provides a more detailed representation of the interactions between agents, independent evaluations, user approval, and execution.

```mermaid
flowchart TD
    User([User]) --> Planner[Research Planner]
    Planner --> PlanApproval[Research Plan Approval]
    PlanApproval --> Literature[Literature Researcher]

    Literature <--> RAG[(RAG)]
    Literature --> Research[Research Evaluator]
    Research --> Data[Data Researcher]

    Data --> EvidenceAudit[Responsible AI: Evidence and Data]
    EvidenceAudit --> Scientist[Data Scientist]

    Scientist --> DesignReview[Experiment Evaluator: Design]
    DesignReview --> MethodAudit[Responsible AI: Methodology]
    MethodAudit --> Approval[Methodology Approval]

    Approval --> Developer[Python Developer]
    Developer --> Evaluator[Experiment Evaluator: Implementation]
    Evaluator --> Safety[Quality and Pre-execution Safety Audit]

    Safety --> Execution[Local Execution]
    Execution -->|Verified outputs| Results[Results Evaluator]
    Execution -->|Confinement blocked| Blocked([Stop at Execution])

    Results --> Responsible[Responsible AI Evaluator]
    Responsible --> Writer[Research Writer]
    Writer --> ReportAudit[Final Report Audit]
    ReportAudit --> Output([Audited Experiment Files])

    PlanApproval -. User feedback .-> Planner
    Research -. Revision .-> Literature
    EvidenceAudit -. Data correction .-> Data
    EvidenceAudit -. Evidence correction .-> Literature
    Scientist -. Missing essential data .-> Data
    DesignReview -. Design correction .-> Scientist
    MethodAudit -. Design correction .-> Scientist
    Approval -. User feedback .-> Scientist
    Evaluator -. Revision .-> Developer
    Safety -. Code correction .-> Developer
    Execution -. Compatibility or runtime repair .-> Developer
    ReportAudit -. Report correction .-> Writer
```

### Research and data sources

The application uses public academic indexes and optionally OpenAI web search to discover research and datasets.

Candidate research sources are screened before retrieval, and retrieved evidence is subsequently evaluated for relevance and sufficiency. Candidate datasets are inspected before they are incorporated into a statistical methodology.

Access to full-text research and downloadable datasets depends on provider availability. Source categories do not necessarily represent dedicated or guaranteed provider integrations.

When available evidence is limited, the application requires user review before proceeding.

### Structured responses

Agents return structured responses that are validated against response-specific schemas. This allows the orchestrator to interpret agent outputs and make routing decisions without relying entirely on unstructured natural language responses.

Invalid structured responses and transient API failures receive a bounded retry within the shared request budget.

Successfully validated intermediate results are retained when subsequent operations fail, where supported, to reduce unnecessary repetition.

## Responsible AI

Responsible AI considerations are integrated throughout the research workflow rather than being addressed only after an experiment has been completed.

The application approaches responsible AI through two complementary mechanisms: a dedicated Responsible AI Evaluator and application-level safeguards that operate independently of the language model.

### Responsible AI principles

The Responsible AI Evaluator considers six areas of responsible AI, as applicable to the investigation.

| Principle | Considerations |
| --- | --- |
| Privacy and Security | Data handling, information disclosure, and risks associated with generated code. |
| Fairness | Selection bias, sampling bias, representation, and potential systematic differences across populations. |
| Explainability | Whether the statistical methodology, model behavior, and experimental results can be reasonably explained. |
| Robustness | Missing data, validation strategies, uncertainty, data leakage, and the reliability of experimental findings. |
| Transparency | Documentation of assumptions, data sources, methodological decisions, and limitations. |
| Governance | Adherence to the approved research scope, user decisions, and established application safeguards. |

### Responsible AI evaluation

The Responsible AI Evaluator is incorporated at three points throughout the research workflow:

**Evidence and data**

Evaluates the quality, provenance, suitability, and potential biases of the collected research and datasets before methodology development.

**Methodology**

Evaluates the proposed statistical methodology, including potential biases, data leakage, validation strategies, model interpretability, and methodological limitations before user approval.

**Results**

Evaluates the experimental findings, their interpretation, potential limitations, and whether the conclusions are supported by the actual results.

The evaluator receives relevant information from the application's shared state. Its assessments are returned as structured responses that can inform the orchestrator's routing decisions.

Issues identified during an evaluation can cause the workflow to return to an earlier phase for correction.

### Application safeguards

Responsible AI is also addressed through safeguards implemented at the application level:

- Human approval of the research plan and statistical methodology.
- Independent evaluation of research, methodology, generated code, and experimental results.
- Validation of generated code before execution.
- Isolated execution without access to API credentials or external networks.
- Verification of actual experimental outputs before results evaluation.
- Documentation of data sources, methodological decisions, and experimental limitations.
- Bounded correction loops and a shared API request budget.

These safeguards are intended to reduce the risks associated with autonomous research and code generation. They do not guarantee that the application produces statistically valid, unbiased, or entirely accurate findings.

Human review remains an important part of the research process.

## Security

The application generates and executes Python code using LLMs. Because generated code cannot be assumed to be safe, the application implements multiple layers of security to restrict what generated programs can access and execute.

### Execution isolation

Each experiment runs in its own Python virtual environment under a separate macOS sandbox.

The virtual environment isolates Python dependencies, while the sandbox enforces operating system-level security restrictions.

Generated Python code is restricted to:

- Reading the datasets and files required for the experiment.
- Accessing the Python runtime and installed dependencies.
- Writing outputs within the experiment's designated directory.

The execution policy is designed to prevent generated Python code from:

- Accessing personal files outside its permitted environment.
- Accessing API credentials or sensitive environment variables.
- Making external network requests.
- Modifying the application source code or other experiments.

Dependency installation occurs in a separately confined environment with network access. Network access is disabled during experiment execution.

### Pre-execution validation

Before generated Python code is executed, the application performs several checks:

- Python syntax and code quality validation.
- Static security analysis.
- Verification of approved methodology and implementation digests.
- Verification of dataset integrity using checksums.
- Compatibility validation against installed dependencies.

If the Python Developer modifies the implementation during a repair attempt, the revised code must undergo validation again before execution.

### API credentials

The application retrieves the OpenAI API key from the `OPENAI_API_KEY` environment variable.

The key is not hardcoded into the application or passed to generated experiment processes.

Diagnostic reports are designed to redact known credentials and sensitive information. Users should still review diagnostic reports before sharing them.

### Security configuration and compatibility

The application currently supports macOS for isolated experiment execution.

The trusted launcher performs confinement checks during startup to verify that the required application and experiment security restrictions can be established. Experiment processes are launched under a separate macOS sandbox rather than attempting to initialize a nested sandbox within Streamlit.

If confinement cannot be established, the application intentionally blocks execution rather than running generated Python code without security restrictions.

Users may encounter compatibility issues depending on their operating system version or device configuration. These restrictions are intentional and are not intended to be bypassed through application settings or environment variables.

### Security limitations

Static analysis, independent LLM evaluations, and sandbox confinement provide complementary layers of protection.

The confinement probes are minimum security checks rather than a formal security audit. These mechanisms reduce the risks associated with autonomous code generation and execution but do not guarantee that all potential security risks have been eliminated.

## Experiment Tracking

Each research question submitted to the application is associated with an experiment.

Every experiment is assigned a unique 32-character UUID and maintains its own datasets, implementation, Python environment, experimental results, and research report.

### Researcher interface

The Streamlit Researcher interface allows the user to monitor an experiment as it progresses through the seven phases of the research workflow.

Each phase displays its current status, allowing the user to distinguish between completed, active, pending, and failed phases.

The experiment interface is organized into four tabs:

| Tab | Description |
| --- | --- |
| Overview | Displays the current experiment, workflow progress, and available research and experimental outputs. |
| Log | Provides a chronological record of agent activity, workflow transitions, evaluations, and correction attempts. |
| Diagnostics | Provides technical information about the experiment, including validation results and API request usage. |
| Errors | Displays errors encountered during the investigation and provides diagnostic information for troubleshooting. |

As an experiment progresses, the user can inspect the research plan, literature findings, selected datasets, statistical methodology, generated Python code, experimental results, figures, and final research report.

Experiment outputs are stored locally and can be inspected directly through the application.

### Experiment directory structure

Each experiment has its own directory. A completed experiment may contain the following files:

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

| File or Directory | Description |
| --- | --- |
| `.venv/` | Independent Python environment containing the experiment's dependencies. |
| `data/` | Datasets retrieved for the investigation. |
| `experiment.py` | Generated Python implementation of the approved statistical methodology. |
| `experiment.md` | Final research report. |
| `requirements.txt` | Python dependencies required by the generated experiment. |
| `data_manifest.json` | Dataset information, source URLs, and checksums. |
| `metadata.json` | Information associated with the experiment. |
| `metrics.json` | Statistical metrics computed during execution. |
| `results.csv` | Tabular experimental results, when generated. |
| `figures/` | Figures and visualizations generated during execution, when applicable. |

The available files depend on the experiment's progress and statistical methodology. An unsuccessful experiment may not contain all output files.

### Checkpointing and recovery

The application uses LangGraph checkpointing to preserve experiment state across application restarts.

Checkpoints and activity logs are stored locally in a protected `.checkpoints/` directory.

Checkpointing preserves information such as:

- Research plans and collected evidence.
- Dataset selections and statistical methodologies.
- User feedback and approval decisions.
- Agent evaluations and correction history.
- RAG embeddings.
- Workflow correction counters.
- API request counts and remaining request budget.

Interrupted experiments with compatible checkpoints can be resumed using Continue without necessarily repeating completed phases of the research workflow. An unfinished operation may be repeated.

A compatible experiment blocked during execution can also be retried when the required execution conditions have been restored.

Experiments created before checkpointing or incompatible workflow changes may require a new investigation.

### Reproducibility and transparency

Experiment tracking is intended to make the research process transparent and reproducible.

By retaining the datasets, generated implementation, dependency requirements, methodology, and actual experimental results, the user can inspect how the application arrived at its findings.

Dataset source URLs and checksums provide additional information about the provenance and integrity of the data used during an investigation.

The activity log provides a record of how agents interacted, why revisions were requested, and how errors were handled.

Failed experiments are retained for inspection and troubleshooting. The application does not substitute invented results for unsuccessful statistical computations.

## Workflow Correction Limits

Because the application contains multiple feedback loops, correction limits are used to prevent agents from indefinitely repeating unsuccessful operations.

Each experiment has a shared budget of 100 OpenAI API requests and a workflow backstop of 120 graph transitions.

Research and data discovery allow up to three attempts. Methodology revisions, implementation repairs, and report corrections have separate bounded correction limits.

Correction counters are cumulative across user decisions and compatible checkpoint restoration.

### Data and methodology corrections

Missing data is distinguished according to its importance to the proposed methodology:

- **Essential data:** Required to conduct the investigation as designed. Missing essential data can return the workflow to data discovery.
- **Beneficial data:** Improves the investigation but is not necessarily required.
- **Optional data:** May provide additional insights but does not prevent the investigation from proceeding.

Predictive methodologies distinguish identifiers, predictors, and outcomes. They also specify eligibility criteria, information alignment, missing-data handling, validation strategies, and baselines.

### Implementation corrections

The implementation repair loop uses information from code reviews, compatibility checks, runtime exceptions, and output validation to inform subsequent repair attempts.

The application can request targeted source-code edits or complete implementation regeneration. Previously failed or unchanged implementations are rejected rather than repeatedly executed without meaningful corrections.

All revised implementations remain subject to independent review and security validation.

If correction limits or the API request budget are exhausted, the application reports the investigation as unsuccessful.

## API Timeouts and Recovery

Different operations use different network read timeouts based on their expected complexity.

| Operation | Read Timeout |
| --- | --- |
| Search and selection | 60 seconds |
| Planning and literature evaluation | 120 seconds |
| Methodology and independent experiment reviews | 180 seconds |
| Implementation and report writing | 240 seconds |
| Embeddings | 120 seconds |
| Web discovery | 90 seconds |

These are network read timeouts rather than guaranteed wall-clock deadlines.

SDK retries are disabled. Agent requests receive at most one application-level retry for applicable transient failures or invalid structured responses. All attempts consume the shared request budget.

Methodology generation is divided into two structured operations: development of the statistical design and mapping of the design's variables to verified datasets.

Validated intermediate outputs are saved in the trusted checkpoint directory. Agent context is compacted where appropriate to retain relevant information, such as verified dataset schemas, missingness, coverage, and join diagnostics, without repeatedly including redundant retrieval records.

Request logs include operational information such as the response schema, configured timeout, context character count, and elapsed time.

If a transient failure prevents an investigation from proceeding, the application can mark the experiment as blocked. When a compatible checkpoint and pending operation are available, the user can attempt to continue the investigation.

The saved request count and correction limits remain in force.
