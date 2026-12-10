# Baseball Research

Baseball Research is a multi-agent application that uses generative AI to conduct baseball research and statistical experiments. Given a research question, the application reviews existing literature, collects relevant data, develops a statistical methodology, generates and executes Python code, and evaluates the experimental results.

The goal is to automate much of the research process while allowing the user to provide feedback and make decisions at important points throughout an investigation. The application uses ten specialized agents, each responsible for a different part of the research process.

## Table of Contents

- [Demonstration Video](#demonstration-video)
- [How to Run the Application](#how-to-run-the-application)
- [How It Works](#how-it-works)
- [Orchestration](#orchestration)
- [Responsible AI](#responsible-ai)
- [Security](#security)
- [Experiment Tracking](#experiment-tracking)
- [Workflow Limits and Recovery](#workflow-limits-and-recovery)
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

The application requires an OpenAI API key.

The application currently supports macOS for isolated experiment execution. See [Security](#security) for additional information.

## How It Works

The application divides the research process into seven phases. Each phase involves one or more agents with specific responsibilities. The workflow is not strictly sequential, as user feedback, independent evaluations, missing data, and execution errors can cause the application to revisit earlier phases.

### 1. Planning

The Research Planner analyzes the user's research question and develops a research plan. The plan establishes the research objectives, assumptions, and proposed approach to the investigation.

The user can approve the plan or provide feedback before research begins.

### 2. Research

The Literature Researcher searches for existing academic literature and other relevant research.

The application uses retrieval-augmented generation (RAG) to incorporate information from collected research into agent responses. Research content is embedded, and cosine similarity is used to retrieve information relevant to the investigation.

The Research Evaluator assesses the relevance and sufficiency of the collected research and can request additional research when necessary.

### 3. Data

The Data Researcher identifies and retrieves publicly available datasets that can be used to investigate the research question.

The application inspects the datasets to understand their available variables, data types, missing values, historical coverage, and potential join keys.

The Responsible AI Evaluator reviews the collected evidence and data before methodology development.

### 4. Methodology

The Data Scientist develops a statistical methodology based on the research findings and available datasets. Depending on the investigation, this includes:

- Establishing hypotheses.
- Selecting variables and defining the population of interest.
- Developing data processing and feature engineering procedures.
- Selecting statistical or machine learning models.
- Establishing validation strategies, baselines, and evaluation metrics.
- Identifying assumptions and limitations.

The Experiment Evaluator and Responsible AI Evaluator independently review the methodology. If essential data is missing, the workflow can return to the Data phase.

The user reviews and approves the methodology before implementation begins.

### 5. Development

The Python Developer generates a Python program that implements the approved methodology and identifies its required dependencies.

The Experiment Evaluator reviews the implementation, and the application performs additional syntax, code quality, compatibility, and security checks.

Issues identified during these reviews can be returned to the Python Developer for correction.

### 6. Execution

The generated Python program is executed locally in an isolated environment. Each experiment has its own Python environment, datasets, and output files.

If an error occurs, the application provides the Python Developer with the error and relevant diagnostic information. The developer attempts to correct the implementation through targeted code changes or complete code regeneration.

The revised implementation is validated before another execution attempt. This repair loop allows the application to address errors without repeating the entire research process.

### 7. Evaluation

The Results Evaluator analyzes the actual experimental results in the context of the original research questions and hypotheses.

The Responsible AI Evaluator considers potential biases, limitations, robustness, and the interpretation of the findings.

The Research Writer combines the literature, methodology, experimental results, and evaluations into a final research report. The report undergoes a final audit before the experiment is marked as complete.

## Orchestration

The application uses LangChain to interact with language models and LangGraph to coordinate agents throughout the research process.

Agents communicate through shared state managed by a central orchestrator. This state contains the research question, collected evidence, dataset information, methodology, generated code, evaluation results, user feedback, and execution errors.

The orchestrator determines which agent should act next based on the current state of the investigation.

### Workflow

Solid arrows represent the primary workflow, while dashed arrows represent feedback and correction loops.

```mermaid
flowchart TD
    User([Research Question]) --> Planner[Research Planner]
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
    Evaluator --> Safety[Quality and Security Validation]

    Safety --> Execution[Local Execution]
    Execution -->|Verified outputs| Results[Results Evaluator]
    Execution -->|Confinement failure| Blocked([Blocked])

    Results --> Responsible[Responsible AI: Results]
    Responsible --> Writer[Research Writer]
    Writer --> ReportAudit[Final Report Audit]
    ReportAudit --> Output([Research Report and Experiment Files])

    PlanApproval -. User feedback .-> Planner
    Research -. Additional research .-> Literature
    EvidenceAudit -. Data correction .-> Data
    EvidenceAudit -. Evidence correction .-> Literature
    Scientist -. Missing essential data .-> Data
    DesignReview -. Methodology revision .-> Scientist
    MethodAudit -. Methodology revision .-> Scientist
    Approval -. User feedback .-> Scientist
    Evaluator -. Code revision .-> Developer
    Safety -. Code correction .-> Developer
    Execution -. Execution repair .-> Developer
    ReportAudit -. Report revision .-> Writer
```

### Agents

| Agent | Responsibility |
| --- | --- |
| Research Planner | Develops the research plan. |
| Literature Researcher | Identifies and retrieves relevant research. |
| Research Evaluator | Assesses the collected research. |
| Data Researcher | Identifies and retrieves relevant datasets. |
| Data Scientist | Develops the statistical methodology. |
| Python Developer | Implements the methodology and repairs generated code. |
| Experiment Evaluator | Reviews the methodology and implementation. |
| Results Evaluator | Evaluates experimental results. |
| Responsible AI Evaluator | Assesses responsible AI considerations. |
| Research Writer | Produces the final research report. |

Some agents participate at multiple points throughout the workflow. For example, the Experiment Evaluator reviews both the statistical methodology and its implementation.

### Research and data sources

The application uses public academic indexes and optionally OpenAI web search to discover research and datasets.

Candidate research sources are screened before retrieval, and datasets are inspected before being incorporated into a methodology. Access to full-text research and downloadable datasets depends on provider availability.

### Structured responses

Agents return structured responses that are validated against response-specific schemas. This allows the orchestrator to interpret agent outputs and make routing decisions.

Invalid structured responses receive bounded retries, and successfully validated intermediate results are retained where possible to avoid repeating completed work.

## Responsible AI

Responsible AI considerations are integrated throughout the research workflow through a dedicated Responsible AI Evaluator and application-level safeguards.

### Responsible AI principles

The Responsible AI Evaluator considers six areas, as applicable to the investigation:

| Principle | Considerations |
| --- | --- |
| Privacy and Security | Appropriate data handling, information disclosure, and risks associated with generated code. |
| Fairness | Selection bias, sampling bias, and representation. |
| Explainability | Interpretability of the methodology, models, and experimental findings. |
| Robustness | Missing data, validation strategies, uncertainty, and data leakage. |
| Transparency | Documentation of data sources, assumptions, decisions, and limitations. |
| Governance | Adherence to the approved research scope and application safeguards. |

### Evaluator configuration

The Responsible AI Evaluator is incorporated at three points throughout the workflow:

1. **Evidence and data:** Evaluates the quality, provenance, suitability, and potential biases of collected research and datasets.
2. **Methodology:** Evaluates the proposed statistical approach, including validation, interpretability, and potential methodological issues.
3. **Results:** Evaluates the interpretation of experimental findings, limitations, and whether conclusions are supported by the actual results.

The evaluator receives relevant information from the application's shared state and returns structured assessments that inform the orchestrator's routing decisions.

### Application safeguards

Responsible AI is also addressed through safeguards implemented independently of the language model:

- Human approval of the research plan and methodology.
- Independent reviews of research, methodology, code, and results.
- Validation and isolated execution of generated code.
- Verification of experimental outputs and report citations.
- Documentation of data sources and methodological decisions.
- Bounded correction loops and API request limits.

These safeguards reduce the risks associated with autonomous research but do not guarantee statistically valid, unbiased, or entirely accurate findings. Human review remains important.

## Security

Because the application autonomously generates and executes Python code, multiple layers of security are used to restrict what generated programs can access.

### Execution isolation

Each experiment runs in its own Python virtual environment under a separate macOS sandbox.

The virtual environment isolates Python dependencies, while the sandbox enforces operating system-level security restrictions.

Generated code is restricted to:

- Reading permitted experiment datasets and files.
- Accessing the Python runtime and installed dependencies.
- Writing outputs within the experiment's designated directory.

The execution policy is designed to prevent generated code from accessing personal files, API credentials, external networks, application source code, and other experiments.

Dependency installation occurs in a separately confined environment with network access. Network access is disabled during experiment execution.

### Code validation

Before execution, generated implementations undergo:

- Python syntax and code quality validation.
- Static security analysis.
- Methodology and implementation approval verification.
- Dataset integrity verification using checksums.
- Library compatibility validation.

Revised implementations must undergo validation again before execution.

### API credentials

The OpenAI API key is retrieved from the `OPENAI_API_KEY` environment variable. It is not hardcoded into the application or passed to generated experiment processes.

Diagnostic reports are designed to redact known credentials and sensitive information. Users should review diagnostic reports before sharing them.

### Compatibility and limitations

The trusted launcher performs confinement checks during startup. If the required security restrictions cannot be established, execution is intentionally blocked.

Compatibility may vary depending on the macOS version and device configuration. Security restrictions are not intended to be bypassed through application settings or environment variables.

These mechanisms reduce security risks but do not constitute a formal security audit.

## Experiment Tracking

Each experiment is assigned a unique 32-character UUID and maintains its own datasets, Python environment, generated implementation, and experimental outputs.

### Researcher interface

The Streamlit interface allows the user to monitor an investigation as it progresses through the seven phases of the research workflow.

Each phase displays its current status, including whether it is completed, active, pending, or failed.

The experiment interface is organized into four tabs:

| Tab | Description |
| --- | --- |
| Overview | Displays experiment progress and available research outputs. |
| Log | Displays agent activity, workflow transitions, and correction attempts. |
| Diagnostics | Displays technical information, validation results, and API request usage. |
| Errors | Displays errors and diagnostic reports for troubleshooting. |

Users can inspect research findings, datasets, statistical methodologies, generated code, experimental results, figures, and final research reports directly through the application.

### Experiment directory structure

All experiment files are stored locally. A completed experiment may contain the following files:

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
| `.venv/` | Independent Python environment for the experiment. |
| `data/` | Datasets retrieved for the investigation. |
| `experiment.py` | Generated Python implementation. |
| `experiment.md` | Final research report. |
| `requirements.txt` | Experiment dependencies. |
| `data_manifest.json` | Dataset information, source URLs, and checksums. |
| `metadata.json` | Experiment metadata. |
| `metrics.json` | Actual computed statistical metrics. |
| `results.csv` | Tabular experimental results, when generated. |
| `figures/` | Generated figures and visualizations, when applicable. |

The available files depend on the methodology and the experiment's progress.

### Checkpointing

The application uses LangGraph checkpointing to preserve experiment state across application restarts.

Checkpoints and activity logs are stored locally in a protected `.checkpoints/` directory.

Saved state includes research findings, dataset selections, methodology, user decisions, agent evaluations, RAG embeddings, correction counters, and API request usage.

Interrupted experiments with compatible checkpoints can be resumed using Continue. An unfinished operation may be repeated, and incompatible checkpoints may require a new experiment.

### Reproducibility

Retaining datasets, generated implementations, dependency requirements, methodologies, and actual results allows users to inspect how the application arrived at its findings.

Dataset source URLs and checksums provide additional information about data provenance and integrity.

Failed experiments are retained for troubleshooting. The application does not substitute invented results for unsuccessful statistical computations.

## Workflow Limits and Recovery

The application uses bounded correction loops to prevent agents from indefinitely repeating unsuccessful operations.

### Correction limits

- Maximum of 100 OpenAI API requests per experiment.
- Maximum of 120 workflow transitions.
- Up to three research and data discovery attempts.
- Separate bounded limits for methodology, implementation, and report corrections.

Correction counters and API request counts are preserved across compatible checkpoint restoration.

Missing data is classified as essential, beneficial, or optional. Essential missing data can return the workflow to data discovery, while beneficial and optional data remain nonblocking.

Implementation repairs use information from code reviews, library compatibility checks, runtime exceptions, and output validation. Previously failed or unchanged implementations are rejected rather than repeatedly executed without meaningful changes.

### API timeouts

| Operation | Network Read Timeout |
| --- | --- |
| Search and selection | 60 seconds |
| Planning and literature evaluation | 120 seconds |
| Methodology and experiment reviews | 180 seconds |
| Implementation and report writing | 240 seconds |
| Embeddings | 120 seconds |
| Web discovery | 90 seconds |

These are network read timeouts rather than guaranteed wall-clock deadlines.

SDK retries are disabled. Applicable transient failures and invalid structured responses receive at most one application-level retry. All attempts consume the shared request budget.

### Failure recovery

Validated intermediate outputs are saved in the checkpoint directory. Methodology generation is divided into statistical design and dataset mapping operations to reduce unnecessary repetition.

Agent context is compacted where appropriate while retaining verified dataset schemas, missingness, coverage, and other relevant information.

When a compatible checkpoint and pending operation are available, an interrupted investigation can be resumed without restarting the entire workflow.

If correction limits are exhausted or required security conditions cannot be established, the application explicitly reports the unsuccessful or blocked investigation.
