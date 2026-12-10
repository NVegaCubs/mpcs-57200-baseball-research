# Baseball Research

Baseball Research is a multi-agent application that uses generative AI to conduct baseball research and statistical experiments. Given a research question, the application reviews existing literature, collects relevant data, develops a statistical methodology, generates and executes Python code, and evaluates the experimental results.

The goal of the application is to automate much of the research process while allowing the user to provide feedback and make decisions at important points throughout an investigation. The application uses ten specialized agents, each responsible for a different part of the research process.

## How to run the application

On Mac:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir -r requirements.txt
export OPENAI_API_KEY="api-key"
python run.py
```

## How it works

The application divides the research process into seven phases.
Each phase has a specific objective and involves one or more
agents. The workflow is not strictly sequential, as user
feedback, independent evaluations, and execution errors can
cause the application to revisit earlier phases.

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

The Research Planner analyzes the user's research question
and develops a research plan. The plan outlines the objectives,
research questions, assumptions, and proposed approach to the
investigation. The user can review the plan and provide feedback
before research begins.

### 2. Research

The Literature Researcher searches for existing academic
literature and other relevant research. The application uses
retrieval-augmented generation (RAG) and cosine similarity to
retrieve relevant information from the collected research.

The Research Evaluator assesses the relevance and sufficiency
of the research. If the research is insufficient, the
Literature Researcher can conduct additional searches.

### 3. Data

The Data Researcher searches for publicly available datasets
that can be used to investigate the research question. The
application retrieves and inspects the datasets to understand
their available variables, data types, missing values, and
historical coverage.

The Responsible AI Evaluator reviews the collected evidence
and data. If issues are identified, the workflow can return
to the Research or Data phase.

### 4. Methodology

The Data Scientist develops a statistical methodology based
on the research findings and available datasets. This includes
establishing hypotheses, selecting variables and statistical
models, determining how the data should be processed, and
defining how the results will be evaluated.

The Experiment Evaluator and Responsible AI Evaluator
independently review the methodology. If additional essential
data is required, the workflow can return to the Data phase.

The user reviews the proposed methodology and can approve it
or request changes before implementation begins.

### 5. Development

The Python Developer generates a Python program that
implements the approved methodology and identifies the
dependencies required to execute it.

The Experiment Evaluator reviews the implementation to
determine whether it follows the approved methodology.
The application also performs code quality, compatibility,
and security checks. Issues identified during these reviews
can be returned to the Python Developer for correction.

### 6. Execution

The generated Python program is executed locally in an
isolated environment. Each experiment has its own Python
environment, datasets, and output files.

If the application encounters an error during execution or
output validation, the error and diagnostic information are
passed back to the Python Developer. The developer attempts
to correct the implementation, which is then reviewed and
validated before another execution attempt.

This repair loop allows the application to address
implementation errors without repeating the entire research
process. Repair attempts are subject to bounded correction
limits and the application's API request budget.

### 7. Evaluation

The Results Evaluator analyzes the experimental results
and determines how they relate to the original research
questions and hypotheses.

The Responsible AI Evaluator assesses the interpretation
of the results, potential biases, robustness, limitations,
and other responsible AI considerations.

The Research Writer combines the research findings,
methodology, experimental results, and evaluations into
a final research report. The report undergoes a final
audit and can be revised if issues are identified.

Throughout the investigation, the user can follow the
application's progress and inspect the research findings,
datasets, generated Python code, experimental results,
figures, and diagnostic information through the Streamlit
interface.

## Responsible AI

Responsible AI considerations are integrated throughout the
research workflow rather than being addressed only after an
experiment has been completed.

The application uses a dedicated Responsible AI Evaluator
that independently assesses the work performed by other
agents. The evaluator considers six areas of responsible AI:

- **Privacy and security:** Whether data is obtained and
  handled appropriately and whether the proposed experiment
  introduces unnecessary privacy or security risks.
- **Fairness:** Whether the data, sampling decisions, or
  statistical methodology introduce potential biases.
- **Explainability:** Whether the methodology, model behavior,
  and experimental findings can be reasonably explained.
- **Robustness:** Whether the methodology adequately addresses
  missing data, validation, uncertainty, and the reliability
  of the experimental results.
- **Transparency:** Whether assumptions, data sources,
  methodological decisions, and limitations are documented.
- **Governance:** Whether the investigation follows the
  approved research scope and established application
  safeguards.

### Responsible AI evaluation

The Responsible AI Evaluator is incorporated at three points
throughout the research workflow:

1. **Evidence and data:** Evaluates the quality, provenance,
   suitability, and potential biases of the collected
   research and datasets before methodology development.

2. **Methodology:** Evaluates the proposed statistical
   methodology, including potential biases, data leakage,
   validation strategies, model interpretability, and
   methodological limitations before user approval.

3. **Results:** Evaluates the experimental findings, their
   interpretation, potential limitations, and whether the
   conclusions are supported by the actual results.

The evaluator receives the relevant information from the
application's shared state. Its assessments are returned as
structured responses that can inform the orchestrator's
routing decisions. Issues identified during an evaluation
can cause the workflow to return to an earlier phase for
correction.

### Application safeguards

Responsible AI is also addressed through safeguards that
are implemented independently of the LLM:

- Human approval of the research plan and statistical
  methodology.
- Independent evaluation of research, methodology, generated
  code, and experimental results.
- Local execution of generated Python code in an isolated
  environment without network access or API credentials.
- Code quality, library compatibility, and security
  validation before execution.
- Verification of actual experimental outputs before
  results evaluation and report generation.
- Documentation of data sources, dataset checksums,
  methodological decisions, and experimental limitations.
- Bounded correction loops and a maximum of 100 OpenAI
  API requests per experiment.

These safeguards are intended to reduce the risks associated
with autonomous research and code generation. They do not
guarantee that the application produces statistically valid,
unbiased, or entirely accurate findings. Human review remains
an important part of the research process.