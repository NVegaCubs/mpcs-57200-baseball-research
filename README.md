# Baseball Research

Baseball Research is a multi-agent application that uses
generative AI to conduct baseball research and statistical
experiments. Given a research question, the application
reviews existing literature, collects relevant data, develops
a statistical methodology, generates and executes Python code,
and produces a research report based on the experimental results.

The application is designed to automate much of the research
process while allowing the user to provide feedback and make
decisions at important points throughout an investigation.
Rather than relying on a single LLM to conduct the entire
investigation, the application uses ten specialized agents
with different responsibilities.

## How it works

The application uses LangChain and LangGraph to implement
and orchestrate agents throughout seven phases of the research
process. Agents communicate through shared state, and
transitions between agents depend on user feedback,
independent evaluations, and experimental results.

```mermaid
flowchart TD
    User([Research Question]) --> P

    subgraph P[1. Planning]
        Planner[Research Planner]
    end

    subgraph R[2. Research]
        Literature[Literature Researcher] <--> RAG[(RAG)]
        Literature --> Research[Research Evaluator]
        Research -. Additional research .-> Literature
    end

    subgraph D[3. Data]
        Data[Data Researcher] --> Evidence[Responsible AI Evaluator]
        Evidence -. Revision .-> Data
    end

    subgraph M[4. Methodology]
        Scientist[Data Scientist] --> Design[Experiment Evaluator]
        Design --> Audit[Responsible AI Evaluator]
        Audit --> Approval[User Approval]
        Design -. Revision .-> Scientist
        Audit -. Revision .-> Scientist
    end

    subgraph C[5. Development]
        Developer[Python Developer] --> Review[Experiment Evaluator]
        Review --> Safety[Quality and Safety Checks]
        Review -. Revision .-> Developer
    end

    subgraph E[6. Execution]
        Execute[Isolated Python Execution]
        Validate[Output Validation]
        Execute --> Validate
    end

    subgraph V[7. Evaluation]
        Results[Results Evaluator] --> Responsible[Responsible AI Evaluator]
        Responsible --> Writer[Research Writer]
        Writer --> Final[Final Report Audit]
    end

    P --> R --> D --> M --> C --> E --> V

    Validate -. Execution repair .-> Developer
    Execute -. Execution repair .-> Developer
    Evidence -. Additional evidence .-> Literature
    Scientist -. Essential missing data .-> Data
    Execute -->|Confinement failure| Blocked([Blocked])

    V --> Output([Research Report and Experiment Files])
```

### 1. Planning

The Research Planner analyzes the user's question and develops
a research plan. The plan identifies research objectives, more
specific research questions, assumptions, and a general approach
to the investigation. The user can approve the plan or provide
feedback before research begins.

### 2. Research

The Literature Researcher searches for academic literature and
other relevant research. Retrieval-augmented generation (RAG)
is used to retrieve relevant information from the collected
sources. The Research Evaluator independently assesses the
relevance and sufficiency of the research and can request
additional research when necessary.

### 3. Data

The Data Researcher identifies and retrieves publicly available
datasets that can be used to answer the research question.
The application inspects each dataset to understand its
available variables, data types, missing values, and historical
coverage. The Responsible AI Evaluator reviews the collected
evidence and data before methodology development.

### 4. Methodology

The Data Scientist develops a statistical methodology based
on the research findings and available data. This includes
selecting variables, establishing hypotheses, selecting
statistical models, and determining how the experiment will
be evaluated. The Experiment Evaluator and Responsible AI
Evaluator independently review the methodology before it is
presented to the user for approval.

### 5. Development

The Python Developer generates a Python program that implements
the approved methodology and identifies the dependencies
required to execute it. The Experiment Evaluator reviews the
implementation, and the application performs additional code
quality and security checks before execution.

### 6. Execution

The generated Python program is executed locally in an isolated
environment. If an error occurs during execution or output
validation, the application passes the error and relevant
diagnostic information back to the Python Developer. The
developer attempts to correct the implementation, which is
then revalidated before another execution attempt. Corrections
are bounded by the application's repair limits and API request
budget.

### 7. Evaluation

The Results Evaluator analyzes the experimental results and
determines how they relate to the original research questions
and hypotheses. The Responsible AI Evaluator assesses potential
biases, limitations, robustness, and the interpretation of the
results. The Research Writer combines the literature,
methodology, results, and evaluations into a final research
report, which undergoes a final audit.

Throughout the investigation, the user can inspect the
application's progress, agent outputs, generated code, and
available experiment files through the Streamlit interface.