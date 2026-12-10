# Baseball Research

Baseball Research is a multi-agent application that uses generative AI to conduct baseball research and statistical experiments. Given a research question, the application reviews existing literature, collects relevant data, develops a statistical methodology, generates and executes Python code, and evaluates the experimental results.

The goal is to automate much of the research process while allowing the user to provide feedback and make decisions at important points throughout an investigation. The application uses ten specialized agents, each responsible for a different part of the research process.

## Table of Contents

- [Demonstration Video](#demonstration-video)
- [How to Run the Application](#how-to-run-the-application)
- [Project Overview](#project-overview)
- [How the Application Works](#how-the-application-works)
- [Design Decisions](#design-decisions)
- [Paths Not Taken](#paths-not-taken)
- [Limitations](#limitations)
- [Challenges](#challenges)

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

## Project Overview

My project is an application that allows a user to input a baseball research question, with the output being a statistical experiment with results. For example, if a user submitted the following research question:

“I want to investigate which advanced pitching statistics are most predictive of a starting pitcher's ERA in the following season”

The application would conduct an experiment to determine which statistics are most predictive of a starting pitcher’s ERA and display results.

One of my main goals when developing this application was to make it generalizable to a wide range of baseball research questions. Achieving this goal was by far the most challenging part of this project, given how broad the scope of baseball research can be. Another difficulty was that different baseball research questions can require different datasets, statistical methodologies, and approaches to evaluating results. I wanted the application to be able to determine what data was needed, how to conduct the experiment, and how to evaluate the results based on the research question submitted by the user.

In order to accomplish this goal, the project uses LangChain and LangGraph. The app uses ten agents, each with a specific set of responsibilities to be invoked throughout the process.  The ten agents work in conjunction to conduct research, collect data, develop a statistical methodology, generate and execute Python code pertaining to the experiment, and evaluate the results. Throughout this process, the agents will evaluate the work of other agents, provide feedback, and request revisions. There are also points in which the user can provide feedback to ensure that the experiment is being guided in the right and intended direction.

I was inspired to create this project based on ongoing developments at my place of work. We have been recently creating an internal RAG for all of our documents that stakeholders can quickly use. We do not have an experimental tool that allows a user to run experiments, but would like to do so in the future. I am thinking about potentially pointing them at this repo!

## How the Application Works

As said above, the app uses ten agents that work in conjunction with each other. Below is an overview of each agent, its responsibilities, and how that agent interacts with other agents in the workflow.

1. **Research Planner**
   1. Analyzes the baseball research question that was submitted by the user.
   2. Develops a research plan that outlines the objectives, assumptions, and proposed approach
   3. Prompts the user to approve the research plan and/or provide feedback that can be used to create a new plan
2. **Literature Researcher**
   1. Searches for existing baseball academic papers and other relevant sources that are related to the research question
   2. Retrieves those papers and sources and then embeds the research to construct a RAG corpus.
   3. It then uses cosine similarity to extract relevant info from the collected research
3. **Research Evaluator**
   1. Evaluates the relevance, quality, and scope of the research that was retrieved in the previous agent
   2. If the Evaluator determines more research is needed, then it will return to the Literature Researcher agent.
4. **Data Researcher**
   1. Searches for public datasets relevant to the research question
   2. Inspects the datasets to inspect the scope of the data
   3. Determines whether the datasets can support the research question
   4. The datasets undergo an independent Responsible AI evaluation
5. **Data Scientist**
   1. Develops a methodology based on the research question, sources, and available datasets.
   2. Determines the hypothesis, features, stat models, adn evaluation metrics
   3. If essential data is deemed to be missing, then it can return to the Data Researcher.
6. **Experiment Evaluator**
   1. Evaluates the proposed methodology that the Data Scientist agent came up with. The Evaluator agent will also later evaluate the Python code that the Python developer agent will develop in the next step.
   2. Found issues are returned to either the Data Scientist or Python Developer for correction.
   3. The proposed methodology undergoes an additional Responsible AI evaluation.
   4. The user is prompted for feedback on the proposed methodology before any code is written
7. **Python Developer**
   1. Generates Python Code that implements the methodology that the Data Scientist and Evaluator agent finalized on.
   2. Handles the python dependencies required to run the experiment locally
   3. Makes updates to the generated based on feedback from the Evaluator agent
8. **Results Evaluator**
   1. Evaluates the statistical results and findings that were produced during the experiment execution
   2. Determines how the results are related to the original research question posed by the user
   3. Identifies limitations of the experiment and determines what conclusions can be drawn from the results
9. **Responsible AI Evaluator**
   1. This Agent is invoked at three different points throughout the workflow
   2. Evaluates the experiment based on the 6 principles of responsible AI that we discussed in lecture
   3. Provides feedback on any identified issues, which can cause the workflow to go the previous agent for a correction
10. **Research Writer**
    1. Use the information collected throughout the experiment to general a final report that is easy for a human to read
    2. Tell the user how the results related to the original research question and include references to any relevant sources that were used throughout the experiments
11. **Results**
    1. The results are displayed to the user at the end of workflow

## Design Decisions

### Repair and Feedback Loops

In class, I really liked the idea of repair and feedback loops and wanted to implement that design within my application. I felt that the concept of feedback and repair loops paired nicely with LangGraph and its ability to implement conditional logic between agents. I felt that an application specifically for research experiments would benefit greatly from both agent and human feedback.

There are many points throughout an experiment where additional research, data, or changes to the methodology may be needed. Rather than having the agents run in a strictly sequential manner, I wanted to give the agents the ability to return to previous agents when necessary.

### Multi Agent Architecture

A clear design decision was to have multiple agents working together instead of having one agent responsible for everything. One of the reasons I chose this approach was that I wanted to separate the responsibilities of conducting the research and evaluating the research and not overload one agents context window. .

### Dynamic RAG

Another design decision was to dynamically construct the RAG corpus based on the research question rather than predefining the corpus. The main motivation behind this was that the research that is specific and useful for one experiment could be entirely different from the research that would be useful for another experiment. I felt that making the application dynamic and useful across a wide range of research questions was a good approach.

### Response AI

### Experiment Tracking and Checkpointing

Experiment tracking and checkpointing were other design decisions I made. I wanted it to be very easy to track experiments, and initially, I did not have an easy way to track all of my experiments.

It was annoying when an experiment would fail and I would have to restart the entire experiment from scratch, particularly when multiple agents had already successfully completed their tasks in the chain. I implemented checkpointing so that I could continue an experiment without needed to repeat all of the work done by previous agents.

I also wanted the ability to easily load previous experiments and view their results, generated code, error logs, and other relevant artifacts.

### Security

One of my main concerns when developing this application was allowing an LLM to generate Python code that would then be executed locally on a user's computer. I was worried that the LLM would look at other files on that user’s computer. I was using my work laptop for all of this and did not want a non work LLM to access those files.

I decided to have each experiment run within its own Python venv and use sandboxing to restrict what the generated code could access. I also ran checks on the generated code rather than relying solely on an LLM to determine whether the code was safe to execute.

## Paths Not Taken

An approach I considered but ended up not doing

Another path not taken was not was a fully automated workflow. I did not want the researcher to take the human out of the equation. However, I think an improvement could have bene to allow an optional way to enable automated workflows as I would imagine a user would like to step away from their computer and have things run in the background.

## Limitations

Experiments are stored locally, ideally those experiment artifacts would be written to AWS S3 or a similar storage for cheap persistent storage.

A user is not able to run multiple experiments at once, which is clear limitation. In a production setting, ideally many users could potentially collaborate on an experiment and maybe I could have allowed for in depth user experience.

## Challenges
