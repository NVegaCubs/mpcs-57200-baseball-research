# Baseball Research

## Project Overview

My project is an app that allows a user to input a baseball research question, with the output being a statistical experiment with results. For example, if a user submitted the following research question:

> “I want to investigate which advanced pitching statistics are most predictive of a starting pitcher's ERA in the following season”

The app would conduct an experiment to determine which statistics are most predictive of a starting pitcher’s ERA and display results.

One of my main goals when developing this app was to make it generalizable to a wide range of baseball research questions. Achieving this goal was by far the most challenging part of this project, given how broad the scope of baseball research can be. Another difficulty was that different baseball research questions can require different datasets, statistical methodologies, and approaches to evaluating results. I wanted the app to be able to determine what data was needed, how to conduct the experiment, and how to evaluate the results based on the research question submitted by the user.

In order to accomplish this goal, the project uses LangChain and LangGraph. The app uses ten agents, each with a specific set of responsibilities to be invoked throughout the process.  The ten agents work in conjunction to conduct research, collect data, develop a statistical methodology, generate and execute Python code pertaining to the experiment, and evaluate the results. Throughout this process, the agents will evaluate the work of other agents, provide feedback, and request revisions. There are also points in which the user can provide feedback to ensure that the experiment is being guided in the right and intended direction.

I was inspired to create this project based on ongoing developments at my place of work. We have been recently creating an internal RAG for all of our documents that stakeholders can quickly use. We do not have an experimental tool that allows a user to run experiments, but would like to do so in the future. I am thinking about potentially pointing them at this repo!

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

The demo video is in the zip file of the final project submission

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

## How the Application Works

As said above, the app uses ten agents that work in conjunction with each other. Below is an overview of each agent, its responsibilities, and how that agent interacts with other agents in the workflow.

### Research Planner

- Analyzes the baseball research question that was submitted by the user.
- Develops a research plan that outlines the objectives, assumptions, and proposed approach
- Prompts the user to approve the research plan and/or provide feedback that can be used to create a new plan

### Literature Researcher

- Searches for existing baseball academic papers and other relevant sources that are related to the research question
- Retrieves those papers and sources and then embeds the research to construct a RAG corpus.
- It then uses cosine similarity to extract relevant info from the collected research

### Research Evaluator

- Evaluates the relevance, quality, and scope of the research that was retrieved in the previous agent
- If the Evaluator determines more research is needed, then it will return to the Literature Researcher agent.

### Data Researcher

- Searches for public datasets relevant to the research question
- Inspects the datasets to inspect the scope of the data
- Determines whether the datasets can support the research question
- The datasets undergo an independent Responsible AI evaluation

### Data Scientist

- Develops a methodology based on the research question, sources, and available datasets.
- Determines the hypothesis, features, stat models, adn evaluation metrics
- If essential data is deemed to be missing, then it can return to the Data Researcher.

### Experiment Evaluator

- Evaluates the proposed methodology that the Data Scientist agent came up with. The Evaluator agent will also later evaluate the Python code that the Python developer agent will develop in the next step.
- Found issues are returned to either the Data Scientist or Python Developer for correction.
- The proposed methodology undergoes an additional Responsible AI evaluation.
- The user is prompted for feedback on the proposed methodology before any code is written

### Python Developer

- Generates Python Code that implements the methodology that the Data Scientist and Evaluator agent finalized on.
- Handles the python dependencies required to run the experiment locally
- Makes updates to the generated based on feedback from the Evaluator agent

### Results Evaluator

- Evaluates the statistical results and findings that were produced during the experiment execution
- Determines how the results are related to the original research question posed by the user
- Identifies limitations of the experiment and determines what conclusions can be drawn from the results

### Responsible AI Evaluator

- This Agent is invoked at three different points throughout the workflow
- Evaluates the experiment based on the 6 principles of responsible AI that we discussed in lecture
- Provides feedback on any identified issues, which can cause the workflow to go the previous agent for a correction

### Research Writer

- Use the information collected throughout the experiment to general a final report that is easy for a human to read
- Tell the user how the results related to the original research question and include references to any relevant sources that were used throughout the experiments

### Results

- The results are displayed to the user at the end of workflow

## Design Decisions

### Repair and Feedback Loops

In class, I really liked the idea of repair and feedback loops and wanted to implement that design within my app. I felt that the concept of feedback and repair loops paired nicely with LangGraph and its ability to implement conditional logic between agents. I felt that an app specifically for research experiments would benefit greatly from both agent and human feedback.

There are many points throughout an experiment where additional research, data, or changes to the methodology may be needed. Rather than having the agents run in a strictly sequential manner, I wanted to give the agents the ability to return to previous agents when necessary.

### Multi Agent Architecture

A clear design decision was to have multiple agents working together instead of having one agent responsible for everything. One of the reasons I chose this approach was that I wanted to separate the responsibilities of conducting the research and evaluating the research and not overload one agents context window. .

### Dynamic RAG

Another design decision was to dynamically construct the RAG corpus based on the research question rather than predefining the corpus. The main motivation behind this was that the research that is specific and useful for one experiment could be entirely different from the research that would be useful for another experiment. I felt that making the app dynamic and useful across a wide range of research questions was a good approach.

### Responsible AI

I decided to have the Responsible AI agent evaluate the datasets, proposed methodology, and final results. This allows potential issues to be identified and addressed earlier in the experiment rather than after the experiment has already been conducted.

### Experiment Tracking and Checkpointing

Experiment tracking and checkpointing were other design decisions I made. I wanted it to be very easy to track experiments, and initially, I did not have an easy way to track all of my experiments.

It was annoying when an experiment would fail and I would have to restart the entire experiment from scratch, particularly when multiple agents had already successfully completed their tasks in the chain. I implemented checkpointing so that I could continue an experiment without needing to repeat all of the work done by previous agents.

I also wanted the ability to easily load previous experiments and view their results, generated code, error logs, and other relevant artifacts.

### Security

One of my main concerns when developing this app was allowing an LLM to generate Python code that would then be executed locally on a user's computer. I was worried that the LLM would look at other files on that user’s computer. I was using my work laptop for all of this and did not want a non-work LLM to access those files.

I decided to have each experiment run within its own Python venv and use sandboxing to restrict what the generated code could access. I also ran checks on the generated code rather than relying solely on an LLM to determine whether the code was safe to execute.

## Paths Not Taken

### Using predefined datasets and methodologies

One approach I considered was having a predefined set of baseball dataset and methodologies that the agents could choose from based on the research question. I think this would have been easier to create, but I felt that it would be impossible to have predefined datasets and methodologies for every possible research question. I think this would have limited the app in a way that was not useful.

### Fully automated app

Another path not taken was having a fully automated workflow. I did not want the app to not involve the user. I thought that it was important for the user to have opportunities to provide feedback especially for defining the plan and methodology. However, I think an improvement to the app could have been to allow the user to optionally enable a fully automated workflow, as I would imagine there are instances where a user would like to be away from their computer while an experiment is running.

## Limitations

### Experiment Storage

More of an MLOps limitation but the experiments and their associated artifacts are stored locally. Ideally, these artifacts would be written to AWS S3 or a similar service for cheap persistent storage. This could also enable multiple users to collaborate on experiments, which is a clear limitation of the app.

### Parallel Experiments and Multiple Users collaborating

A user is currently unable to run parallel experiments, which is a clear limitation of the app. Some experiments can take a considerable amount of time to complete, and I would imagine a researcher may want to conduct multiple experiments simultaneously. As stated before, in a production setting, I would also like to allow multiple users to collaborate on an experiment, provide feedback, and review results.

### Data Availability

The app is extremely dependent on the availability of publicly accessible baseball datasets. There are many interesting baseball research questions that could be investigated using proprietary data that is not publicly available. Many apps have this problem though and there is not a clear solution here.

## Challenges

As mentioned in my project overview, by far the biggest challenge I encountered when developing this app was making it generalizable to a wide range of baseball research questions. Different research questions need different datasets, methodologies, and approaches to evaluating results. I wanted to avoid hardcoding logic that was specific to certain types of baseball experiments and instead have the agents make these decisions based on the research question and information collected throughout the workflow.

Another challenge was determining what information each agent needed from the previous agents. I did not necessarily want to pass all of the information collected throughout the experiment to every agent, as much of that information may not be relevant to the responsibilities of that particular agent. However, I also needed to ensure that the agents had enough context to make informed decisions. This became particularly important when implementing feedback loops, as an agent needed to understand what issues were identified with its previous work in order to make the appropriate corrections. A shared LangGraph state to store information was the solution that worked for this specific problem.

One of the more challenging features of the app was getting the Python code generated by the LLM to consistently work. Since each experiment could use different datasets, Python packages, and methodologies, it was hard to make it work without many trials of error.
