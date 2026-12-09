from typing import Any
from pathlib import Path
from datetime import datetime
import json
import os
import re
from html import escape
from zoneinfo import ZoneInfo
from utils.workflow import phase_for
from utils.presentation import (stage_views, results_ready, metric_rows, failed_phase,
                                stage_status, primary_error, approval_questions)
from experiment.broker import broker_ready
from experiment.design import feature_issues
from experiment.diagnostics import error_report

import pandas as pd
import streamlit as st
from langgraph.types import StateSnapshot

from model.config import Config
from orchestrator import Orchestrator
from utils.constants import Constants
from utils.enums import AgentType, QuestionType, Stage, Status, UserDecision, WorkflowPhase
from utils.exceptions import SecurityError
from utils.models import Approval, ClarificationAnswer, ClarificationQuestion, ExperimentMetadata, ResearchState, LogEntry


WORKFLOW_HTML = '<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><style>\n*{box-sizing:border-box}body{margin:0;color:#202938;background:white;font-family:system-ui,sans-serif;font-size:13px}.toolbar{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}h3{font-size:17px;margin:0}.toolbar button{background:white;border:1px solid #cbd5e1;color:#0e3386;border-radius:5px;padding:6px 10px;cursor:pointer}.legend{display:flex;gap:15px;flex-wrap:wrap;color:#64748b;margin:10px 0;font-size:12px}.key{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px}.hint{color:#64748b;font-size:12px;margin:8px 0}.diagram{background:#fafbfe;border:1px solid #dce2eb;border-radius:6px;padding:8px}.diagram svg{width:100%;max-width:750px;height:auto;display:block;margin:auto}.node{cursor:help;outline:none}.node:hover rect,.node:focus rect{stroke:#0e3386;stroke-width:2.5}.tip{position:fixed;z-index:10;max-width:min(300px,calc(100vw - 24px));padding:11px 13px;border:1px solid #ccd5e3;border-radius:6px;background:#fff;color:#202938;box-shadow:0 4px 16px #0002;pointer-events:none;line-height:1.5}.tip strong{display:block;color:#0e3386;margin-bottom:4px}.tip[hidden]{display:none}\n</style><body><div class="toolbar"><h3>Research workflow</h3><button id="loops" type="button" aria-pressed="true">Hide feedback loops</button></div><div class="legend"><span><i class="key" style="background:#edf2fb;border:1px solid #7896cb"></i>AI agent</span><span><i class="key" style="background:#f1f0fa;border:1px solid #9182b9"></i>Independent review</span><span><i class="key" style="background:#fff7e6;border:1px solid #b7791f"></i>User decision</span><span><i class="key" style="background:#eaf5ee;border:1px solid #398357"></i>Execution / output</span></div><p class="hint">Hover over a component, or focus it using Tab, to see its purpose. Dashed lines represent selected repair paths.</p><div class="diagram"><svg viewBox="0 0 750 938" xmlns="http://www.w3.org/2000/svg" role="group" aria-label="Research workflow"><defs><marker id="arr" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#64748b"/></marker><marker id="rev" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path d="M0 0L6 3L0 6Z" fill="#b7791f"/></marker></defs><path d="M379 45V58" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 91V104" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 137V150" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 183V196" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 229V242" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 275V288" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 321V334" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 367V380" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 413V426" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 459V472" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 505V518" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 551V564" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 597V610" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 643V656" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 689V702" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 735V748" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 781V794" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 827V840" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><path d="M379 873V886" fill="none" stroke="#64748b" stroke-width="1.4" marker-end="url(#arr)"/><g id="feedback" stroke="#b7791f" stroke-width="1.3" stroke-dasharray="5 4" fill="none" marker-end="url(#rev)"><path d="M579 120.5H605V74.5H579"/><path d="M579 212.5H620V166.5H579"/><path d="M579 304.5H635V258.5H579"/><path d="M579 396.5H605V350.5H579"/><path d="M579 442.5H650V350.5H579"/><path d="M579 488.5H680V350.5H579"/><path d="M579 580.5H605V534.5H579"/><path d="M579 626.5H635V534.5H579"/><path d="M579 672.5H665V534.5H579"/><path d="M579 856.5H605V810.5H579"/></g><text x="12" y="33" fill="#64748b" font-size="12" font-weight="600">User</text><g class="node" data-step="question" role="button" tabindex="0" aria-label="Research question: Define the investigation and intended use."><rect x="179" y="12" width="400" height="33" rx="5" fill="#fff7e6" stroke="#b7791f"/><text x="379" y="33" text-anchor="middle" fill="#805510" font-size="12.5" font-weight="600">Research question</text></g><text x="12" y="79" fill="#64748b" font-size="12" font-weight="600">Planning</text><g class="node" data-step="planner" role="button" tabindex="0" aria-label="Research Planner: Develop a research plan and clarify material preferences."><rect x="179" y="58" width="400" height="33" rx="5" fill="#edf2fb" stroke="#7896cb"/><text x="379" y="79" text-anchor="middle" fill="#0e3386" font-size="12.5" font-weight="600">Research Planner</text></g><g class="node" data-step="approval" role="button" tabindex="0" aria-label="Scope and plan approval: The user reviews the scope and approves or revises the plan."><rect x="179" y="104" width="400" height="33" rx="5" fill="#fff7e6" stroke="#b7791f"/><text x="379" y="125" text-anchor="middle" fill="#805510" font-size="12.5" font-weight="600">Scope and plan approval</text></g><text x="12" y="171" fill="#64748b" font-size="12" font-weight="600">Research</text><g class="node" data-step="literature" role="button" tabindex="0" aria-label="Literature Researcher: Discover relevant literature and retrieve accessible evidence."><rect x="179" y="150" width="400" height="33" rx="5" fill="#edf2fb" stroke="#7896cb"/><text x="379" y="171" text-anchor="middle" fill="#0e3386" font-size="12.5" font-weight="600">Literature Researcher</text></g><g class="node" data-step="research" role="button" tabindex="0" aria-label="Research Evaluator: Assess credibility, relevance and sufficiency; request more research when needed."><rect x="179" y="196" width="400" height="33" rx="5" fill="#edf2fb" stroke="#7896cb"/><text x="379" y="217" text-anchor="middle" fill="#0e3386" font-size="12.5" font-weight="600">Research Evaluator</text></g><text x="12" y="263" fill="#64748b" font-size="12" font-weight="600">Data</text><g class="node" data-step="data" role="button" tabindex="0" aria-label="Data Researcher: Find public datasets, inspect actual schemas, verify coverage and joins."><rect x="179" y="242" width="400" height="33" rx="5" fill="#edf2fb" stroke="#7896cb"/><text x="379" y="263" text-anchor="middle" fill="#0e3386" font-size="12.5" font-weight="600">Data Researcher</text></g><g class="node" data-step="evidence" role="button" tabindex="0" aria-label="Responsible AI · Evidence and data: Review privacy, rights, data integrity, sampling, representativeness and limitations."><rect x="179" y="288" width="400" height="33" rx="5" fill="#f1f0fa" stroke="#9182b9"/><text x="379" y="309" text-anchor="middle" fill="#4c397e" font-size="12.5" font-weight="600">Responsible AI · Evidence and data</text></g><text x="12" y="355" fill="#64748b" font-size="12" font-weight="600">Methodology</text><g class="node" data-step="method" role="button" tabindex="0" aria-label="Data Scientist: Develop a statistical design using verified data and research evidence."><rect x="179" y="334" width="400" height="33" rx="5" fill="#edf2fb" stroke="#7896cb"/><text x="379" y="355" text-anchor="middle" fill="#0e3386" font-size="12.5" font-weight="600">Data Scientist</text></g><g class="node" data-step="design" role="button" tabindex="0" aria-label="Experiment Evaluator · Design: Independently assess feasibility, statistical validity and alignment with the objective."><rect x="179" y="380" width="400" height="33" rx="5" fill="#f1f0fa" stroke="#9182b9"/><text x="379" y="401" text-anchor="middle" fill="#4c397e" font-size="12.5" font-weight="600">Experiment Evaluator · Design</text></g><g class="node" data-step="audit" role="button" tabindex="0" aria-label="Responsible AI · Methodology: Review risks, fairness, robustness, explainability and appropriate use before approval."><rect x="179" y="426" width="400" height="33" rx="5" fill="#f1f0fa" stroke="#9182b9"/><text x="379" y="447" text-anchor="middle" fill="#4c397e" font-size="12.5" font-weight="600">Responsible AI · Methodology</text></g><g class="node" data-step="designapproval" role="button" tabindex="0" aria-label="Methodology approval: The user reviews and approves the independently assessed design."><rect x="179" y="472" width="400" height="33" rx="5" fill="#fff7e6" stroke="#b7791f"/><text x="379" y="493" text-anchor="middle" fill="#805510" font-size="12.5" font-weight="600">Methodology approval</text></g><text x="12" y="539" fill="#64748b" font-size="12" font-weight="600">Development</text><g class="node" data-step="code" role="button" tabindex="0" aria-label="Python Developer: Implement the approved design using verified data and reproducible code."><rect x="179" y="518" width="400" height="33" rx="5" fill="#edf2fb" stroke="#7896cb"/><text x="379" y="539" text-anchor="middle" fill="#0e3386" font-size="12.5" font-weight="600">Python Developer</text></g><g class="node" data-step="implementation" role="button" tabindex="0" aria-label="Experiment Evaluator · Implementation: Check the implementation against the approved design and required methods."><rect x="179" y="564" width="400" height="33" rx="5" fill="#f1f0fa" stroke="#9182b9"/><text x="379" y="585" text-anchor="middle" fill="#4c397e" font-size="12.5" font-weight="600">Experiment Evaluator · Implementation</text></g><g class="node" data-step="safety" role="button" tabindex="0" aria-label="Quality and safety review: Check code deterministically and conduct the existing independent pre-execution safety audit."><rect x="179" y="610" width="400" height="33" rx="5" fill="#f1f0fa" stroke="#9182b9"/><text x="379" y="631" text-anchor="middle" fill="#4c397e" font-size="12.5" font-weight="600">Quality and safety review</text></g><text x="12" y="677" fill="#64748b" font-size="12" font-weight="600">Execution</text><g class="node" data-step="execution" role="button" tabindex="0" aria-label="Isolated execution: Run the verified implementation under separate filesystem confinement. Stop if confinement fails."><rect x="179" y="656" width="400" height="33" rx="5" fill="#eaf5ee" stroke="#398357"/><text x="379" y="677" text-anchor="middle" fill="#23623c" font-size="12.5" font-weight="600">Isolated execution</text></g><text x="12" y="723" fill="#64748b" font-size="12" font-weight="600">Evaluation</text><g class="node" data-step="results" role="button" tabindex="0" aria-label="Results Evaluator: Assess actual output and distinguish findings from unsupported interpretations."><rect x="179" y="702" width="400" height="33" rx="5" fill="#edf2fb" stroke="#7896cb"/><text x="379" y="723" text-anchor="middle" fill="#0e3386" font-size="12.5" font-weight="600">Results Evaluator</text></g><g class="node" data-step="responsible" role="button" tabindex="0" aria-label="Responsible AI · Results: Review empirical conclusions, limitations, uncertainty and appropriate use."><rect x="179" y="748" width="400" height="33" rx="5" fill="#f1f0fa" stroke="#9182b9"/><text x="379" y="769" text-anchor="middle" fill="#4c397e" font-size="12.5" font-weight="600">Responsible AI · Results</text></g><g class="node" data-step="writer" role="button" tabindex="0" aria-label="Research Writer: Write a research report using the actual artifacts and verified evidence."><rect x="179" y="794" width="400" height="33" rx="5" fill="#edf2fb" stroke="#7896cb"/><text x="379" y="815" text-anchor="middle" fill="#0e3386" font-size="12.5" font-weight="600">Research Writer</text></g><g class="node" data-step="report" role="button" tabindex="0" aria-label="Final report audit: Check citations and responsible reporting before release."><rect x="179" y="840" width="400" height="33" rx="5" fill="#f1f0fa" stroke="#9182b9"/><text x="379" y="861" text-anchor="middle" fill="#4c397e" font-size="12.5" font-weight="600">Final report audit</text></g><text x="12" y="907" fill="#64748b" font-size="12" font-weight="600">Results</text><g class="node" data-step="output" role="button" tabindex="0" aria-label="Research report and experiment files: Present the verified findings, code, figures and reproducibility information."><rect x="179" y="886" width="400" height="33" rx="5" fill="#eaf5ee" stroke="#398357"/><text x="379" y="907" text-anchor="middle" fill="#23623c" font-size="12.5" font-weight="600">Research report and experiment files</text></g><path d="M147 212H179" stroke="#64748b" fill="none" stroke-dasharray="3 3" marker-end="url(#arr)"/><g class="node" data-step="rag" role="button" tabindex="0" aria-label="RAG: Retrieve relevant passages from indexed research"><rect x="22" y="196" width="125" height="33" rx="5" fill="#f1f5f9" stroke="#94a3b8"/><text x="84.5" y="217" text-anchor="middle" font-size="12" fill="#334155" font-weight="600">RAG</text></g></svg></div><div id="tip" class="tip" role="tooltip" hidden><strong id="name"></strong><span id="desc"></span></div><script>const details={"question": ["Research question", "Define the investigation and intended use."], "planner": ["Research Planner", "Develop a research plan and clarify material preferences."], "approval": ["Scope and plan approval", "The user reviews the scope and approves or revises the plan."], "literature": ["Literature Researcher", "Discover relevant literature and retrieve accessible evidence."], "research": ["Research Evaluator", "Assess credibility, relevance and sufficiency; request more research when needed."], "data": ["Data Researcher", "Find public datasets, inspect actual schemas, verify coverage and joins."], "evidence": ["Responsible AI \\u00b7 Evidence and data", "Review privacy, rights, data integrity, sampling, representativeness and limitations."], "method": ["Data Scientist", "Develop a statistical design using verified data and research evidence."], "design": ["Experiment Evaluator \\u00b7 Design", "Independently assess feasibility, statistical validity and alignment with the objective."], "audit": ["Responsible AI \\u00b7 Methodology", "Review risks, fairness, robustness, explainability and appropriate use before approval."], "designapproval": ["Methodology approval", "The user reviews and approves the independently assessed design."], "code": ["Python Developer", "Implement the approved design using verified data and reproducible code."], "implementation": ["Experiment Evaluator \\u00b7 Implementation", "Check the implementation against the approved design and required methods."], "safety": ["Quality and safety review", "Check code deterministically and conduct the existing independent pre-execution safety audit."], "execution": ["Isolated execution", "Run the verified implementation under separate filesystem confinement. Stop if confinement fails."], "results": ["Results Evaluator", "Assess actual output and distinguish findings from unsupported interpretations."], "responsible": ["Responsible AI \\u00b7 Results", "Review empirical conclusions, limitations, uncertainty and appropriate use."], "writer": ["Research Writer", "Write a research report using the actual artifacts and verified evidence."], "report": ["Final report audit", "Check citations and responsible reporting before release."], "output": ["Research report and experiment files", "Present the verified findings, code, figures and reproducibility information."], "rag": ["Retrieval-augmented generation", "Index retrieved research passages and supply relevant evidence to agents using cosine similarity."]};const tip=document.getElementById(\'tip\');let pinned=null;function display(n){const d=details[n.dataset.step];document.getElementById(\'name\').textContent=d[0];document.getElementById(\'desc\').textContent=d[1];tip.hidden=false;const r=n.getBoundingClientRect(),t=tip.getBoundingClientRect();let x=r.right+10;if(x+t.width>innerWidth-8)x=r.left-t.width-10;if(x<8)x=Math.max(8,Math.min(innerWidth-t.width-8,r.left));let y=Math.max(8,Math.min(innerHeight-t.height-8,r.top+(r.height-t.height)/2));tip.style.left=x+\'px\';tip.style.top=y+\'px\'}function hide(){tip.hidden=true}document.querySelectorAll(\'.node\').forEach(n=>{n.addEventListener(\'pointerenter\',()=>display(n));n.addEventListener(\'pointerleave\',()=>{if(!pinned&&document.activeElement!==n)hide();else if(pinned)display(pinned)});n.addEventListener(\'focus\',()=>display(n));n.addEventListener(\'blur\',()=>{if(!pinned)hide()});n.addEventListener(\'click\',()=>{if(pinned===n){pinned=null;hide()}else{pinned=n;display(n)}});n.addEventListener(\'keydown\',e=>{if(e.key===\'Enter\'||e.key===\' \'){e.preventDefault();n.dispatchEvent(new Event(\'click\'))}if(e.key===\'Escape\'){pinned=null;hide()}})});window.addEventListener(\'scroll\',()=>{if(pinned)display(pinned);else hide()},{passive:true});window.addEventListener(\'resize\',()=>{if(pinned)display(pinned);else hide()});let show=true;document.getElementById(\'loops\').onclick=function(){show=!show;document.getElementById(\'feedback\').style.display=show?\'\':\'none\';this.textContent=show?\'Hide feedback loops\':\'Show feedback loops\';this.setAttribute(\'aria-pressed\',String(show))};</script></body></html>'


class StreamlitApp:
    """Local conversation, research workspace, results and experiment history."""

    def __init__(self) -> None:
        """Initializes the session orchestrator and approved Cubs-inspired theme.

        @returns {None}:
        """
        st.set_page_config(page_title=Constants.APP_NAME, layout='wide')
        if os.environ.get('BASEBALL_CONFINED_LAUNCH') != '1':
            st.error('Launch with python run.py so the required privacy guard is applied.')
            st.stop()
        if Constants.SESSION_KEY not in st.session_state:
            if not broker_ready():
                st.error('Trusted execution channel could not be established. Stop and restart with python run.py. No research or generated code has been launched.')
                st.stop()
            st.session_state[Constants.SESSION_KEY] = Orchestrator(Config())
        self.orchestrator: Orchestrator = st.session_state[Constants.SESSION_KEY]
        self.selected: str | None = st.session_state.get('selected_experiment')
        self._style()

    @staticmethod
    def _style() -> None:
        """Applies a simple white, blue and red interface without logos.

        @returns {None}:
        """
        st.markdown(
            """
<style>
.block-container {padding-top: 4.5rem; padding-bottom: 1rem;}
[data-testid="stVerticalBlock"] {gap: .65rem;}
hr {margin: .5rem 0 !important;}
.st-key-stop_run {display:flex;justify-content:flex-end;}
.st-key-stop_run button {color:#B91C1C;border-color:#B91C1C;min-height:2rem;padding:.2rem .8rem;font-size:.875rem;}
.st-key-new_experiment {display:flex;justify-content:flex-end;}
.st-key-new_experiment button {min-height:2rem;padding:.2rem .8rem;font-size:.875rem;}
[class*="st-key-open_"] button, [class*="st-key-delete_"] button {min-height:2rem;padding:.2rem .65rem;font-size:.875rem;}
[class*="st-key-delete_"] button {color:#B91C1C;}
.st-key-page_Experiments button, .st-key-page_Researcher button, .st-key-page_How_it_works button {
    border-radius: 0; border:0; background:transparent; color:#475569;
    border-bottom:2px solid transparent; min-height:2rem;padding:.25rem .8rem;font-size:.9rem;
}
.st-key-page_Experiments button[kind="primary"], .st-key-page_Researcher button[kind="primary"], .st-key-page_How_it_works button[kind="primary"] {
    color:#0E3386;border-bottom-color:#0E3386;font-weight:600;
}
[data-testid="stElementToolbar"] button[title*="Download"], [data-testid="stElementToolbar"] button[aria-label*="Download"] {display:none !important;}



.research-log {font-size:.83rem; line-height:1.5;}
.research-log-row {display:grid;grid-template-columns: 7rem 5.5rem minmax(0,1fr);gap:.6rem;align-items:start;padding:.32rem .5rem; border-bottom:1px solid #e5e7eb;}
.research-log-row:nth-child(even) {background:#f8fafc;}
.research-log-time {color:#64748b;font-variant-numeric:tabular-nums;white-space:nowrap;}
.research-log-message {overflow-wrap:anywhere;min-width:0;}
.research-log-message pre {white-space:pre-wrap;overflow-wrap:anywhere;font-size:.8rem;margin:.4rem 0;}
.research-log-message summary {cursor:pointer;}
@media(max-width:600px) {.research-log-row {grid-template-columns:6.5rem 4.5rem minmax(0,1fr);gap:.3rem;}}
.baseball-header {
    background: #0E3386;
    color: white;
    padding: 10px 16px;
    border-radius: 6px;
    border-bottom: 3px solid #CC3433;
    margin-bottom: .65rem;
}
.baseball-header h1 {
    font-size: 1.35rem;
    color: white;
    margin: 0;
    padding: 0;
    line-height: 1.4;
}

.stage-loading {display:flex;align-items:center;gap:12px;padding:.65rem 0;font-size:.9rem;color:#475569;}
.stage-loading-dots {display:inline-flex;gap:5px;align-items:center;flex-shrink:0;}
.stage-loading-dots span {width:7px;height:7px;border-radius:50%;background:#0E3386;animation:stage-pulse 1.4s infinite ease-in-out;}
.stage-loading-dots span:nth-child(2) {animation-delay:.18s;}
.stage-loading-dots span:nth-child(3) {animation-delay:.36s;}
@keyframes stage-pulse {0%,60%,100% {opacity:.25;transform:translateY(0);} 30% {opacity:1;transform:translateY(-4px);}}
@media(prefers-reduced-motion:reduce) {.stage-loading-dots span {animation:none;}}
</style>
<div class="baseball-header"><h1>Baseball Research</h1></div>
""",
            unsafe_allow_html=True,
        )

    def _settings(self) -> None:
        """Displays the optional shared settings without a permanent sidebar.

        @returns {None}:
        """
        with st.expander('Advanced Settings'):
            cfg = self.orchestrator.config
            locked = self.orchestrator.busy or bool(self.orchestrator.record and self.orchestrator.record.status == Status.WAITING_FOR_USER)
            cfg.max_requests = int(st.number_input('Maximum OpenAI requests', min_value=1, max_value=100,
                value=cfg.max_requests, disabled=locked))
            cfg.max_sources = int(st.number_input('Maximum research sources', min_value=3, max_value=20,
                value=max(3, cfg.max_sources), disabled=locked))
            cfg.top_k = int(st.number_input('RAG passages', min_value=1, max_value=20,
                value=cfg.top_k, disabled=locked))
            cfg.execution_timeout = int(st.number_input('Execution timeout (seconds)', min_value=30,
                max_value=3600, value=cfg.execution_timeout, disabled=locked))
            cfg.web_search_enabled = st.checkbox('Allow OpenAI web search', value=cfg.web_search_enabled,
                disabled=locked, help='May incur organization API charges; no paid third-party services.')
            st.caption('Model: ' + cfg.model_name)
            st.caption('OpenAI API key configured' if cfg.has_key else 'OpenAI API key missing')

    def _experiments(self, records: list[ExperimentMetadata]) -> None:
        """Displays experiment history, navigation and confirmed deletion.

        Active runs cannot be deleted. Deletion is restricted to the validated
        experiment directory and an explicitly confirmed selection.

        @params {list[ExperimentMetadata]} records: Validated local history.
        @returns {None}:
        """
        title, action = st.columns([4, 1], vertical_alignment='center')
        title.caption(f"{len(records)} experiment{'s' if len(records) != 1 else ''}")
        current = self.orchestrator.record
        waiting = bool(current and current.status == Status.WAITING_FOR_USER)
        if action.button('New experiment', key='new_experiment', type='primary', width='content',
                         disabled=self.orchestrator.busy or waiting):
            st.session_state['selected_experiment'] = None
            st.session_state['main_page'] = 'Researcher'
            st.session_state.pop('workflow_stage', None)
            st.session_state.pop('displayed_node', None)
            st.rerun()
        if waiting:
            st.caption('Finish, cancel or delete the current paused experiment before starting another.')
        if not records:
            st.caption('No experiments yet.')
        else:
            header = st.columns([5, 2, 1, 1, 1])
            header[0].markdown('**Experiment**')
            header[1].markdown('**Status**')
        for record in records:
            identifier = record.experiment_id
            active = bool(current and current.experiment_id == identifier)
            locked = self.orchestrator.busy
            name, status, continuing, opening, deleting = st.columns([5, 2, 1, 1, 1])
            name.write(record.question)
            label = record.status.value.replace('_', ' ').capitalize()
            if not active and record.status in (Status.RUNNING, Status.WAITING_FOR_USER):
                label = 'Interrupted'
            status_color = {'Completed': 'green', 'Running': 'blue',
                            'Waiting for user': 'orange', 'Failed': 'red',
                            'Interrupted': 'gray', 'Cancelled': 'gray', 'Blocked': 'red',
                            'Canceled': 'gray'}.get(label, 'gray')
            status.markdown(f':{status_color}[{label}]')
            if self.orchestrator.can_continue(record) and continuing.button(
                'Continue', key=f'continue_{identifier}', type='primary', width='content',
                disabled=locked or (waiting and not active),
            ):
                try:
                    updates = self.orchestrator.continue_experiment(record)
                    st.session_state['selected_experiment'] = identifier
                    st.session_state['follow_current_stage'] = True
                    st.session_state['stage_view'] = 'Overview'
                    st.session_state['main_page'] = 'Researcher'
                    st.session_state.pop('workflow_stage', None)
                    st.session_state.pop('displayed_node', None)
                    if updates is not None:
                        self.orchestrator.launch(updates)
                    st.rerun()
                except Exception as error:
                    st.error('Unable to restore this experiment. ' + self.orchestrator.log.describe_exception(error) + '. Saved files have been retained.')
            if opening.button('Open', key=f'open_{identifier}', width='content'):
                st.session_state['selected_experiment'] = identifier
                st.session_state['follow_current_stage'] = True
                st.session_state['stage_view'] = 'Overview'
                st.session_state['main_page'] = 'Researcher'
                st.session_state.pop('workflow_stage', None)
                st.session_state.pop('displayed_node', None)
                st.rerun()
            if deleting.button('Delete', key=f'delete_{identifier}', disabled=locked,
                               width='content'):
                st.session_state['pending_delete'] = identifier
                st.rerun()
            if st.session_state.get('pending_delete') == identifier:
                with st.container(border=True):
                    st.write('Permanently delete this experiment and all its files?')
                    confirm, cancel = st.columns(2)
                    if confirm.button('Confirm deletion', key=f'confirm_{identifier}',
                                      type='primary', disabled=locked):
                        try:
                            self.orchestrator.delete_experiment(identifier)
                            if active:
                                st.session_state.pop(Constants.SESSION_KEY, None)
                            if self.selected == identifier:
                                st.session_state['selected_experiment'] = None
                            st.session_state.pop('pending_delete', None)
                            st.session_state.pop('workflow_stage', None)
                            st.session_state.pop('displayed_node', None)
                            st.rerun()
                        except (OSError, ValueError, SecurityError) as error:
                            self.orchestrator.log.exception('Storage', 'Experiment deletion failed', error)
                            st.error('The experiment could not be safely deleted.')
                    if cancel.button('Cancel', key=f'cancel_{identifier}'):
                        st.session_state.pop('pending_delete', None)
                        st.rerun()
            st.divider()
        self._settings()

    def _current_phase(self) -> WorkflowPhase:
        """Maps actual graph nodes to the seven major user-facing stages.

        @returns {WorkflowPhase}: Current user-facing workflow phase.
        """
        return phase_for(self.orchestrator.current_node)

    def _start(self, question: str) -> None:
        """Starts a new experiment and selects it in the research view.

        @params {str} question: New research objective.
        @returns {None}:
        """
        try:
            updates = self.orchestrator.start(question)
            st.session_state['selected_experiment'] = self.orchestrator.record.experiment_id
            st.session_state['follow_current_stage'] = True
            st.session_state['stage_view'] = 'Overview'
            st.session_state['main_page'] = 'Researcher'
            st.session_state.pop('displayed_node', None)
            st.session_state.pop('workflow_stage', None)
            self.orchestrator.launch(updates)
            st.rerun()
        except ValueError as error:
            st.error(str(error))

    def _landing(self) -> None:
        """Displays the initial research prompt without any synthetic experiment history.

        @returns {None}:
        """
        st.markdown('## What would you like to investigate?')
        if not self.orchestrator.config.has_key:
            st.warning('Set OPENAI_API_KEY in your terminal, then restart the application.')
        with st.form('new_experiment'):
            question = st.text_area('Research idea', placeholder='Describe your research question...')
            submitted = st.form_submit_button('Start research', type='primary',
                                              disabled=not self.orchestrator.config.has_key or self.orchestrator.busy
                                              or bool(self.orchestrator.record and self.orchestrator.record.status == Status.WAITING_FOR_USER))
        if submitted and question.strip():
            self._start(question)

    @staticmethod
    def _plan(plan: dict[str, Any]) -> None:
        """Displays a readable plan or design instead of exposing raw internal state.

        @params {dict[str, Any]} plan: User-facing plan or methodology fields.
        @returns {None}:
        """
        labels = {'objective': 'Objective', 'approach': 'Proposed investigation',
                  'research_questions': 'Research objectives and questions', 'assumptions': 'Assumptions',
                  'analysis_type': 'Analysis type', 'target_feature': 'Outcome / target',
                  'hypotheses': 'Hypotheses', 'features': 'Features',
                  'candidate_models': 'Statistical methods', 'validation_method': 'Validation',
                  'evaluation_metrics': 'Evaluation metrics', 'limitations': 'Limitations',
                  'observation_unit': 'Observation unit', 'eligibility': 'Population eligibility',
                  'predictor_features': 'Predictors', 'key_features': 'Identifiers and join keys',
                  'baseline': 'Baseline', 'missing_data_policy': 'Missing data handling',
                  'temporal_alignment': 'Information timing and alignment',
                  'essential_data': 'Essential missing inputs (blocking)',
                  'beneficial_data': 'Recommended data (nonblocking)',
                  'optional_data': 'Potential extensions (nonblocking)',
                  'additional_data': 'Unclassified data suggestions'}
        for key, title in labels.items():
            value = plan.get(key)
            if value:
                st.markdown(f'**{title}**')
                if isinstance(value, list):
                    for item in value:
                        st.write('• ' + str(item))
                else:
                    st.write(value)
        for item in plan.get('limited_sources', []):
            st.write(item['title'])
            st.caption(item['url'] + (' · Abstract available' if item['abstract_available'] else ' · No text available'))

    def _approval(self, snapshot: StateSnapshot) -> None:
        """Renders the actual graph interrupt with selectable choices and free-text feedback.

        @params {StateSnapshot} snapshot: Current LangGraph checkpoint.
        @returns {None}:
        """
        if st.session_state.get('stage_view') != 'Research decisions':
            return
        pending = [item for task in snapshot.tasks for item in task.interrupts]
        if not pending:
            return
        gate = pending[0].value
        heading = {'clarification': 'Research scope and objectives', 'research_approval': 'Research plan review', 'design_approval': 'Methodology review', 'data_decision': 'Data coverage decision', 'research_decision': 'Evidence sufficiency decision', 'limitation_approval': 'Limitations review'}.get(gate['stage'], gate['stage'].replace('_', ' ').title())
        st.caption('Action required · Research decisions')
        st.markdown('**' + heading + '**')
        st.write(gate['message'])
        plan = gate.get('plan') or {}
        if gate['stage'] in ('limited_evidence', 'limitation_approval'):
            self._plan(plan)
        elif gate['stage'] in ('research_approval', 'design_approval'):
            st.caption('Review the complete proposal in Overview before recording your decision.')
            if plan.get('review_limitations'):
                with st.expander('Independent review findings', expanded=True):
                    for limitation in plan['review_limitations']:
                        st.write('• ' + limitation)
        choices = [UserDecision(item) for item in gate['options']]
        labels = {UserDecision.APPROVE: 'Approve / continue', UserDecision.REVISE: 'Revise',
                  UserDecision.CANCEL: 'Cancel', UserDecision.SKIP: 'Skip questions',
                  UserDecision.SEARCH_AGAIN: 'Search again', UserDecision.PROCEED: 'Proceed with limitations'}
        if gate['stage'] == 'clarification':
            labels[UserDecision.APPROVE] = 'Submit answers'
        elif gate['stage'] == 'data_decision':
            labels[UserDecision.PROCEED] = 'Reduce scope to the verified data'
            labels[UserDecision.REVISE] = 'Revise methodology using verified data'
            labels[UserDecision.SEARCH_AGAIN] = 'Find additional datasets'
        elif gate['stage'] == 'methodology_decision':
            labels[UserDecision.REVISE] = 'Revise methodology and feature mappings'
            labels[UserDecision.SEARCH_AGAIN] = 'Find additional datasets'
        elif gate['stage'] == 'research_decision':
            labels[UserDecision.PROCEED] = 'Continue with limited evidence'
            labels[UserDecision.REVISE] = 'Revise research objective'
        elif gate['stage'] == 'limited_evidence':
            labels[UserDecision.APPROVE] = 'Use full text only'
            labels[UserDecision.PROCEED] = 'Include available abstracts'
        with st.form('approval_' + str(pending[0].id)):
            answers = []
            for index, raw in enumerate(approval_questions(gate), 1):
                question = ClarificationQuestion.model_validate(raw)
                selected = []
                if question.question_type == QuestionType.SINGLE_CHOICE and question.options:
                    choice = st.radio(f'{index}. {question.question}', question.options, index=None, key=f'choice_{pending[0].id}_{question.id}')
                    selected = [choice] if choice is not None else []
                elif question.question_type == QuestionType.MULTIPLE_CHOICE and question.options:
                    selected = st.multiselect(f'{index}. {question.question}', question.options, key=f'choice_{pending[0].id}_{question.id}')
                text = ''
                if question.allow_free_text or question.question_type == QuestionType.FREE_TEXT:
                    text = st.text_area(question.question if question.question_type == QuestionType.FREE_TEXT else 'Other response (optional)', key=f'text_{pending[0].id}_{question.id}')
                answers.append(ClarificationAnswer(question_id=question.id, selected=selected, text=text))
            if gate['stage'] == 'clarification':
                feedback = st.text_area('Additional research context (optional)', placeholder='Specify preferences or constraints not covered above.')
                actions = st.columns([2, 2, 1])
                decision = None
                for column, choice, label in zip(actions, (UserDecision.APPROVE, UserDecision.SKIP, UserDecision.CANCEL),
                                                 ('Submit responses', 'Proceed without responses', 'Cancel')):
                    if column.form_submit_button(label, type='primary' if choice == UserDecision.APPROVE else 'secondary', disabled=self.orchestrator.busy):
                        decision = choice
                submitted = decision is not None
            else:
                decision = st.radio('Review outcome', choices, format_func=labels.get, index=None)
                feedback = st.text_area('Review notes (optional)', placeholder='Describe any changes to the research scope or intended outcome.')
                submitted = st.form_submit_button('Submit decision', type='primary', disabled=self.orchestrator.busy)
        if submitted:
            if decision is None:
                st.warning('Choose a decision first.')
            elif self.orchestrator.record and self.orchestrator.record.status == Status.WAITING_FOR_USER:
                current = self.orchestrator.snapshot()
                current_pending = [item for task in current.tasks for item in task.interrupts]
                if not current_pending or current_pending[0].id != pending[0].id:
                    st.warning('This decision has already been submitted or replaced.')
                    return
                try:
                    self.orchestrator.launch(self.orchestrator.resume(Approval(decision=decision,
                                                feedback=feedback, answers=answers if gate['stage'] == 'clarification' and decision == UserDecision.APPROVE else [])))
                except (ValueError, RuntimeError) as error:
                    st.warning(str(error))
                    return
                st.session_state['return_to_overview'] = True
                st.session_state['follow_current_stage'] = True
                st.rerun()

    def _stage_placeholder(
        self,
        record: ExperimentMetadata,
        phase: WorkflowPhase,
        active: bool,
        message: str,
    ) -> None:
        """Displays the selected stage's empty or running state.

        @params {ExperimentMetadata} record: Selected experiment.
        @params {WorkflowPhase} phase: Selected workflow stage.
        @params {bool} active: Whether the worker belongs to this experiment.
        @params {str} message: Description of the current stage operation.
        @returns {None}:
        """
        current = self.orchestrator.record if active else None
        status = current.status if current else record.status
        if active and phase == self._current_phase():
            if self.orchestrator.config.cancel.is_set():
                st.caption('Stopping…' if self.orchestrator.busy else 'Stopped.')
                return
            if status == Status.WAITING_FOR_USER:
                st.caption('Awaiting your input.')
                return
            if self.orchestrator.busy and status == Status.RUNNING:
                st.html(
                    '<div class="stage-loading" role="status">'
                    '<span class="stage-loading-dots" aria-hidden="true">'
                    '<span></span><span></span><span></span></span>'
                    f'<span>{escape(message)}</span></div>'
                )
                return
            if status in (Status.FAILED, Status.CANCELLED, Status.BLOCKED):
                st.caption('Stage stopped. See the log for details.')
                return
        if phase in record.visited_phases:
            st.caption('No output available for this stage.')
        else:
            st.caption('Not started.' if active and self.orchestrator.busy else
                       'No output available for this stage.')

    @staticmethod
    def _clarification_history(values: dict[str, Any], active: bool) -> None:
        """Displays saved clarification questions and submitted answers.

        @params {dict[str, Any]} values: Current workflow state.
        @params {bool} active: Whether the experiment checkpoint is loaded.
        @returns {None}:
        """
        if not active:
            st.caption('Continue a saved experiment to restore its clarification history.')
            return
        plan = values.get('research_plan')
        plan_data = plan.model_dump() if hasattr(plan, 'model_dump') else (plan or {})
        history = values.get('clarification_history') or plan_data.get('clarifications', [])
        if not history:
            st.caption('No clarification questions have been generated for this experiment.')
            return
        answers = {}
        for raw in values.get('clarification_answers', []):
            answer = ClarificationAnswer.model_validate(raw)
            answers[answer.question_id] = answer
        completed = values.get('skip_questions') or bool(answers)
        st.caption(f'{len(history)} questions · ' + ('Reviewed' if completed else 'Awaiting answers'))
        for index, raw in enumerate(history, 1):
            question = ClarificationQuestion.model_validate(raw)
            answer = answers.get(question.id)
            response = list(answer.selected) if answer else []
            if answer and answer.text.strip():
                response.append(answer.text.strip())
            st.markdown(f'**{index}. {question.question}**')
            if response:
                for item in response:
                    st.write(item)
            else:
                st.caption('Not answered — researcher decides' if completed else 'Awaiting answer')
            with st.expander('Answer choices'):
                if question.options:
                    for option in question.options:
                        st.write(option)
                else:
                    st.caption('Free-text question')

    def _workspace(self, record: ExperimentMetadata, active: bool) -> None:
        """Displays one selected major workflow stage at a time.

        The view follows graph transitions until a stage is selected manually. Approval forms appear only
        in the stage that is waiting for a human decision.

        @params {ExperimentMetadata} record: Selected experiment record.
        @params {bool} active: Whether the live checkpoint belongs to this experiment.
        @returns {None}:
        """
        if active:
            record = self.orchestrator.record or record
        snapshot = self.orchestrator.snapshot() if active and not self.orchestrator.busy else None
        values = snapshot.values if snapshot else self.orchestrator.visible_values() if active else self._saved_view(record)
        fallback = self._current_phase() if active else (record.failure_phase or WorkflowPhase.EVALUATION)
        current_phase = failed_phase(record, values, fallback)
        ready = results_ready(record, values)
        pending = [item for task in snapshot.tasks for item in task.interrupts] if snapshot else []
        gate = pending[0].value if pending and record.status == Status.WAITING_FOR_USER else None
        if st.session_state.pop('return_to_overview', False):
            st.session_state['stage_view'] = 'Overview'
        if gate and st.session_state.get('shown_gate') != (record.experiment_id, str(pending[0].id)):
            st.session_state['shown_gate'] = (record.experiment_id, str(pending[0].id))
            st.session_state['workflow_stage'] = phase_for(gate['stage'])
            st.session_state['follow_current_stage'] = False
            st.session_state['stage_view'] = 'Research decisions'
        if record.status == Status.COMPLETED and ready and st.session_state.get('results_opened') != record.experiment_id:
            st.session_state['results_opened'] = record.experiment_id
            st.session_state['workflow_stage'] = 'Results'
            st.session_state['follow_current_stage'] = False
        if 'workflow_stage' not in st.session_state or st.session_state.get('follow_current_stage', True):
            st.session_state['workflow_stage'] = 'Results' if record.status == Status.COMPLETED and ready else current_phase
        if st.session_state['workflow_stage'] == 'Results' and not ready:
            st.session_state['workflow_stage'] = current_phase
        styles = []
        for phase in record.visited_phases:
            styles.append(f'.st-key-phase_{phase.value} button {{background:#F0FDF4;color:#15803D;border-color:#BBDFC5;}}')
        selected_phase = st.session_state['workflow_stage']
        if selected_phase != 'Results':
            selected_phase = WorkflowPhase(selected_phase)
            st.session_state['workflow_stage'] = selected_phase
        selected_label = selected_phase.value if isinstance(selected_phase, WorkflowPhase) else selected_phase
        styles.append(f'.st-key-phase_{selected_label} button {{outline:2px solid #0E3386;outline-offset:1px;}}')
        st.markdown('<style>' + ''.join(styles) + '</style>', unsafe_allow_html=True)
        columns = st.columns(len(WorkflowPhase) + 1)
        for column, phase in zip(columns, WorkflowPhase):
            if column.button(phase.value, key=f'phase_{phase.value}', width='stretch',
                             type='primary' if st.session_state['workflow_stage'] == phase else 'secondary'):
                st.session_state['workflow_stage'] = phase
                st.session_state['follow_current_stage'] = False
                st.session_state['stage_view'] = 'Overview'
                st.rerun()
            status = stage_status(record, phase, current_phase, active, values)
            colors = {'Completed': 'green', 'Blocked': 'red', 'Failed': 'red',
                      'Cancelled': 'gray', 'Awaiting input': 'orange', 'Repairing': 'orange', 'In progress': 'blue'}
            if status in colors:
                column.markdown(f':{colors[status]}[{status}]')
            else:
                column.caption(status)
        if columns[-1].button('Results', key='phase_Results', width='stretch', disabled=not ready,
                              type='primary' if selected_phase == 'Results' else 'secondary'):
            st.session_state['workflow_stage'] = 'Results'
            st.session_state['follow_current_stage'] = False
            st.rerun()
        columns[-1].caption('Available' if ready else 'Pending')
        phase = st.session_state['workflow_stage']
        if phase == 'Results':
            st.markdown('<div id="stage-top"></div>', unsafe_allow_html=True)
            st.subheader('Experimental results')
            st.markdown('*Review the findings, statistical results and baseball implications.*')
            self._results(record, values)
            return
        headings = {
            WorkflowPhase.PLANNING: ('Research plan', 'Define the objective and clarify the scope of the investigation.'),
            WorkflowPhase.RESEARCH: ('Literature research', 'Identify, evaluate and synthesize evidence relevant to the research objective.'),
            WorkflowPhase.DATA: ('Data research', 'Identify datasets and assess their coverage, quality and compatibility.'),
            WorkflowPhase.METHODOLOGY: ('Experimental methodology', 'Develop a statistical design supported by the available data and evidence.'),
            WorkflowPhase.DEVELOPMENT: ('Python development', 'Implement and validate the approved methodology.'),
            WorkflowPhase.EXECUTION: ('Experiment execution', 'Execute validated code in an isolated local environment.'),
            WorkflowPhase.EVALUATION: ('Results and evaluation', 'Assess actual results, limitations and reproducibility.'),
        }
        heading, purpose = headings[phase]
        st.markdown('<div id="stage-top"></div>', unsafe_allow_html=True)
        st.subheader(heading)
        st.markdown('*' + purpose + '*')
        view_col, jump = st.columns([5, 1])
        history = [item for item in values.get('decision_history', []) if phase_for(item['stage']) == phase]
        phase_gate = bool(gate and phase_for(gate['stage']) == phase)
        views = stage_views(phase, bool(history or phase_gate))
        if st.session_state.get('stage_view') not in views:
            st.session_state['stage_view'] = 'Overview'
        failure_key = (record.experiment_id, phase, record.error)
        if (phase == current_phase and record.status in (Status.FAILED, Status.BLOCKED)
                and st.session_state.get('shown_failure') != failure_key):
            st.session_state['shown_failure'] = failure_key
            st.session_state['stage_view'] = 'Errors'
        view = view_col.radio('Stage view', views, horizontal=True,
                              key='stage_view', label_visibility='collapsed')
        jump.markdown('<a href="#stage-bottom" target="_self">Jump to bottom</a>', unsafe_allow_html=True)
        if view == 'Errors':
            self._errors(record, values, active)
            return
        if view == 'Log':
            self._stage_log(phase, active, record)
            return
        if view == 'Diagnostics':
            self._stage_diagnostics(record, phase, values, active)
            return
        if view == 'Research decisions':
            if phase_gate:
                self._approval(snapshot)
            if phase == WorkflowPhase.PLANNING and not (phase_gate and gate['stage'] == 'clarification'):
                self._clarification_history(values, bool(values))
            with st.expander('Decision history', expanded=not phase_gate):
                self._decision_history([item for item in history if item['stage'] != 'clarification'])
            return
        if phase_gate:
            st.info('Your input is required. Open Research decisions to submit it.')
            if gate['stage'] == 'clarification':
                st.caption('The research plan will appear after clarification is complete or skipped.')
                return
        elif gate and st.button('Go to current approval', key='current_approval'):
            st.session_state['workflow_stage'] = phase_for(gate['stage'])
            st.session_state['follow_current_stage'] = True
            st.session_state.pop('shown_gate', None)
            st.rerun()
        if phase == WorkflowPhase.PLANNING:
            plan = values.get('research_plan')
            if plan:
                self._plan(plan.model_dump(mode='json') if hasattr(plan, 'model_dump') else plan)
            else:
                self._stage_placeholder(record, phase, active, 'Developing research plan')
        elif phase == WorkflowPhase.RESEARCH:
            sources = values.get('research_sources', [])
            catalog = values.get('source_catalog', [])
            screened_ids = set(values.get('screened_source_ids', []))
            accepted = set(values.get('accepted_source_ids', []))
            assessments = {item.source_id: item for item in values.get('source_evaluations', []) if item.source_id}
            cols = st.columns(4)
            cols[0].metric('Discovered', len(catalog) if catalog else len(sources))
            cols[1].metric('Screened in', len(screened_ids) if catalog else len(sources))
            cols[2].metric('Evaluated', sum(item.decision.value != 'not_evaluated' for item in assessments.values()))
            cols[3].metric('Accepted', len(accepted))
            review = values.get('research_evaluation')
            if review and review.decision.value != 'approve':
                st.warning('Evidence gaps remain: ' + ('; '.join(review.issues) or review.summary))
            st.markdown('**Source evaluation**')
            ordered_sources = sorted(sources, key=lambda paper: (paper.id not in accepted, paper.id not in assessments))
            for item in ordered_sources:
                source = item.model_dump(mode='json') if hasattr(item, 'model_dump') else item
                evaluation = assessments.get(source['id'])
                if source['id'] in accepted:
                    label = ':green[Accepted]'
                elif evaluation and evaluation.decision.value == 'not_evaluated':
                    label = ':orange[Evaluation unavailable]'
                elif evaluation:
                    label = ':red[Not accepted]'
                elif not source.get('full_text'):
                    label = ':orange[Abstract only]' if source.get('abstract') else ':orange[Text not retrieved]'
                else:
                    label = ':gray[Awaiting evaluation]'
                with st.expander(label + ' — ' + source['title'][:160]):
                    st.write(source['url'])
                    retrieved_url = source.get('retrieved_url')
                    if retrieved_url and retrieved_url != source['url']:
                        st.markdown('**Retrieved from**')
                        st.write(retrieved_url)
                    statuses = {'full_text_retrieved': 'Article text retrieved',
                                'alternative_retrieved': 'Alternative source retrieved',
                                'excerpt_retrieved': 'Article excerpt retrieved (length limit)',
                                'transcript_retrieved': 'Video transcript retrieved',
                                'rate_limited': 'Rate limited', 'access_restricted': 'Access restricted',
                                'invalid_link': 'Invalid link', 'network_error': 'Network error',
                                'extraction_failed': 'Extraction or identity check failed',
                                'abstract_only': 'Abstract only after retrieval attempts',
                                'not_retrieved': 'Text not retrieved after available attempts',
                                'cancelled': 'Cancelled', 'not_attempted': 'Retrieval status not recorded'}
                    status = source.get('retrieval_status', 'not_attempted')
                    st.caption(statuses.get(status, status))
                    if source.get('doi'):
                        st.caption('DOI: ' + source['doi'])
                    if source.get('retrieval_attempts'):
                        with st.expander('Retrieval attempts'):
                            for attempt in source['retrieval_attempts']:
                                result = attempt.get('status', '')
                                color = 'green' if result.endswith('retrieved') else 'orange'
                                st.markdown(f':{color}[{statuses.get(result, result)}]')
                                st.write(attempt.get('url', ''))
                                if attempt.get('detail'):
                                    st.caption(attempt['detail'])
                    if evaluation:
                        if evaluation.evidence_role:
                            st.caption('Relevance: ' + evaluation.evidence_role.title())
                        st.write(evaluation.summary)
                        for issue in evaluation.issues:
                            st.write('- ' + issue)
                        if evaluation.limitations:
                            st.caption('Limitations')
                            for limitation in evaluation.limitations:
                                st.write('- ' + limitation)
                    if source.get('abstract'):
                        st.caption('Abstract')
                        st.write(source['abstract'][:2000])
            screened_out = [paper for paper in catalog if paper.id not in screened_ids]
            if screened_out:
                with st.expander(f'Not selected for retrieval ({len(screened_out)})'):
                    for paper in screened_out:
                        st.write(paper.title)
                        st.caption(paper.url)
            if values.get('literature_review'):
                st.markdown('**Literature synthesis**')
                st.write(values['literature_review'])
            if assessments:
                research_logs = [e.message for e in self._entries(record, active) if e.phase == WorkflowPhase.RESEARCH and e.component == 'RAG']
                indexed = [msg for msg in research_logs if msg.startswith('Indexed ')]
                retrieved = [msg for msg in research_logs if 'cosine similarity' in msg]
                if indexed or retrieved:
                    with st.expander('Retrieval-augmented generation'):
                        st.caption(f'{len(accepted)} accepted sources in the research corpus')
                        if indexed:
                            st.write(indexed[-1])
                        if retrieved:
                            st.caption('Most recently retrieved research passages')
                            for msg in retrieved[-self.orchestrator.config.top_k:]:
                                st.text(msg.split(':', 1)[-1].strip())
            if not sources:
                self._stage_placeholder(record, phase, active, 'Searching relevant literature')
        elif phase == WorkflowPhase.DATA:
            if values.get('data_gap'):
                st.warning('Unresolved data requirements: ' + values['data_gap'])
            st.caption(f"Discovery attempts: {values.get('data_attempts', 0)}/3")
            retained = {item.url for item in values.get('datasets', [])}
            for item in values.get('inspected_datasets', []) or values.get('datasets', []):
                dataset = item.model_dump(mode='json') if hasattr(item, 'model_dump') else item
                label = ':green[Selected]' if dataset['url'] in retained else ':red[Excluded]' if dataset.get('verified') else ':orange[Unavailable]'
                with st.expander(label + ' — ' + dataset['name']):
                    st.write(dataset['url'])
                    st.caption('Inspected' if dataset.get('verified') else 'Not verified')
                    st.write(dataset.get('access_notes', ''))
                    profile = dataset.get('profile', {})
                    if profile:
                        st.write('Rows:', profile.get('rows', 0), 'Columns:', len(profile.get('columns', [])))
                        st.table(pd.DataFrame(profile.get('sample', [])).head(10))
                        st.table(pd.DataFrame([{'Column': name, 'Type': profile.get('types', {}).get(name, ''), 'Missing': profile.get('missing', {}).get(name, 0)} for name in profile.get('columns', [])]))
                        st.caption('Duplicate rows: ' + str(profile.get('duplicates', 0)))
                        if profile.get('coverage'):
                            st.write('Coverage:', profile['coverage'])
                        if profile.get('season_retrieval'):
                            st.caption('Season acquisition')
                            attempts = [{'Year': attempt.get('year', ''), 'Status': attempt.get('status', ''),
                                         'Rows': attempt.get('rows', ''), 'Source': attempt.get('url', ''),
                                         'Reason': attempt.get('reason', '')}
                                        for attempt in profile['season_retrieval']]
                            st.table(pd.DataFrame(attempts))
                            if 'player_season_duplicate_keys' in profile:
                                st.caption('Duplicate player-season keys: ' + str(profile['player_season_duplicate_keys']))
            if values.get('join_profiles'):
                with st.expander('Observed join-key coverage'):
                    st.table(pd.DataFrame(values['join_profiles']))
            design = values.get('experiment_design')
            if design:
                self._feature_table(design)
            if not values.get('datasets'):
                self._stage_placeholder(record, phase, active, 'Discovering and validating datasets')
        elif phase == WorkflowPhase.METHODOLOGY:
            design = values.get('experiment_design')
            if design:
                self._plan(design.model_dump(mode='json') if hasattr(design, 'model_dump') else design)
                self._feature_table(design)
            else:
                self._stage_placeholder(record, phase, active, 'Developing experimental methodology')
        elif phase == WorkflowPhase.DEVELOPMENT:
            st.caption(f"Repair attempts: {values.get('repair_attempts', 0)}/3")
            if values.get('repair_feedback'):
                with st.expander('Repair feedback', expanded=True):
                    st.write(values['repair_feedback'])
            code = values.get('generated_code')
            if code:
                with st.expander('experiment.py'):
                    st.code(code, language='python')
            elif not active or not self.orchestrator.busy:
                path = self.orchestrator.storage.files(record.experiment_id) / Constants.PYTHON_FILENAME
                safe = self.orchestrator.security.validate_experiment_path(record.experiment_id, path)
                if safe.is_file():
                    with st.expander('experiment.py'):
                        st.code(safe.read_text(encoding='utf-8'), language='python')
                else:
                    self._stage_placeholder(record, phase, active, 'Generating Python implementation')
            else:
                self._stage_placeholder(record, phase, active, 'Generating Python implementation')
            for key, label in (('experiment_evaluation', 'Methodology evaluation'),
                               ('code_check', 'Code quality'), ('safety_evaluation', 'Safety evaluation')):
                if values.get(key):
                    with st.expander(label):
                        item = values[key]
                        details = item.model_dump(mode='json') if hasattr(item, 'model_dump') else item
                        st.write(details.get('summary', ''))
                        st.write('Decision:', details.get('decision', details.get('passed', 'Pending')))
                        for issue in details.get('issues', []):
                            st.write('- ' + issue)
                        for recommendation in details.get('recommendations', []):
                            st.write('- ' + recommendation)
        elif phase == WorkflowPhase.EXECUTION:
            execution = values.get('execution_result')
            if execution:
                item = execution.model_dump(mode='json') if hasattr(execution, 'model_dump') else execution
                st.write('Status:', str(item.get('status', '')).replace('_', ' '))
                if item.get('stdout'):
                    st.code(item['stdout'], language=None)
                if item.get('stderr'):
                    if item.get('status') in (Status.BLOCKED.value, Status.FAILED.value):
                        st.error(item['stderr'].splitlines()[0][:500])
                        st.caption('No successful experimental execution was recorded. Prior research and code are preserved.')
                    with st.expander('Execution error details'):
                        st.code(item['stderr'], language=None)
            else:
                self._stage_placeholder(record, phase, active, 'Running experiment')
        else:
            if not results_ready(record, values):
                st.caption('Evaluation requires successful execution and verified outputs.')
                return
            assessments = [('results_evaluation', 'Results evaluation'),
                           ('responsible_ai_evaluation', 'Responsible AI assessment'),
                           ('report_evaluation', 'Report evaluation')]
            for key, label in assessments:
                item = values.get(key)
                if item:
                    st.markdown('**' + label + '**')
                    self._evaluation_details(item)
            if not any(values.get(key) for key, _ in assessments):
                self._stage_placeholder(record, phase, active, 'Evaluating experimental results')
        if record.error:
            st.caption('See Diagnostics for details.')
        if not active and not values:
            st.caption('No saved presentation snapshot is available for this older experiment.')
        if phase == WorkflowPhase.EVALUATION and not self.orchestrator.busy and not (
                self.orchestrator.record and self.orchestrator.record.status == Status.WAITING_FOR_USER):
            with st.form('followup_' + record.experiment_id):
                followup = st.text_area('Follow-up research question')
                submitted = st.form_submit_button('Start follow-up experiment',
                                                  disabled=not self.orchestrator.config.has_key)
            if submitted and followup.strip():
                self._start(f'Previous objective: {record.question}\nFollow-up: {followup.strip()}')

    @staticmethod
    def _safe_markdown(content: str) -> str:
        """Prevents report image markup from silently fetching remote resources.

        @params {str} content: Audited Markdown report.
        @returns {str}: Markdown with images replaced by captions; see Figures for images.
        """
        return re.sub(r'!\[([^\]]*)\]\([^)]*\)', r'Figure: \1 (see Figures tab)', content)

    def _saved_view(self, record: ExperimentMetadata) -> dict[str, Any]:
        """Read the saved presentation snapshot without acquiring a workflow lock."""
        try:
            path = self.orchestrator.security.validate_project_path(
                Path('.checkpoints') / record.experiment_id / 'view.json')
            if path.is_file():
                state = ResearchState.model_validate_json(path.read_text(encoding='utf-8'))
                if state.experiment_id == record.experiment_id:
                    return {name: getattr(state, name) for name in type(state).model_fields}
        except (OSError, ValueError, SecurityError):
            pass
        return {}

    def _entries(self, record: ExperimentMetadata, active: bool) -> list[LogEntry]:
        """Read recorded events for the selected experiment only."""
        if active:
            return self.orchestrator.log.get_entries()
        try:
            path = self.orchestrator.security.validate_project_path(
                Path('.checkpoints') / record.experiment_id / 'events.jsonl')
            entries = []
            if path.is_file():
                with path.open(encoding='utf-8') as stream:
                    for line in stream:
                        try:
                            entries.append(LogEntry.model_validate_json(line))
                        except ValueError:
                            continue
            return entries
        except (OSError, ValueError, SecurityError):
            return []

    @staticmethod
    def _decision_history(history: list[dict[str, Any]]) -> None:
        """Display actual submitted decisions in chronological order."""
        if not history:
            st.caption('No decisions recorded for this stage.')
            return
        for item in history:
            with st.container(border=True):
                st.markdown('**' + item['stage'].replace('_', ' ').title() + '**')
                if item.get('timestamp'):
                    try:
                        stamp = datetime.fromisoformat(item['timestamp']).astimezone(ZoneInfo('America/Chicago'))
                        st.caption(stamp.strftime('%b %d, %Y · %I:%M:%S %p').replace('· 0', '· '))
                    except (ValueError, TypeError):
                        pass
                st.write(item['message'])
                st.write('Decision:', item['decision'].replace('_', ' ').capitalize())
                if item.get('feedback'):
                    st.write('Feedback:', item['feedback'])
                with st.expander('Original decision options'):
                    st.write([option.replace('_', ' ').capitalize() for option in item.get('options', [])])
                    if item.get('plan') and item['stage'] != 'clarification':
                        StreamlitApp._plan(item['plan'])

    @staticmethod
    def _evaluation_details(item: Any) -> None:
        """Render recorded evaluation findings without inventing checks."""
        data = item.model_dump(mode='json') if hasattr(item, 'model_dump') else item
        if not isinstance(data, dict):
            return
        decision = data.get('decision')
        if decision:
            st.caption('Decision: ' + str(decision).replace('_', ' ').title())
        if 'passed' in data:
            (st.success if data['passed'] else st.warning)('Passed' if data['passed'] else 'Did not pass')
        if data.get('summary'):
            st.write(data['summary'])
        if data.get('dimensions'):
            st.table(pd.DataFrame([{'Dimension': key.replace('_', ' ').capitalize(), 'Assessment': value} for key, value in data['dimensions'].items()]))
        for key, title in (('blocking_issues', 'Blocking issues'), ('issues', 'Issues'), ('recommendations', 'Recommendations'), ('limitations', 'Limitations')):
            if data.get(key):
                st.markdown('**' + title + '**')
                for issue in data[key]:
                    st.write('• ' + str(issue))

    def _stage_diagnostics(self, record: ExperimentMetadata, phase: WorkflowPhase,
                           values: dict[str, Any], active: bool) -> None:
        """Show observed checks, counters and errors for a single stage."""
        entries = [entry for entry in self._entries(record, active) if entry.phase == phase]
        requests = sum('OpenAI request ' in entry.message and '|' in entry.message and
                       entry.level.value == 'info' for entry in entries)
        warnings = [entry for entry in entries if entry.level.value == 'warning']
        errors = [entry for entry in entries if entry.level.value == 'error']
        cols = st.columns(3)
        cols[0].metric('Logged API calls', requests)
        cols[1].metric('Warnings', len(warnings))
        cols[2].metric('Errors', len(errors))
        st.caption('Counts reflect recorded stage events; request budget may also include embedding and discovery calls.')
        counters = {WorkflowPhase.PLANNING: ('planner_attempts',), WorkflowPhase.RESEARCH: ('research_attempts',),
                    WorkflowPhase.DATA: ('data_attempts', 'evidence_audit_attempts'), WorkflowPhase.METHODOLOGY: ('methodology_revisions',),
                    WorkflowPhase.DEVELOPMENT: ('repair_attempts',), WorkflowPhase.EXECUTION: (),
                    WorkflowPhase.EVALUATION: ('results_attempts', 'report_attempts')}
        if values:
            for key in counters[phase]:
                st.caption(key.replace('_', ' ').capitalize() + ': ' + str(values.get(key, 0)))
        checks = {WorkflowPhase.PLANNING: (), WorkflowPhase.RESEARCH: ('research_evaluation',),
                  WorkflowPhase.DATA: ('evidence_audit',), WorkflowPhase.METHODOLOGY: ('design_review', 'methodology_audit'),
                  WorkflowPhase.DEVELOPMENT: ('experiment_evaluation', 'code_check', 'safety_evaluation'),
                  WorkflowPhase.EXECUTION: (), WorkflowPhase.EVALUATION: ('results_evaluation', 'responsible_ai_evaluation', 'report_evaluation')}
        if phase == WorkflowPhase.EVALUATION and not results_ready(record, values):
            st.caption('No valid results evaluation: successful execution is required. Historical events are shown below if present.')
            checks[phase] = ()
        for key in checks[phase]:
            if values.get(key):
                with st.expander(key.replace('_', ' ').title(), expanded=True):
                    self._evaluation_details(values[key])
        if phase == WorkflowPhase.METHODOLOGY and values.get('experiment_design'):
            self._feature_table(values['experiment_design'])
        if phase == WorkflowPhase.DATA:
            if values.get('data_gap'):
                st.warning(values['data_gap'])
            datasets = values.get('datasets', [])
            if datasets:
                st.caption(f'{sum(bool(item.verified) for item in datasets)} verified datasets / {len(datasets)} selected')
        if phase == WorkflowPhase.RESEARCH and values:
            st.caption(f"{len(values.get('accepted_source_ids', []))} accepted sources · {len(values.get('screened_source_ids', []))} screened")
        if phase == WorkflowPhase.DEVELOPMENT and values.get('repair_feedback'):
            with st.expander('Recorded repair feedback'):
                st.text(values['repair_feedback'])
        if phase == WorkflowPhase.EXECUTION and values.get('execution_result'):
            result = values['execution_result']
            st.write('Execution status:', result.status.value)
            st.caption(f'Elapsed: {result.elapsed_seconds:.1f} seconds')
            if result.stderr:
                if result.status in (Status.BLOCKED, Status.FAILED):
                    st.error(result.stderr.splitlines()[0][:500])
                with st.expander('Execution error output'):
                    st.code(result.stderr, language=None)
        if errors or warnings:
            st.markdown('**Recorded issues**')
            for entry in (errors + warnings)[-12:]:
                (st.error if entry.level.value == 'error' else st.warning)(entry.message)
            if len(errors) + len(warnings) > 12:
                st.caption('Showing up to 12 recorded issues. See Log for complete history.')
        elif not entries:
            st.caption('No diagnostic events recorded for this stage.')
        else:
            st.caption('No warnings or errors recorded for this stage.')
        if entries:
            with st.expander('Recent workflow transitions'):
                transitions = [entry for entry in entries if entry.component.lower() == 'orchestrator']
                for entry in transitions[-12:]:
                    st.text(entry.message)
                if not transitions:
                    st.caption('No explicit transitions recorded.')

    def _errors(self, record: ExperimentMetadata, values: dict[str, Any], active: bool) -> None:
        """Show a single copyable report covering every processing stage."""
        st.subheader('Experiment error report')
        st.caption('Copy the JSON using the code block copy control. Review before sharing. '
                   'Known credentials and raw dataset samples are excluded or redacted. No API requests are made.')
        budget = None
        if active:
            budget = {'used': self.orchestrator.config.requests_used,
                      'limit': self.orchestrator.config.max_requests}
        else:
            try:
                root = Path('.checkpoints') / record.experiment_id
                budget = {'used': json.loads(self.orchestrator.security.validate_project_path(root / 'budget.json').read_text()),
                          'limit': json.loads(self.orchestrator.security.validate_project_path(root / 'settings.json').read_text())['max_requests']}
            except (OSError, ValueError, KeyError, SecurityError):
                pass
        report = error_report(record, values, self._entries(record, active), budget,
                              (os.environ.get('OPENAI_API_KEY', ''),))
        st.code(report, language='json', wrap_lines=True)

    def _experiment_diagnostics(self, record: ExperimentMetadata, active: bool) -> None:
        """Summarize recorded experiment health without making model requests."""
        entries = self._entries(record, active)
        failed = record.status in (Status.FAILED, Status.BLOCKED)
        with st.expander('Experiment diagnostics', expanded=failed):
            cols = st.columns(4)
            budget, limit = None, None
            if active:
                budget, limit = self.orchestrator.config.requests_used, self.orchestrator.config.max_requests
            else:
                try:
                    root = Path('.checkpoints') / record.experiment_id
                    budget = json.loads(self.orchestrator.security.validate_project_path(root / 'budget.json').read_text())
                    limit = json.loads(self.orchestrator.security.validate_project_path(root / 'settings.json').read_text())['max_requests']
                except (OSError, ValueError, KeyError, SecurityError):
                    pass
            cols[0].metric('API requests', f'{budget}/{limit}' if budget is not None and limit is not None else 'Unavailable')
            cols[1].metric('Completed', f'{len(record.visited_phases)}/{len(WorkflowPhase)}')
            cols[2].metric('Warnings', sum(entry.level.value == 'warning' for entry in entries))
            cols[3].metric('Errors', sum(entry.level.value == 'error' for entry in entries))
            values = self.orchestrator.visible_values() if active else self._saved_view(record)
            current = failed_phase(record, values, self._current_phase() if active else (record.failure_phase or WorkflowPhase.EVALUATION))
            error = primary_error(record, values)
            if error:
                brief = error.splitlines()[0]
                st.error(brief[:350] + ('…' if len(brief) > 350 else ''))
                if len(error) > min(len(brief), 350):
                    with st.expander('Full failure details'):
                        st.text(error)
            rows = []
            for phase in WorkflowPhase:
                events = [entry for entry in entries if entry.phase == phase]
                status = stage_status(record, phase, current, active, values)
                rows.append({'Stage': phase.value, 'Status': status,
                             'Logged API calls': sum(entry.level.value == 'info' and 'OpenAI request ' in entry.message and '|' in entry.message for entry in events),
                             'Warnings': sum(entry.level.value == 'warning' for entry in events),
                             'Errors': sum(entry.level.value == 'error' for entry in events)})
            st.table(pd.DataFrame(rows))
            st.caption('Stage counts are derived from activity logs; the total request budget includes other calls. Diagnostics make no API requests.')

    def _results(self, record: ExperimentMetadata, values: dict[str, Any]) -> None:
        """Present actual execution artifacts separately from workflow progress."""
        root = self.orchestrator.storage.files(record.experiment_id)
        paths = self.orchestrator.storage.artifacts(record.experiment_id)
        # Generated data and metadata are not statistical result tables.
        paths = [path for path in paths if path.relative_to(root).parts[0] != 'data']
        by_name = {path.name: path for path in paths if path.parent == root}
        result = values.get('execution_result')
        if result:
            allowed = set(result.artifacts)
            outputs = [path for path in paths if str(path.relative_to(root)) in allowed]
        else:
            outputs = [path for path in paths if path.name not in ('metadata.json', 'data_manifest.json', 'evaluation.json')]
        if record.status != Status.COMPLETED:
            st.warning('Execution produced outputs, but the full research workflow has not completed. Findings may be preliminary or unaudited.')
        report = ''
        if record.status == Status.COMPLETED and 'experiment.md' in by_name:
            path = by_name['experiment.md']
            if path.stat().st_size <= 2_000_000:
                report = self._safe_markdown(path.read_text(encoding='utf-8'))
        metrics = result.metrics if result else {}
        if not metrics and 'metrics.json' in by_name:
            try:
                path = by_name['metrics.json']
                if path.stat().st_size <= 2_000_000:
                    raw = json.loads(path.read_text(encoding='utf-8'))
                    if isinstance(raw, dict):
                        metrics = raw
            except (OSError, ValueError):
                pass
        rows = metric_rows(metrics)
        tabs = st.tabs(['Summary', 'Statistical results', 'Figures', 'Research report', 'Implementation'])
        with tabs[0]:
            st.markdown('**Key findings**')
            assessment = values.get('results_evaluation')
            if (not assessment and record.status == Status.COMPLETED and 'evaluation.json' in by_name
                    and by_name['evaluation.json'].stat().st_size <= 2_000_000):
                try:
                    from utils.models import Evaluation
                    assessment = Evaluation.model_validate_json(by_name['evaluation.json'].read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    pass
            if assessment and assessment.summary:
                st.write(assessment.summary)
                st.caption('Results evaluator · ' + assessment.decision.value)
            elif report:
                # Extract a genuine report section, not generated placeholder conclusions.
                match = re.search(r'(?im)^#{1,6}\s+(?:executive summary|abstract|key findings)\s*\n([\s\S]*?)(?=\n#{1,6}\s|\Z)', report)
                if match:
                    st.markdown(match.group(1).strip())
                else:
                    st.caption('Read the full research report for the evaluated findings.')
            else:
                st.caption('No evaluated findings are available yet.')
            if rows:
                st.markdown('**Recorded metrics**')
                st.table(pd.DataFrame(rows[:12]))
                if len(rows) > 12:
                    st.caption('Additional metrics are available in Statistical results.')
            if report:
                for title, pattern in (('Baseball implications', r'baseball (?:interpretation|implications)|practical implications'), ('Research questions answered', r'research questions answered|findings by research question')):
                    match = re.search(r'(?im)^#{1,6}\s+(?:' + pattern + r')\s*\n([\s\S]*?)(?=\n#{1,6}\s|\Z)', report)
                    if match:
                        st.markdown('**' + title + '**')
                        st.markdown(match.group(1).strip())
            for key, title in (('responsible_ai_evaluation', 'Limitations and responsible use'),):
                if values.get(key):
                    st.markdown('**' + title + '**')
                    self._evaluation_details(values[key])
            with st.expander('Responsible AI review history'):
                for key, label in (('evidence_audit', 'Evidence and data'), ('methodology_audit', 'Methodology'), ('safety_evaluation', 'Pre-execution safety'), ('responsible_ai_evaluation', 'Results'), ('report_evaluation', 'Final report')):
                    if values.get(key):
                        st.markdown('**' + label + '**')
                        self._evaluation_details(values[key])
        with tabs[1]:
            if rows:
                st.table(pd.DataFrame(rows))
            if metrics:
                with st.expander('Complete structured metrics'):
                    st.json(metrics)
            tables = [path for path in outputs if path.suffix.lower() == '.csv']
            for path in tables:
                with st.expander(str(path.relative_to(root)), expanded=len(tables) == 1):
                    try:
                        if path.stat().st_size <= 10_000_000:
                            frame = pd.read_csv(path, nrows=101)
                            st.table(frame.head(100))
                            if len(frame) > 100:
                                st.caption('First 100 rows shown.')
                        else:
                            st.caption('Table exceeds the in-app preview size limit.')
                    except (OSError, ValueError, pd.errors.ParserError):
                        st.caption('Table preview unavailable.')
            if not metrics and not tables:
                st.caption('No numerical results were recorded in a supported format.')
        with tabs[2]:
            figures = [path for path in outputs if path.suffix.lower() in ('.png', '.jpg', '.jpeg') and path.stat().st_size <= 15_000_000]
            for path in figures:
                st.image(path.read_bytes(), caption=str(path.relative_to(root)))
            if not figures:
                st.caption('No generated figures available.')
        with tabs[3]:
            if report:
                st.markdown(report)
            else:
                st.caption('No audited final report available.')
        with tabs[4]:
            design = values.get('experiment_design')
            if design:
                with st.expander('Statistical methodology'):
                    self._plan(design.model_dump(mode='json'))
                    self._feature_table(design)
            for name, title in ((Constants.PYTHON_FILENAME, 'Python implementation'), ('data_manifest.json', 'Data provenance'), ('requirements.txt', 'Dependencies')):
                path = by_name.get(name)
                if path and path.stat().st_size <= 2_000_000:
                    with st.expander(title):
                        st.code(path.read_text(encoding='utf-8'), language='python' if name.endswith('.py') else 'json' if name.endswith('.json') else None)
            st.caption('Experiment artifacts remain in the local experiment directory.')

    @staticmethod
    def _feature_table(design: Any) -> None:
        """Display the source columns supporting the proposed features.

        @params {Any} design: Validated experiment design.
        @returns {None}:
        """
        st.markdown('**Feature availability**')
        schemas = {item.url: item for item in design.datasets if item.verified}
        mappings = {item.feature: item for item in design.feature_mapping}
        issues = feature_issues(design)
        for feature in design.features:
            item = mappings.get(feature)
            verified = bool(item and not any(issue.startswith(feature + ':') for issue in issues))
            label = (':green[Derivable]' if verified and item.derivation else
                     ':green[Available]' if verified else ':red[Unsupported]')
            left, right = st.columns([4, 1])
            left.write(feature + (' (target)' if feature == design.target_feature else ''))
            right.markdown(label)
            if item:
                sources = [(item.dataset_url, item.columns)] + [
                    (source.dataset_url, source.columns) for source in item.additional_sources]
                for url, columns in sources:
                    dataset = schemas.get(url)
                    st.caption((dataset.name if dataset else url) + ' · ' + ', '.join(columns))
                if item.derivation:
                    st.caption(item.derivation)
                if item.join_keys:
                    st.caption('Join: ' + item.join_keys)
        for issue in issues:
            st.caption(issue)
        st.caption('Availability checks source columns; statistical correctness is reviewed separately.')

    @st.fragment(run_every=1.0)
    def _stage_log(self, phase: WorkflowPhase, active: bool, record: ExperimentMetadata) -> None:
        """Display timestamped events associated with the selected phase.

        @params {WorkflowPhase} phase: Selected workflow phase.
        @params {bool} active: Whether session events belong to this experiment.
        @returns {None}:
        """
        entries = [entry for entry in self._entries(record, active) if entry.phase == phase]
        if not entries:
            st.caption('No log entries for this stage.')
            return

        chicago = ZoneInfo('America/Chicago')
        colors = {'info': '#0E3386', 'success': '#15803D',
                  'warning': '#A16207', 'error': '#B91C1C'}
        rows: list[str] = []
        for entry in entries:
            level = entry.level.value
            stamp = entry.timestamp.astimezone(chicago).strftime('%I:%M:%S %p').lstrip('0')
            component = escape(str(entry.component).replace('_', ' ').title())
            message = escape(entry.message)
            if len(entry.message) > 500 or '\n' in entry.message:
                preview = escape(entry.message.splitlines()[0][:120])
                message = (f'<details><summary>{preview}</summary>'
                           f'<pre>{message}</pre></details>')
            rows.append(
                f'<div class="research-log-row">'
                f'<span class="research-log-time">{stamp}</span>'
                f'<strong style="color:{colors.get(level, "#64748B")}">'
                f'{escape(level.upper())}</strong>'
                f'<div class="research-log-message">'
                f'<strong>{component}:</strong> {message}</div></div>'
            )
        st.caption('Chicago time · ' + entries[-1].timestamp.astimezone(chicago).strftime('%B %d, %Y'))
        st.html('<div class="research-log">' + ''.join(rows) + '</div>')

    @st.fragment(run_every=1.0)
    def _current_activity(self, record: ExperimentMetadata, active: bool) -> None:
        """Display the actual graph operation and latest stage events.

        @params {ExperimentMetadata} record: Selected experiment.
        @params {bool} active: Whether the session worker belongs to this record.
        @returns {None}:
        """
        if not active:
            status = 'Interrupted' if record.status in (Status.RUNNING, Status.WAITING_FOR_USER) else record.status.value.replace('_', ' ').title()
            st.caption(status)
            return
        record = self.orchestrator.record or record
        node = self.orchestrator.current_node
        phase = self._current_phase()
        values = self.orchestrator.visible_values()
        entries = [entry for entry in self.orchestrator.log.get_entries() if entry.phase == phase]
        actions = {
            'research_planner': 'Defining the research objective and scope',
            'literature_researcher': 'Discovering and retrieving relevant literature',
            'research_evaluator': 'Evaluating source relevance and evidence sufficiency',
            'data_researcher': 'Discovering datasets and inspecting their schemas',
            'data_scientist': 'Designing the statistical methodology',
            'evidence_integrity_review': 'Responsible AI review of research evidence and data',
            'experiment_design_review': 'Independent review of the proposed experimental design',
            'methodology_integrity_review': 'Responsible AI review of the proposed methodology',
            'python_developer': 'Generating the Python implementation',
            'experiment_evaluator': 'Checking implementation against methodology',
            'code_evaluation': 'Checking syntax, code quality and dependencies',
            'safety_evaluation': 'Auditing the implementation before execution',
            'execution': 'Executing the validated experiment',
            'results_evaluator': 'Evaluating actual results',
            'responsible_ai_evaluator': 'Auditing evidence, limitations and reproducibility',
            'research_writer': 'Writing the research report',
            'report_evaluation': 'Auditing the research report',
        }
        with st.container(border=True):
            if self.orchestrator.busy and self.orchestrator.config.cancel.is_set():
                st.markdown(':orange[**Stopping…**]')
                st.caption('An in-flight request may need to finish before cancellation completes.')
            elif record.status == Status.WAITING_FOR_USER:
                st.markdown(':orange[**Awaiting your input**]')
                st.write(node.replace('_', ' ').title())
            elif self.orchestrator.busy:
                action = actions.get(node, node.replace('_', ' ').title())
                if node == 'python_developer' and values.get('repair_attempts', 0):
                    action = 'Revising the Python implementation'
                st.markdown('**' + action + '**')
                st.caption(node.replace('_', ' ').title())
                if phase == WorkflowPhase.RESEARCH:
                    st.caption(f"Discovery attempt {min(3, values.get('research_attempts', 0) + (node == 'literature_researcher'))}/3")
                elif phase == WorkflowPhase.DATA and node == 'data_researcher':
                    st.caption(f"Discovery attempt {min(3, values.get('data_attempts', 0) + 1)}/3")
                elif phase == WorkflowPhase.DEVELOPMENT and values.get('repair_attempts', 0):
                    st.markdown(f":orange[Repair {values['repair_attempts']}/3]")
                    if values.get('repair_feedback'):
                        with st.expander('Evaluator feedback'):
                            st.write(values['repair_feedback'])
                if phase == WorkflowPhase.METHODOLOGY and values.get('methodology_revisions', 0):
                    st.markdown(f":orange[Revision {values['methodology_revisions']}/3]")
                if phase == WorkflowPhase.EVALUATION and (values.get('report_attempts', 0) or values.get('results_attempts', 0)):
                    st.caption(f"Results corrections: {values.get('results_attempts', 0)}/3 · Report corrections: {values.get('report_attempts', 0)}/3")
                if phase == WorkflowPhase.DATA and values.get('data_gap'):
                    st.caption('Reason for additional discovery: ' + values['data_gap'][:300])
                if phase == WorkflowPhase.RESEARCH and values.get('research_evaluation'):
                    assessment = values['research_evaluation']
                    if assessment.decision.value != 'approve':
                        st.caption('Evidence gap: ' + assessment.summary[:300])
                if entries:
                    st.caption(entries[-1].message.splitlines()[0][:300])
                st.caption(f"OpenAI requests: {self.orchestrator.config.requests_used}/{self.orchestrator.config.max_requests}")
            else:
                status = record.status.value.replace('_', ' ').title()
                if status in ('Failed', 'Blocked') and failed_phase(record, values, phase) == WorkflowPhase.EXECUTION:
                    result = values.get('execution_result')
                    if result and result.status == Status.BLOCKED:
                        status = 'Execution blocked'
                st.markdown('**' + status + '**')
            if (self.orchestrator.busy or record.status == Status.WAITING_FOR_USER) and st.session_state.get('workflow_stage') != phase:
                if st.button('View current stage', key='current_stage_jump'):
                    st.session_state['workflow_stage'] = phase
                    st.session_state['follow_current_stage'] = True
                    st.session_state['stage_view'] = 'Overview'
                    st.rerun()

    @st.fragment(run_every=1.0)
    def _refresh(self, active: bool) -> None:
        """Refresh the live view when the worker or its output changes.

        @params {bool} active: Whether the selected run has a live worker.
        @returns {None}:
        """
        if active:
            record = self.orchestrator.record
            signature = (self.orchestrator.busy, self.orchestrator.current_node,
                         record.status if record else None,
                         tuple(record.visited_phases) if record else (),
                         tuple(self.orchestrator.visible_values().get(key, 0) for key in ('research_attempts', 'data_attempts', 'repair_attempts', 'methodology_revisions', 'report_attempts', 'results_attempts', 'evidence_audit_attempts')))
            if st.session_state.get('refresh_signature') != signature:
                st.session_state['refresh_signature'] = signature
                st.rerun()

    @staticmethod
    def _how_it_works() -> None:
        """Render the interactive workflow and research controls.

        @returns {None}:
        """
        st.subheader('How it works')
        st.write('Baseball Research takes a baseball research question and produces an isolated, self-contained experiment. '
                 'It uses AI agents to conduct literature research, discover datasets, develop statistical methodologies, implement experiments and evaluate results. '
                 'A central orchestrator coordinates the workflow, incorporating user feedback and independent evaluations.')
        st.iframe(WORKFLOW_HTML, height=1070)
        st.markdown('#### Orchestration')
        st.write('LangGraph manages transitions between agents using shared state. User decisions, '
                 'evaluation results and execution errors determine the next action. The diagram '
                 'shows the main path and representative revision loops; additional approval '
                 'gates handle limited evidence, unresolved data gaps and inherent limitations.')
        st.caption('LangGraph · LangChain · OpenAI · RAG · Python')
        st.markdown('#### Research controls')
        controls = (
            ('Human-in-the-loop', 'Review research scope and independently assessed methodologies before proceeding. Pending decisions and their history appear in Research decisions.'),
            ('Checkpointing', 'Resume eligible interrupted experiments from saved workflow state. An unfinished operation may need to repeat.'),
            ('Isolated execution', 'Generated Python runs in an independent, restricted experiment environment. Execution is blocked if confinement fails.'),
            ('Evaluation and repair', 'Responsible AI reviews evidence and data, methodology and results; existing safety and final-report audits remain. The Experiment Evaluator reviews design and implementation. Repairs are bounded and style warnings are nonblocking.'),
        )
        for index in range(0, len(controls), 2):
            for column, (heading, description) in zip(st.columns(2), controls[index:index + 2]):
                with column.container(border=True):
                    st.markdown('**' + heading + '**')
                    st.write(description)
        st.markdown('#### Experiment outputs')
        st.write('Research findings, methodology, Python implementation, data provenance, '
                 'actual statistical results, figures and final report, where available. '
                 'Workflow checkpoints and logs are saved locally for continuation. Results is a presentation view after the seven processing stages. '
                 'Research decisions is the only place to submit stage-specific input; Diagnostics displays actual checks and workflow events. '
                 'Experiment diagnostics is available within Researcher. All outputs are viewed in the application or stored locally.')

    def run(self) -> None:
        """Renders three top-level views and the selected experiment's current stage.

        @returns {None}:
        """
        records = self.orchestrator.storage.history()
        if 'main_page' not in st.session_state:
            st.session_state['main_page'] = 'Researcher' if self.selected else 'Experiments'
        navigation = st.columns([1.2, 1.2, 1.4, 4, 1], vertical_alignment='center')
        for column, page in zip(navigation, ('Experiments', 'Researcher', 'How it works')):
            if column.button(page, key='page_' + page.replace(' ', '_'), width='content',
                             type='primary' if st.session_state['main_page'] == page else 'secondary'):
                st.session_state['main_page'] = page
                st.rerun()
        current = self.orchestrator.record
        if current and (self.orchestrator.busy or current.status == Status.WAITING_FOR_USER):
            stopping = self.orchestrator.config.cancel.is_set()
            if navigation[-1].button('Stopping…' if stopping else 'Stop', key='stop_run', disabled=stopping, width='content'):
                self.orchestrator.stop()
                st.rerun()
        self._refresh(bool(current))
        if st.session_state['main_page'] == 'Experiments':
            self._experiments(records)
            return
        if st.session_state['main_page'] == 'How it works':
            self._how_it_works()
            return
        record = next((item for item in records if item.experiment_id == self.selected), None)
        if not record:
            self._landing()
            return
        active = bool(self.orchestrator.record and record.experiment_id == self.orchestrator.record.experiment_id)
        st.markdown('### ' + record.question)
        self._current_activity(record, active)
        count = len(record.visited_phases)
        description = f'{count}/{len(WorkflowPhase)} stages completed'
        percentage = min(100, max(0, 100 * count / len(WorkflowPhase)))
        st.markdown(f'<div role="progressbar" aria-label="Workflow progress" aria-valuemin="0" aria-valuemax="100" aria-valuenow="{percentage:.1f}" style="height:7px;background:#E5E7EB;border-radius:5px;overflow:hidden"><div style="height:100%;background:#15803D;width:{percentage:.2f}%"></div></div>', unsafe_allow_html=True)
        st.caption(description)
        self._workspace(record, active)
        if st.session_state.get('workflow_stage') == 'Results' or st.session_state.get('stage_view') == 'Overview':
            self._experiment_diagnostics(record, active)
        st.markdown('<div id="stage-bottom"></div>', unsafe_allow_html=True)
        st.markdown('<a href="#stage-top" target="_self">Back to top</a>', unsafe_allow_html=True)


if __name__ == '__main__':
    StreamlitApp().run()
