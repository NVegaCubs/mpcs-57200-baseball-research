from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from threading import Lock, Thread
from time import monotonic
from typing import Any, Iterator
import json
import hashlib
import re
import shutil

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot, interrupt

from model.agents import (DataResearcher, DataScientist, ExperimentEvaluator,
                    LiteratureResearcher, PythonDeveloper, ResearchEvaluator,
                    ResearchPlanner, ResearchWriter, ResponsibleAIEvaluator,
                    ResultsEvaluator)
from model.config import Config
from model.request_policy import transient_failure
from data.sources import BaseballData, ResearchData
from experiment.execution import ExperimentExecutor
from utils.log import Log
from experiment.quality import Quality
from experiment.design import feature_issues, design_contract_issues, design_requirements
from experiment.catalog import recoverable_candidates
from model.rag import RAG
from utils.security import Security
from experiment.storage import ExperimentStorage
from experiment.checkpoints import CheckpointFiles
from utils.constants import Constants
from utils.enums import AgentType, EvaluationDecision, Stage, Status, UserDecision, WorkflowPhase
from utils.models import Approval, Evaluation, ExperimentMetadata, ResearchState
from utils.exceptions import ApplicationError
from utils.workflow import (phase_for, execution_succeeded, execution_destination,
                            evaluation_approved, normalize_approved_findings, independent_review_destination,
                            bounded_retry, design_digest, code_digest)


class Orchestrator:
    """Coordinates the research workflow using LangGraph."""

    def __init__(self, config: Config) -> None:
        """Creates shared services and compiles the research workflow.

        @params {Config} config: Runtime settings, credentials and request limits.
        @returns {None}:
        """
        self.config = config
        self.log = Log()
        self.security = Security(Path(__file__).resolve().parent)
        self.storage = ExperimentStorage(self.security)
        self.rag = RAG(config, self.log)
        self.research_data = ResearchData(config, self.log)
        self.baseball_data = BaseballData(self.research_data, self.log, self.security)
        self.quality = Quality(self.log, self.security)
        self.executor = ExperimentExecutor(config, self.log, self.security, config.cancel)
        classes = (ResearchPlanner, LiteratureResearcher, ResearchEvaluator, DataResearcher,
                   DataScientist, PythonDeveloper, ExperimentEvaluator, ResultsEvaluator,
                   ResponsibleAIEvaluator, ResearchWriter)
        self.agents = {kind.agent_type: kind(config, self.log, self.rag, self.research_data,
                                             self.baseball_data) for kind in classes}
        self._checkpoint: CheckpointFiles | None = None
        self.graph = self._build_graph()
        self.record: ExperimentMetadata | None = None
        self._worker: Thread | None = None
        self._thread_id = ''
        self._current_node = ''
        self._visible: dict[str, Any] = {}
        self._view_lock = Lock()

    @property
    def graph_config(self) -> dict[str, Any]:
        """Returns the configuration for a experiment checkpoint.

        @returns {dict[str, Any]}: Current thread ID and bounded graph recursion.
        """
        return {'configurable': {'thread_id': self._thread_id}, 'recursion_limit': 200}

    @property
    def busy(self) -> bool:
        """Indicates whether the current experiment has an active worker thread.

        @returns {bool}: True while graph execution is active.
        """
        return self._worker is not None and self._worker.is_alive()

    @property
    def current_node(self) -> str:
        """Exposes the current stage for the interface without inspecting private reasoning.

        @returns {str}: Most recent workflow node label.
        """
        return self._current_node

    def _build_graph(self) -> CompiledStateGraph:
        """Registers the specialized agents, approval gates and deterministic services.

        Every nonterminal node returns an explicit next-node value. Routing is
        centralized rather than allowing agents to invoke each other.

        @returns {CompiledStateGraph}: Compiled LangGraph workflow.
        """
        graph = StateGraph(ResearchState)
        for agent_type in self.agents:
            graph.add_node(agent_type.value, partial(self._bounded_node, agent_type, partial(self._run_agent, agent_type)))
        gates = (Stage.CLARIFICATION, Stage.RESEARCH_APPROVAL, Stage.LIMITED_EVIDENCE,
                 Stage.RESEARCH_DECISION, Stage.DATA_DECISION, Stage.METHODOLOGY_DECISION,
                 Stage.DESIGN_APPROVAL, Stage.LIMITATION_APPROVAL)
        for stage in gates:
            graph.add_node(stage.value, partial(self._bounded_node, stage, partial(self._gate, stage)))
        services = {Stage.EVIDENCE_AUDIT: partial(self._review_checkpoint, Stage.EVIDENCE_AUDIT),
                    Stage.DESIGN_REVIEW: partial(self._review_checkpoint, Stage.DESIGN_REVIEW),
                    Stage.METHODOLOGY_AUDIT: partial(self._review_checkpoint, Stage.METHODOLOGY_AUDIT),
                    Stage.CODE_EVALUATION: self._code_evaluation,
                    Stage.SAFETY_EVALUATION: self._safety_evaluation,
                    Stage.EXECUTION: self._execution,
                    Stage.REPORT_EVALUATION: self._report_evaluation,
                    Stage.FINISH: self._finish, Stage.FAILURE: self._failure}
        for stage, method in services.items():
            graph.add_node(stage.value, partial(self._bounded_node, stage, method))
        graph.add_edge(START, AgentType.RESEARCH_PLANNER.value)
        destinations = {item.value: item.value for item in (*self.agents.keys(), *gates, *services.keys())}
        destinations[END] = END
        for node in destinations:
            if node != END:
                graph.add_conditional_edges(node, self._route, destinations)
        allowed_types = [
            ('utils.enums', name) for name in (
                'AgentType', 'Stage', 'Status', 'EvaluationDecision', 'LogLevel',
                'ResearchSource', 'DatasetSource', 'QuestionType', 'UserDecision',
                'WorkflowPhase', 'WorkspaceTab',
            )
        ] + [
            ('utils.models', name) for name in (
                'ClarificationQuestion', 'ClarificationAnswer', 'Approval', 'ResearchPlan',
                'ResearchPaper', 'ResearchChunk', 'RetrievalResult', 'Dataset', 'ExperimentDesign', 'FeatureMapping', 'FeatureSource',
                'Evaluation', 'CheckResult', 'ExecutionResult', 'ExperimentFiles', 'LogEntry',
                'ResearchState', 'ExperimentMetadata', 'SearchQueries', 'CodeSection',
                'DatasetSelection', 'SourceSelection',
            )
        ]
        serializer = JsonPlusSerializer(allowed_msgpack_modules=allowed_types,
                                        pickle_fallback=False)
        saver = (SqliteSaver(self._checkpoint.connection, serde=serializer)
                 if self._checkpoint else InMemorySaver(serde=serializer))
        return graph.compile(checkpointer=saver)

    def _bounded_node(self, node: AgentType | Stage, action, state: ResearchState) -> dict[str, Any]:
        """Enforce cumulative progress limits across graph interrupts and resumes."""
        if node == Stage.FAILURE:
            return action(state)
        if state.workflow_transitions >= Constants.MAX_WORKFLOW_TRANSITIONS:
            self._enter(node)
            return {'error': 'Cumulative workflow transition limit reached; no further retries permitted.',
                    'next_node': Stage.FAILURE.value}
        exhausted = ((node == AgentType.DATA_RESEARCHER and state.data_attempts >= Constants.MAX_DATA_ATTEMPTS)
                     or (node == AgentType.LITERATURE_RESEARCHER and state.research_attempts >= Constants.MAX_RESEARCH_ATTEMPTS))
        if exhausted:
            self._enter(node)
            return {'error': f'Cumulative discovery limit reached: {node.value}.', 'next_node': Stage.FAILURE.value}
        update = action(state)
        return update | {'workflow_transitions': state.workflow_transitions + 1}

    @staticmethod
    def _route(state: ResearchState) -> str:
        """Returns the next explicitly selected graph node.

        @params {ResearchState} state: Current validated graph state.
        @returns {str}: Graph node name or terminal sentinel.
        """
        return state.next_node or END

    def _enter(self, node: AgentType | Stage) -> None:
        """Records actual stage transitions and checks for cancellation before work.

        @params {AgentType | Stage} node: Agent or deterministic workflow stage.
        @returns {None}:
        """
        self._current_node = node.value
        self.log.set_phase(phase_for(node.value))
        phase = phase_for(node.value)
        reserve = {WorkflowPhase.PLANNING: 24, WorkflowPhase.RESEARCH: 24, WorkflowPhase.DATA: 22, WorkflowPhase.METHODOLOGY: 14, WorkflowPhase.DEVELOPMENT: 5}.get(phase, 0)
        self.config.reserved_for_later = min(reserve, self.config.max_requests // 3)
        if self.config.cancel.is_set():
            raise RuntimeError('Experiment cancelled.')
        self.log.info('Orchestrator', f'Starting {node.value.replace("_", " ")}.')

    @staticmethod
    def _approved(evaluation: Evaluation | None) -> bool:
        """Checks the fixed evaluation gate and unresolved issue list.

        @params {Evaluation | None} evaluation: Independent evaluation output.
        @returns {bool}: True only if approval was explicit and issues are empty.
        """
        return evaluation_approved(evaluation)

    def _repair(self, state: ResearchState, feedback: str) -> dict[str, Any]:
        """Routes a failed code check to a bounded repair or terminal failure.

        @params {ResearchState} state: Current experiment and repair counter.
        @params {str} feedback: Actual failed requirements or execution errors.
        @returns {dict[str, Any]}: Updated repair counter and next graph node.
        """
        from experiment.compatibility import candidate_identity, repair_stage
        identity = candidate_identity(state.generated_code, state.dependencies)
        key = identity + '\n' + feedback
        stage = repair_stage(feedback)
        stage_attempts = sum(repair_stage(item) == stage for item in state.repair_feedback_history)
        # Permit progress across distinct failure stages, not unbounded retries.
        total_limit = 2 * Constants.MAX_REPAIR_ATTEMPTS
        if (stage_attempts >= Constants.MAX_REPAIR_ATTEMPTS or
                not bounded_retry(key, state.repair_failure_keys, state.repair_attempts, total_limit)):
            self.log.warning('Orchestrator', f'Code repair stopped ({stage}: {stage_attempts}/{Constants.MAX_REPAIR_ATTEMPTS}; total {state.repair_attempts}/{total_limit}): {feedback[:1600]}')
            return {'error': feedback, 'next_node': Stage.FAILURE.value}
        self.log.warning('Orchestrator', f'Code repair requested ({stage}: {stage_attempts + 1}/{Constants.MAX_REPAIR_ATTEMPTS}; total {state.repair_attempts + 1}/{total_limit}): {feedback[:1600]}')
        return {'repair_attempts': state.repair_attempts + 1, 'repair_feedback': feedback,
                'repair_feedback_history': state.repair_feedback_history + [feedback],
                'repair_failure_keys': state.repair_failure_keys + [key],
                'failed_code_digests': list(dict.fromkeys(state.failed_code_digests + [identity])),
                'code_check': None, 'safety_evaluation': None, 'approved_code_digest': '',
                'next_node': AgentType.PYTHON_DEVELOPER.value}

    def _revise_methodology(self, state: ResearchState, feedback: str) -> dict[str, Any]:
        """Route a bounded correction without resetting prior attempts."""
        self.log.warning('Orchestrator', f'Methodology revision requested: {feedback[:1600]}')
        if not bounded_retry(feedback, state.methodology_feedback_history, state.methodology_revisions, Constants.MAX_METHODOLOGY_REVISIONS):
            return {'gate_message': feedback, 'next_node': Stage.METHODOLOGY_DECISION.value}
        return {'methodology_revisions': state.methodology_revisions + 1,
                'methodology_feedback_history': state.methodology_feedback_history + [feedback],
                'approved_design_digest': '', 'approved_code_digest': '',
                'user_feedback': feedback, 'next_node': AgentType.DATA_SCIENTIST.value}

    def _request_data(self, state: ResearchState, feedback: str) -> dict[str, Any]:
        """Acquire essential missing inputs only within the cumulative discovery limit."""
        if not bounded_retry(feedback, state.data_feedback_history, state.data_attempts, Constants.MAX_DATA_ATTEMPTS):
            return self._revise_methodology(state, 'Unresolved essential input: ' + feedback + '\nUse verified alternatives or explain infeasibility; do not repeat an exhausted search.') | {'data_gap': feedback}
        return {'data_gap': feedback, 'data_override': False,
                'data_feedback_history': state.data_feedback_history + [feedback],
                'approved_design_digest': '', 'approved_code_digest': '',
                'next_node': AgentType.DATA_RESEARCHER.value}

    def _run_agent(self, kind: AgentType, state: ResearchState) -> dict[str, Any]:
        """Executes one agent and routes its output through the agreed workflow.

        @params {AgentType} kind: Specialized agent to invoke.
        @params {ResearchState} state: Current validated experiment state.
        @returns {dict[str, Any]}: Agent outputs and explicitly selected next node.
        """
        if kind in (AgentType.RESULTS_EVALUATOR, AgentType.RESPONSIBLE_AI_EVALUATOR, AgentType.RESEARCH_WRITER) and not execution_succeeded(state.execution_result):
            self._enter(Stage.EXECUTION)
            message = (state.execution_result.stderr if state.execution_result else '') or 'Evaluation prevented: no verified successful execution.'
            return {'error': message, 'next_node': Stage.FAILURE.value}
        self._enter(kind)
        if kind == AgentType.PYTHON_DEVELOPER and (not state.approved_design_digest or state.approved_design_digest != design_digest(state.experiment_design)):
            return {'error': 'Development prevented: methodology approval is missing or stale.', 'next_node': Stage.FAILURE.value}
        started = monotonic()
        update = self.agents[kind].run(state)
        if self.config.cancel.is_set():
            raise RuntimeError("Experiment cancelled.")
        current = state.model_copy(update=update)
        route: dict[str, Any] = {}
        if kind == AgentType.RESEARCH_PLANNER:
            plan = current.research_plan
            if not plan.objective.strip() or not plan.approach.strip():
                if current.planner_attempts < Constants.MAX_REPAIR_ATTEMPTS:
                    self.log.warning(kind.value, 'Research plan missing objective or approach; requesting correction.')
                    route = {'planner_attempts': current.planner_attempts + 1,
                             'user_feedback': 'Provide a nonempty objective and detailed proposed investigation. ' + state.user_feedback,
                             'next_node': AgentType.RESEARCH_PLANNER.value}
                else:
                    route = {'error': 'Research plan remained incomplete after corrections.', 'next_node': Stage.FAILURE.value}
            else:
                route = {'next_node': Stage.CLARIFICATION.value if plan.clarifications else Stage.RESEARCH_APPROVAL.value}
        elif kind == AgentType.LITERATURE_RESEARCHER:
            route = {'next_node': AgentType.RESEARCH_EVALUATOR.value, 'evidence_audit': None, 'design_review': None, 'methodology_audit': None}
        elif kind == AgentType.RESEARCH_EVALUATOR:
            if self._approved(current.research_evaluation) or current.evidence_override:
                route = {'next_node': AgentType.DATA_RESEARCHER.value}
            elif current.research_attempts < Constants.MAX_RESEARCH_ATTEMPTS:
                assessment = current.research_evaluation
                self.log.warning(kind.value, f'Insufficient evidence; research attempt {current.research_attempts + 1}/{Constants.MAX_RESEARCH_ATTEMPTS}.')
                route = {'user_feedback': assessment.summary + '\n' + '\n'.join(assessment.issues + assessment.recommendations),
                         'next_node': AgentType.LITERATURE_RESEARCHER.value}
            elif (not current.limited_evidence_reviewed and not current.allow_limited_sources
                  and any(not item.full_text and item.abstract for item in current.research_sources)):
                route = {'next_node': Stage.LIMITED_EVIDENCE.value}
            else:
                route = {'next_node': Stage.RESEARCH_DECISION.value}
        elif kind == AgentType.DATA_RESEARCHER:
            update.update(evidence_audit=None, design_review=None, methodology_audit=None)
            if not any(item.verified for item in current.datasets):
                if current.data_attempts < Constants.MAX_DATA_ATTEMPTS:
                    self.log.warning(kind.value, f'Data requirements unmet; discovery attempt {current.data_attempts + 1}/{Constants.MAX_DATA_ATTEMPTS}.')
                    route = {'user_feedback': 'Find alternatives for: ' + current.data_gap,
                             'next_node': AgentType.DATA_RESEARCHER.value}
                else:
                    route = {'next_node': Stage.DATA_DECISION.value}
            else:
                if current.data_gap:
                    self.log.info(kind.value, 'Verified candidates retained; potential coverage gaps will be resolved during methodology review.')
                route = {'next_node': Stage.EVIDENCE_AUDIT.value}
        elif kind == AgentType.DATA_SCIENTIST:
            update.update(design_review=None, methodology_audit=None)
            candidate = current.experiment_design
            if candidate is None:
                return self._revise_methodology(current, 'No methodology was produced.')
            issues = design_contract_issues(candidate)
            essential = design_requirements(candidate)
            # Unclassified legacy text is evidence for independent review, not a blocker.
            if candidate.additional_data:
                candidate.limitations = list(dict.fromkeys(candidate.limitations + [candidate.additional_data]))
                candidate.additional_data = ''
            self.log.info(kind.value, f'Methodology candidate: {len(candidate.features)} features, {len(candidate.datasets)} datasets.')
            if essential:
                feedback = '\n'.join(essential)
                if current.data_override:
                    route = self._revise_methodology(current, 'Resolve the essential gaps by a feasible scope revision or explain why the objective cannot be answered: ' + feedback)
                else:
                    route = self._request_data(current, feedback)
            elif issues:
                if (state.experiment_design is not None and not design_contract_issues(state.experiment_design)
                        and not design_requirements(state.experiment_design)
                        and state.experiment_design.datasets == current.datasets):
                    update.pop('experiment_design', None)
                route = self._revise_methodology(current, '\n'.join(issues))
            else:
                route = {'next_node': Stage.DESIGN_REVIEW.value if self._approved(current.evidence_audit) else Stage.EVIDENCE_AUDIT.value}
            route.update(approved_design_digest='', approved_code_digest='')
        elif kind == AgentType.PYTHON_DEVELOPER:
            route = {'next_node': AgentType.EXPERIMENT_EVALUATOR.value, 'code_check': None, 'safety_evaluation': None, 'approved_code_digest': '', 'execution_result': None, 'results_evaluation': None}
            from experiment.compatibility import candidate_identity
            if state.repair_feedback and candidate_identity(current.generated_code, current.dependencies) in (state.failed_code_digests + [candidate_identity(state.generated_code, state.dependencies)]):
                update.pop('generated_code', None)
                update.pop('dependencies', None)
                original = next((item for item in reversed(state.repair_feedback_history) if not item.startswith('Repair returned previously failed code')), state.repair_feedback)
                detail = update.pop('repair_feedback', '')
                route = self._repair(state, 'Repair returned previously failed code or only formatting changes. Correct the actual defect before retrying.\n' + (detail + '\n' if detail else '') + original[:20000])
        elif kind == AgentType.EXPERIMENT_EVALUATOR:
            assessment = normalize_approved_findings(current.experiment_evaluation)
            update['experiment_evaluation'] = assessment
            if self._approved(assessment):
                route = {'next_node': Stage.CODE_EVALUATION.value}
            else:
                route = self._repair(current, assessment.summary + '\n' + '\n'.join(assessment.blocking_issues + assessment.issues + assessment.recommendations))
        elif kind == AgentType.RESULTS_EVALUATOR:
            assessment = normalize_approved_findings(current.results_evaluation)
            update['results_evaluation'] = assessment
            if self._approved(assessment):
                route = {'next_node': AgentType.RESPONSIBLE_AI_EVALUATOR.value}
            elif current.results_attempts < Constants.MAX_REPAIR_ATTEMPTS:
                self.log.warning(kind.value, f'Results evaluation needs correction; repair {current.results_attempts + 1}/{Constants.MAX_REPAIR_ATTEMPTS}.')
                route = {'results_attempts': current.results_attempts + 1,
                         'user_feedback': assessment.summary + '\n' + '\n'.join(assessment.blocking_issues + assessment.issues + assessment.recommendations),
                         'next_node': AgentType.RESULTS_EVALUATOR.value}
            else:
                route = {'error': 'Results evaluation unresolved: ' + ('; '.join(assessment.blocking_issues + assessment.issues) or assessment.summary[:300]), 'next_node': Stage.FAILURE.value}
        elif kind == AgentType.RESPONSIBLE_AI_EVALUATOR:
            audit = normalize_approved_findings(current.responsible_ai_evaluation)
            update['responsible_ai_evaluation'] = audit
            if not self._approved(audit):
                route = self._revise_methodology(current, audit.summary + '\n' + '\n'.join(audit.blocking_issues + audit.issues))
            elif audit.requires_user_acknowledgment and not current.limitations_approved:
                route = {'next_node': Stage.LIMITATION_APPROVAL.value}
            else:
                route = {'next_node': AgentType.RESEARCH_WRITER.value}
        elif kind == AgentType.RESEARCH_WRITER:
            route = {'next_node': Stage.REPORT_EVALUATION.value}
        self.log.info('Orchestrator', f'Transition: {kind.value} -> {route.get("next_node", "unknown")}.')
        self.log.success(kind.value, f'Agent operation completed in {monotonic()-started:.1f}s.')
        return update | route

    def _review_checkpoint(self, stage: Stage, state: ResearchState) -> dict[str, Any]:
        """Run an independent review with phase-specific evidence and bounded routing."""
        self._enter(stage)
        if stage == Stage.DESIGN_REVIEW:
            reviewer = self.agents[AgentType.EXPERIMENT_EVALUATOR]
            assessment = reviewer.review_design(state)
        else:
            reviewer = self.agents[AgentType.RESPONSIBLE_AI_EVALUATOR]
            assessment = reviewer.audit(state, 'evidence and data' if stage == Stage.EVIDENCE_AUDIT else 'methodology')
        assessment = normalize_approved_findings(assessment)
        field = {Stage.EVIDENCE_AUDIT: 'evidence_audit', Stage.DESIGN_REVIEW: 'design_review',
                 Stage.METHODOLOGY_AUDIT: 'methodology_audit'}[stage]
        update = {field: assessment}
        feedback = '\n'.join(assessment.blocking_issues + assessment.issues) or assessment.summary
        attempts = state.evidence_audit_attempts if stage == Stage.EVIDENCE_AUDIT else state.methodology_revisions
        limit = Constants.MAX_REPAIR_ATTEMPTS if stage == Stage.EVIDENCE_AUDIT else Constants.MAX_METHODOLOGY_REVISIONS
        destination = independent_review_destination(stage, assessment, attempts, limit)
        if self._approved(assessment):
            if (stage == Stage.EVIDENCE_AUDIT and state.experiment_design is not None
                    and state.experiment_design.datasets == state.datasets
                    and not design_contract_issues(state.experiment_design)
                    and not design_requirements(state.experiment_design)):
                destination = Stage.DESIGN_REVIEW.value
            update['next_node'] = destination
        elif stage == Stage.EVIDENCE_AUDIT:
            if destination == Stage.FAILURE.value:
                if assessment.correction_area == 'data' and any(item.verified for item in state.datasets):
                    update.update(data_gap=feedback, next_node=Stage.DATA_DECISION.value)
                else:
                    update.update(error='Evidence and data review unresolved: ' + feedback, next_node=destination)
            else:
                update.update(evidence_audit_attempts=attempts + 1, user_feedback=feedback, next_node=destination)
                if destination == AgentType.DATA_RESEARCHER.value:
                    if bounded_retry(feedback, state.data_feedback_history, state.data_attempts, Constants.MAX_DATA_ATTEMPTS):
                        update.update(self._request_data(state, feedback))
                    else:
                        update.update(data_gap=feedback, next_node=Stage.DATA_DECISION.value)
                else:
                    update['evidence_override'] = False
        else:
            update.update(self._request_data(state, feedback) if assessment.correction_area == 'data' else self._revise_methodology(state, feedback))
        self.log.info('Orchestrator', f'Transition: {stage.value} -> {update["next_node"]}.')
        return update

    def _limitations(self, state: ResearchState) -> list[str]:
        """Collects unresolved inherent limitations that need human acknowledgment.

        @params {ResearchState} state: Approved design, audit and execution outcome.
        @returns {list[str]}: Deduplicated limitation descriptions.
        """
        items = list(state.experiment_design.limitations + state.experiment_design.beneficial_data + state.experiment_design.optional_data if state.experiment_design else [])
        for evaluation in (state.evidence_audit, state.design_review, state.methodology_audit, state.responsible_ai_evaluation, state.safety_evaluation,
                           state.research_evaluation, state.results_evaluation, state.report_evaluation):
            if evaluation:
                items.extend(evaluation.limitations)
        if state.allow_limited_sources:
            items.append('Some research was evaluated from limited accessible material.')
        if state.evidence_override:
            items.append('Research sufficiency was not established; the user elected to continue.')
        if state.data_override:
            items.append('The user elected to proceed with the available datasets despite data gaps.')
        if state.execution_result and state.execution_result.status != Status.COMPLETED:
            items.append('Execution did not complete successfully: ' + state.execution_result.stderr[-1000:])
        return list(dict.fromkeys(item for item in items if item))

    def _gate_payload(self, stage: Stage, state: ResearchState) -> dict[str, Any]:
        """Builds the human decision prompt with only the choices valid for this stage.

        @params {Stage} stage: Current human-in-the-loop checkpoint.
        @params {ResearchState} state: State used to render the decision context.
        @returns {dict[str, Any]}: Serializable user interface payload.
        """
        plan = None
        options = [UserDecision.APPROVE, UserDecision.REVISE, UserDecision.CANCEL]
        message = ''
        if stage in (Stage.CLARIFICATION, Stage.RESEARCH_APPROVAL):
            excluded = {'search_queries'} if stage == Stage.CLARIFICATION else {'search_queries', 'clarifications'}
            plan = state.research_plan.model_dump(mode='json', exclude=excluded)
            if stage == Stage.CLARIFICATION:
                message = 'Clarify the research objective and scope, or skip and allow disclosed assumptions. The agents will select data and methods.'
                options = [UserDecision.APPROVE, UserDecision.SKIP, UserDecision.CANCEL]
            else:
                message = 'Review the proposed investigation before research begins.'
        elif stage == Stage.LIMITED_EVIDENCE:
            message = ('The available full-text evidence was insufficient after automatic research attempts. '
                       'Choose whether to consider accessible abstracts as limited evidence or continue '
                       'to the research-scope decision using full text only.')
            plan = {'limited_sources': [{'title': item.title, 'url': item.url,
                                         'abstract_available': bool(item.abstract)} for item in state.research_sources if not item.full_text and item.abstract]}
            options = [UserDecision.APPROVE, UserDecision.PROCEED, UserDecision.CANCEL]
        elif stage == Stage.RESEARCH_DECISION:
            message = state.research_evaluation.summary if state.research_evaluation else 'Insufficient research evidence.'
            options = [UserDecision.PROCEED, UserDecision.CANCEL]
            if state.planner_attempts < Constants.MAX_REPAIR_ATTEMPTS:
                options.insert(0, UserDecision.REVISE)
            if state.research_attempts < Constants.MAX_RESEARCH_ATTEMPTS:
                options.insert(0, UserDecision.SEARCH_AGAIN)
        elif stage == Stage.DATA_DECISION:
            message = 'Unresolved data requirement: ' + state.data_gap
            options = [UserDecision.CANCEL]
            if any(dataset.verified for dataset in state.datasets) and state.methodology_revisions < Constants.MAX_METHODOLOGY_REVISIONS:
                options.insert(0, UserDecision.REVISE)
            if state.data_attempts < Constants.MAX_DATA_ATTEMPTS:
                options.insert(0, UserDecision.SEARCH_AGAIN)
            if options == [UserDecision.CANCEL]:
                message += '\n\nNo suitable verified data remain or correction budgets are exhausted. A new investigation requires a changed scope or new data.'
        elif stage == Stage.METHODOLOGY_DECISION:
            message = ('The proposed methodology requires correction. No code will run until the blocking design or data issues are resolved. '
                       'Choose Revise methodology to address the findings, or Find additional datasets if additional evidence is required. '
                       + '\n\n' + state.gate_message)
            options = [UserDecision.CANCEL]
            if state.methodology_revisions < Constants.MAX_METHODOLOGY_REVISIONS:
                options.insert(0, UserDecision.REVISE)
            if bounded_retry(state.gate_message, state.data_feedback_history, state.data_attempts, Constants.MAX_DATA_ATTEMPTS):
                options.insert(0, UserDecision.SEARCH_AGAIN)
            if options == [UserDecision.CANCEL]:
                message += '\n\nCorrection budgets are exhausted. Cancel this experiment and begin a new investigation if its scope must change.'
        elif stage == Stage.DESIGN_APPROVAL:
            if state.methodology_revisions >= Constants.MAX_METHODOLOGY_REVISIONS:
                options = [UserDecision.APPROVE, UserDecision.CANCEL]
            message = 'Review the statistical methodology before Python generation and execution.'
            plan = state.experiment_design.model_dump(mode='json')
            plan['review_limitations'] = list(dict.fromkeys(item for review in (state.evidence_audit, state.design_review, state.methodology_audit) if review for item in review.limitations + ([review.acknowledgment_reason] if review.requires_user_acknowledgment and review.acknowledgment_reason else [])))
        elif stage == Stage.LIMITATION_APPROVAL:
            message = 'Review and acknowledge inherent limitations before finalizing the report.'
            plan = {'limitations': self._limitations(state)}
            options = [UserDecision.APPROVE, UserDecision.CANCEL]
            if state.methodology_revisions < Constants.MAX_METHODOLOGY_REVISIONS:
                options.insert(1, UserDecision.REVISE)
        return {'stage': stage.value, 'message': message, 'plan': plan,
                'options': [item.value for item in options]}

    def _gate(self, stage: Stage, state: ResearchState) -> dict[str, Any]:
        """Pauses for an explicit user decision, then resumes via a validated choice.

        @params {Stage} stage: Human approval gate.
        @params {ResearchState} state: Current graph state.
        @returns {dict[str, Any]}: User response, any new assumptions and next node.
        """
        self._current_node = stage.value
        self.log.set_phase(phase_for(stage.value))
        if self.config.cancel.is_set():
            raise RuntimeError("Experiment cancelled.")
        payload = self._gate_payload(stage, state)
        approval = Approval.model_validate(interrupt(payload))
        if approval.decision.value not in payload['options']:
            raise ValueError('Invalid decision for current approval gate.')
        decision = approval.decision
        self.log.info(stage.value, f'User selected {decision.value}.')
        history = state.decision_history + [{'stage': stage.value, 'message': payload['message'],
                   'options': payload['options'], 'plan': payload.get('plan'),
                   'timestamp': datetime.now(timezone.utc).isoformat(),
                   'decision': decision.value, 'feedback': approval.feedback,
                   'answers': [answer.model_dump(mode='json') for answer in approval.answers]}]
        if decision == UserDecision.CANCEL:
            return {'status': Status.CANCELLED, 'next_node': END, 'error': 'Cancelled by user.',
                    'decision_history': history}
        update = {'approval_decision': decision, 'user_feedback': approval.feedback,
                  'status': Status.RUNNING, 'decision_history': history}
        if stage == Stage.CLARIFICATION:
            update |= {'clarification_answers': state.clarification_answers + approval.answers,
                       'skip_questions': True,
                       'next_node': AgentType.RESEARCH_PLANNER.value}
        elif stage == Stage.RESEARCH_APPROVAL:
            update['skip_questions'] = True
            if decision == UserDecision.REVISE:
                if state.planner_attempts >= Constants.MAX_REPAIR_ATTEMPTS:
                    return update | {'error': 'Cumulative planning revision limit reached.', 'next_node': Stage.FAILURE.value}
                update['planner_attempts'] = state.planner_attempts + 1
            update['next_node'] = AgentType.LITERATURE_RESEARCHER.value if decision == UserDecision.APPROVE else AgentType.RESEARCH_PLANNER.value
            if decision == UserDecision.APPROVE and state.research_attempts >= Constants.MAX_RESEARCH_ATTEMPTS:
                return update | {'error': 'Research discovery budget exhausted; start a new experiment for a changed scope.', 'next_node': Stage.FAILURE.value}
        elif stage == Stage.LIMITED_EVIDENCE:
            update |= {'allow_limited_sources': decision == UserDecision.APPROVE,
                       'limited_evidence_reviewed': True,
                       'next_node': (AgentType.RESEARCH_EVALUATOR.value if decision == UserDecision.APPROVE
                                     else Stage.RESEARCH_DECISION.value)}
        elif stage == Stage.RESEARCH_DECISION:
            if decision == UserDecision.SEARCH_AGAIN:
                update['next_node'] = AgentType.LITERATURE_RESEARCHER.value
            elif decision == UserDecision.REVISE:
                update |= {'next_node': AgentType.RESEARCH_PLANNER.value, 'planner_attempts': state.planner_attempts + 1, 'evidence_override': False, 'allow_limited_sources': False, 'limited_evidence_reviewed': False, 'data_override': False, 'rejected_dataset_urls': [], 'dataset_rejection_reasons': {}, 'source_evaluations': [], 'accepted_source_ids': [], 'source_catalog': [], 'screened_source_ids': [], 'research_sources': []}
            else:
                update |= {'evidence_override': True, 'next_node': AgentType.DATA_RESEARCHER.value}
        elif stage == Stage.DATA_DECISION:
            if decision == UserDecision.SEARCH_AGAIN:
                update['next_node'] = AgentType.DATA_RESEARCHER.value
            elif decision == UserDecision.REVISE:
                update |= {'next_node': AgentType.DATA_SCIENTIST.value,
                           'methodology_revisions': state.methodology_revisions + 1,
                           'data_override': False, 'approved_design_digest': '', 'approved_code_digest': '',
                           'design_review': None, 'methodology_audit': None,
                           'user_feedback': 'Reassess these data gaps against the verified sources. Preserve the approved objective or propose an explicit feasible scope revision for approval: ' + state.data_gap + '\n' + approval.feedback}
            else:
                raise ValueError('Unsupported data decision.')
        elif stage == Stage.METHODOLOGY_DECISION:
            if decision == UserDecision.SEARCH_AGAIN:
                update |= self._request_data(state, state.gate_message)
            else:
                if not approval.feedback.strip() and not bounded_retry(state.gate_message, state.methodology_feedback_history, state.methodology_revisions, Constants.MAX_METHODOLOGY_REVISIONS):
                    return update | {'error': 'Repeated unresolved methodology correction without new information. Start a new investigation or supply a revised scope.', 'next_node': Stage.FAILURE.value}
                update |= {'methodology_revisions': state.methodology_revisions + 1,
                           'user_feedback': state.gate_message + '\n' + approval.feedback,
                           'methodology_feedback_history': state.methodology_feedback_history + [state.gate_message],
                           'approved_design_digest': '', 'approved_code_digest': '',
                           'next_node': AgentType.DATA_SCIENTIST.value}
        elif stage == Stage.DESIGN_APPROVAL:
            if decision == UserDecision.APPROVE and (design_contract_issues(state.experiment_design) or design_requirements(state.experiment_design) or not all(self._approved(x) for x in (state.evidence_audit, state.design_review, state.methodology_audit))):
                return update | {'error': 'Methodology approval prevented: unresolved design or independent review.', 'next_node': Stage.FAILURE.value}
            if decision == UserDecision.REVISE and state.methodology_revisions >= Constants.MAX_METHODOLOGY_REVISIONS:
                return update | {'gate_message': 'Cumulative methodology revision limit reached.', 'next_node': Stage.METHODOLOGY_DECISION.value}
            update |= {'approved_design_digest': design_digest(state.experiment_design) if decision == UserDecision.APPROVE else '',
                       'methodology_revisions': state.methodology_revisions + int(decision == UserDecision.REVISE),
                       'next_node': AgentType.PYTHON_DEVELOPER.value if decision == UserDecision.APPROVE else AgentType.DATA_SCIENTIST.value,
                       'limitations_approved': False, 'approved_code_digest': '',
                       'data_gap': '' if decision == UserDecision.APPROVE else state.data_gap,
                       'repair_feedback': '', 'report_evaluation': None, 'final_report': '',
                       'execution_result': None, 'results_evaluation': None, 'responsible_ai_evaluation': None, 'code_check': None, 'safety_evaluation': None}
        elif stage == Stage.LIMITATION_APPROVAL:
            next_node = AgentType.DATA_SCIENTIST.value
            if decision == UserDecision.APPROVE:
                next_node = Stage.FINISH.value if self._approved(state.report_evaluation) and state.final_report else AgentType.RESEARCH_WRITER.value
            update |= {'limitations_approved': decision == UserDecision.APPROVE, 'next_node': next_node}
            if decision == UserDecision.REVISE:
                update |= {'methodology_revisions': state.methodology_revisions + 1, 'approved_design_digest': '', 'approved_code_digest': ''}
        return update

    def _file(self, state: ResearchState, name: str) -> Path:
        """Resolves a named artifact in the active experiment's portable files directory.

        @params {ResearchState} state: State containing the active UUID.
        @params {str} name: Relative artifact path.
        @returns {Path}: Validated path inside the active experiment.
        """
        return self.security.validate_experiment_path(state.experiment_id, Path('files') / name)

    def _code_evaluation(self, state: ResearchState) -> dict[str, Any]:
        """Formats and checks generated Python; records a candidate only within the UUID.

        @params {ResearchState} state: Generated code and declared dependencies.
        @returns {dict[str, Any]}: Formatted source, quality results and repair or safety route.
        """
        self._enter(Stage.CODE_EVALUATION)
        path = self._file(state, Constants.PYTHON_FILENAME)
        code, result = self.quality.evaluate(state.generated_code, state.dependencies, path)
        if not result.passed:
            return {'generated_code': code, 'code_check': result} | self._repair(state.model_copy(update={'generated_code': code}), '\n'.join(result.issues))
        self._file(state, 'requirements.txt').write_text('\n'.join(state.dependencies) + '\n' if state.dependencies else '', encoding='utf-8')
        return {'generated_code': code, 'code_check': result, 'next_node': Stage.SAFETY_EVALUATION.value}

    def _safety_evaluation(self, state: ResearchState) -> dict[str, Any]:
        """Runs an independent pre-execution audit; never overrides deterministic failures.

        @params {ResearchState} state: Approved design, code and quality outcome.
        @returns {dict[str, Any]}: Safety assessment and execution or repair route.
        """
        self._enter(Stage.SAFETY_EVALUATION)
        evaluator = self.agents[AgentType.RESPONSIBLE_AI_EVALUATOR]
        result = evaluator.audit(state, 'pre-execution')
        if (not state.approved_design_digest or state.approved_design_digest != design_digest(state.experiment_design)
                or not state.code_check or not state.code_check.passed or not self._approved(result)):
            return {'safety_evaluation': result} | self._repair(state, result.summary + '\n' + '\n'.join(result.blocking_issues + result.issues))
        return {'safety_evaluation': result, 'approved_code_digest': code_digest(state.generated_code, state.dependencies), 'next_node': Stage.EXECUTION.value}

    def _prepare_data(self, state: ResearchState, copy_data: bool = True) -> None:
        """Stages verified public datasets locally and writes a reproducible source manifest.

        Raw downloads are not included in exports unless redistribution is verified.
        The generated code can load cached data offline or fetch public sources manually.

        @params {ResearchState} state: Inspected datasets and active UUID.
        @params {bool} copy_data: Copy cached input files before execution, not after.
        @returns {None}:
        """
        manifest = []
        staged_names = set()
        for dataset in state.datasets:
            if not dataset.verified:
                continue
            if not dataset.local_path:
                raise ValueError('Verified dataset has no cached input file.')
            source = self.security.validate_experiment_path(state.experiment_id, Path(dataset.local_path))
            relative = Path('data') / source.name
            target = self._file(state, str(relative))
            if relative in staged_names:
                raise ValueError('Dataset staging paths collide.')
            staged_names.add(relative)
            if copy_data:
                expected = dataset.profile.get('sha256')
                if (not expected or source.stat().st_size > Constants.MAX_DOWNLOAD_BYTES or
                        hashlib.sha256(source.read_bytes()).hexdigest() != expected):
                    raise ValueError('A verified dataset changed or is missing its checksum.')
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(source, target)
            elif (not target.is_file() or target.stat().st_size > Constants.MAX_DOWNLOAD_BYTES
                  or hashlib.sha256(target.read_bytes()).hexdigest() != dataset.profile.get('sha256')):
                raise ValueError('A staged dataset was removed or modified during execution.')
            manifest.append({'name': dataset.name, 'url': dataset.url, 'path': str(relative),
                             'download_url': dataset.download_url or dataset.url, 'archive_member': dataset.archive_member,
                             'season_urls': dataset.season_urls, 'table_format': dataset.table_format,
                             'season_retrieval': dataset.profile.get('season_retrieval', []),
                             'sha256': dataset.profile.get('sha256'), 'license': dataset.license or 'Unverified; not included in exports.',
                             'attribution_url': dataset.attribution_url, 'redistributable': dataset.redistributable})
        self._file(state, 'data_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    def _execution(self, state: ResearchState) -> dict[str, Any]:
        """Executes only approved Python in a confined, credential-free experiment scope.

        @params {ResearchState} state: Fixed methodology, formatted code and safety approvals.
        @returns {dict[str, Any]}: Actual execution outcome and next graph stage.
        """
        self._enter(Stage.EXECUTION)
        if (not state.code_check or not state.code_check.passed or not self._approved(state.safety_evaluation)
                or not state.approved_design_digest or state.approved_design_digest != design_digest(state.experiment_design)
                or not state.approved_code_digest or state.approved_code_digest != code_digest(state.generated_code, state.dependencies)):
            return {'error': 'Execution prevented: missing independent approvals.', 'next_node': Stage.FAILURE.value}
        # An interrupted process may have produced files not recorded in the checkpoint.
        root = self.storage.files(state.experiment_id)
        for candidate in root.rglob('*'):
            relative = candidate.relative_to(root)
            if relative.parts[0] == 'data' or any(part.startswith('.') for part in relative.parts):
                continue
            if candidate.suffix.lower() not in ('.csv', '.png', '.jpg', '.jpeg', '.json', '.md'):
                continue
            if relative.as_posix() in (Constants.METADATA_FILENAME, 'data_manifest.json'):
                continue
            path = self.security.validate_experiment_path(state.experiment_id, candidate)
            if path.is_file():
                path.unlink()
        # Restore approved code and dependencies before replaying an interrupted execution.
        self._file(state, Constants.PYTHON_FILENAME).write_text(state.generated_code, encoding='utf-8')
        self._file(state, 'requirements.txt').write_text('\n'.join(state.dependencies) + '\n' if state.dependencies else '', encoding='utf-8')
        try:
            self._prepare_data(state)
        except (ValueError, OSError) as error:
            return {'error': 'Verified input staging failed: ' + str(error), 'next_node': Stage.FAILURE.value}
        result = self.executor.execute(state.experiment_id)
        if result.status == Status.BLOCKED:
            return {'execution_result': result, 'error': result.stderr or 'Execution confinement failed.',
                    'next_node': Stage.FAILURE.value}
        for name in (Constants.MARKDOWN_FILENAME, 'evaluation.json'):
            reserved = self._file(state, name)
            if reserved.is_file():
                reserved.unlink()
                result.status = Status.FAILED
                result.stderr += '\nGenerated code attempted to write a reserved report/evaluation file.'
        result.artifacts = [item for item in result.artifacts if item not in ('evaluation.json', Constants.MARKDOWN_FILENAME)]
        try:
            self._prepare_data(state, copy_data=False)
        except (OSError, ValueError) as error:
            result.status = Status.FAILED
            result.stderr += '\nInput integrity check failed: ' + str(error)
        self._file(state, 'requirements.txt').write_text('\n'.join(state.dependencies) + '\n' if state.dependencies else '', encoding='utf-8')
        # Restore approved source if the generated process altered its own script.
        path = self._file(state, Constants.PYTHON_FILENAME)
        if not path.is_file() or path.read_text(encoding='utf-8') != state.generated_code:
            path.write_text(state.generated_code, encoding='utf-8')
            result.status = Status.FAILED
            result.stderr += '\nGenerated process modified the approved experiment source.'
        update = {'execution_result': result, 'error': result.stderr if result.status != Status.COMPLETED else ''}
        if result.status == Status.CANCELLED:
            raise RuntimeError('Experiment stopped during execution. Continue to retry this stage.')
        destination = execution_destination(result)
        if destination == AgentType.RESULTS_EVALUATOR.value:
            return update | {'next_node': destination}
        if result.status == Status.COMPLETED:
            result.status = Status.FAILED
            result.stderr += '\nNo verified experimental outputs remain.'
            update['error'] = result.stderr
        current = state.model_copy(update=update)
        from experiment.compatibility import execution_feedback
        return update | self._repair(current, execution_feedback(result.stderr, result.stdout))

    def _report_evaluation(self, state: ResearchState) -> dict[str, Any]:
        """Audits final Markdown, including whether citation URLs are grounded in known sources.

        @params {ResearchState} state: Report draft and underlying evidence.
        @returns {dict[str, Any]}: Final audit result or a bounded report correction.
        """
        self._enter(Stage.REPORT_EVALUATION)
        evaluator = self.agents[AgentType.RESPONSIBLE_AI_EVALUATOR]
        if not execution_succeeded(state.execution_result):
            return {'error': 'Report audit prevented: no verified successful execution.', 'next_node': Stage.FAILURE.value}
        result = normalize_approved_findings(evaluator.audit(state, 'final report'))
        from experiment.report_citations import citation_issues
        result.issues.extend(citation_issues(state))
        if not state.final_report.strip():
            result.issues.append('Report is empty.')
        if self._approved(result):
            if result.requires_user_acknowledgment and not state.limitations_approved:
                return {'report_evaluation': result, 'limitations_approved': False,
                        'next_node': Stage.LIMITATION_APPROVAL.value}
            return {'report_evaluation': result, 'next_node': Stage.FINISH.value}
        if state.report_attempts >= Constants.MAX_REPAIR_ATTEMPTS:
            return {'report_evaluation': result, 'error': 'Final report audit failed: ' + '; '.join(result.issues),
                    'next_node': Stage.FAILURE.value}
        return {'report_evaluation': result, 'report_attempts': state.report_attempts + 1,
                'user_feedback': result.summary + '\n' + '\n'.join(result.issues),
                'next_node': AgentType.RESEARCH_WRITER.value}

    def _finish(self, state: ResearchState) -> dict[str, Any]:
        """Releases audited report and records the true final execution status.

        @params {ResearchState} state: Independently approved final report.
        @returns {dict[str, Any]}: Terminal status without invented execution success.
        """
        self._enter(Stage.FINISH)
        if not execution_succeeded(state.execution_result):
            return {'error': 'Finalization prevented: no verified successful execution.', 'next_node': Stage.FAILURE.value}
        if not all(self._approved(item) for item in (state.results_evaluation, state.responsible_ai_evaluation, state.report_evaluation)):
            return {'error': 'Finalization prevented: missing independent evaluation approvals.', 'next_node': Stage.FAILURE.value}
        self._file(state, Constants.MARKDOWN_FILENAME).write_text(state.final_report, encoding='utf-8')
        if state.results_evaluation:
            self._file(state, 'evaluation.json').write_text(state.results_evaluation.model_dump_json(indent=2), encoding='utf-8')
        status = state.execution_result.status if state.execution_result else Status.FAILED
        self.log.success('Orchestrator', f'Audited report exported; execution status: {status.value}.')
        return {'status': status, 'next_node': END}

    def _failure(self, state: ResearchState) -> dict[str, Any]:
        """Stops a failed workflow and preserves only explicitly labeled available artifacts.

        @params {ResearchState} state: Failure information and available code.
        @returns {dict[str, Any]}: Terminal failure state.
        """
        message = state.error or 'Required evaluation did not pass.'
        self.log.error('Orchestrator', message)
        self._file(state, 'failure.txt').write_text(message, encoding='utf-8')
        blocked = bool(state.execution_result and state.execution_result.status == Status.BLOCKED and self.current_node == Stage.EXECUTION.value)
        return {'status': Status.BLOCKED if blocked else Status.FAILED, 'error': message, 'next_node': END}

    def _detach_checkpoint(self) -> None:
        """Closes the current checkpoint before changing experiments.

        @returns {None}:
        """
        self.config.persist_budget = None
        self.config.load_design_step = None
        self.config.save_design_step = None
        self.log.persist_entry = None
        self.rag.persist_index = None
        self.record = None
        self._thread_id = ''
        self._current_node = ''
        with self._view_lock:
            self._visible = {}
        if self._checkpoint:
            self._checkpoint.close()
            self._checkpoint = None

    def _attach_checkpoint(self, identifier: str, restore: bool) -> None:
        """Connects the graph and auxiliary state to a local experiment checkpoint.

        @params {str} identifier: Experiment UUID.
        @params {bool} restore: Whether to load existing state.
        @returns {None}:
        """
        self._detach_checkpoint()
        files = CheckpointFiles(self.security, identifier)
        try:
            settings = ('max_requests', 'max_sources', 'top_k', 'execution_timeout',
                        'web_search_enabled', 'model_name', 'embedding_model', 'temperature')
            if restore:
                saved = files.read('settings.json')
                budget = files.read('budget.json')
                if not isinstance(budget, int) or not 0 <= budget <= Constants.MAX_OPENAI_REQUESTS:
                    raise ValueError('Invalid saved request count.')
                if any(saved[key] != getattr(self.config, key) for key in ('model_name', 'embedding_model', 'temperature')):
                    raise ValueError('Saved experiment requires its original model configuration.')
                for key in settings:
                    setattr(self.config, key, saved[key])
                self.config.requests_used = budget
                self.config.cancel.clear()
                self.rag.restore(files.read('rag.json'))
                self.log.restore(files.read_log())
            else:
                files.write('settings.json', {key: getattr(self.config, key) for key in settings})
                files.write('budget.json', 0)
                files.write('rag.json', [])
                files.path('events.jsonl').touch()
            self._checkpoint = files
            self.graph = self._build_graph()
            self.config.persist_budget = lambda count: files.write('budget.json', count)
            self.config.load_design_step = lambda key: files.read('design-' + key + '.json') if files.path('design-' + key + '.json').is_file() else None
            self.config.save_design_step = lambda key, value: files.write('design-' + key + '.json', value)
            self.rag.persist_index = lambda index: files.write('rag.json', index)
            self.log.persist_entry = files.append_log
        except BaseException:
            self._checkpoint = None
            self.config.persist_budget = None
            self.config.load_design_step = None
            self.config.save_design_step = None
            files.close()
            raise

    def can_continue(self, record: ExperimentMetadata) -> bool:
        """Checks whether a record has a potentially resumable checkpoint.

        @params {ExperimentMetadata} record: Experiment history record.
        @returns {bool}: True for unfinished runs with persisted state.
        """
        if record.status not in (Status.RUNNING, Status.WAITING_FOR_USER, Status.FAILED, Status.CANCELLED, Status.BLOCKED):
            return False
        return self.storage.has_checkpoint(record.experiment_id)

    def continue_experiment(self, record: ExperimentMetadata) -> Iterator[dict[str, Any]] | None:
        """Restores a pending workflow or reopens its human approval gate.

        An unfinished graph node can run again after interruption. Previously
        reserved API requests remain counted, including interrupted requests.

        @params {ExperimentMetadata} record: Selected experiment.
        @returns {Iterator[dict[str, Any]] | None}: Graph updates, or None at a gate or terminal state.
        """
        if self.busy:
            raise ValueError('Stop the active experiment before continuing another.')
        if self.record and self.record.status == Status.WAITING_FOR_USER and self.record.experiment_id != record.experiment_id:
            raise ValueError('Finish or stop the current paused experiment first.')
        if not self.config.has_key:
            raise ValueError('Set OPENAI_API_KEY before continuing research.')
        if not self.can_continue(record):
            raise ValueError('No resumable checkpoint is available for this experiment.')
        self._attach_checkpoint(record.experiment_id, restore=True)
        self._thread_id = record.experiment_id
        self.record = record
        try:
            snapshot = self.snapshot()
            if snapshot.values.get('experiment_id') != record.experiment_id:
                raise ValueError('Saved graph state does not match the selected experiment.')
        except BaseException:
            self._detach_checkpoint()
            raise
        self.config.cancel.clear()
        with self._view_lock:
            self._visible = dict(snapshot.values)
        if not snapshot.next:
            state = ResearchState.model_validate(snapshot.values)
            if (state.execution_result and state.execution_result.status == Status.BLOCKED
                    and state.code_check and state.code_check.passed and self._approved(state.safety_evaluation)
                    and state.approved_design_digest and state.approved_design_digest == design_digest(state.experiment_design)
                    and state.approved_code_digest and state.approved_code_digest == code_digest(state.generated_code, state.dependencies)):
                # A failed sandbox initialization never executed the code. Resume from
                # the verified pre-execution checkpoint, not from research or evaluation.
                self.graph.update_state(self.graph_config, {'status': Status.RUNNING, 'error': '',
                    'next_node': Stage.EXECUTION.value, 'execution_result': None,
                    'results_evaluation': None, 'responsible_ai_evaluation': None,
                    'report_evaluation': None,
                    'final_report': '', 'limitations_approved': False}, as_node=Stage.SAFETY_EVALUATION.value)
                self._checkpoint.path('terminal.json').unlink(missing_ok=True)
                snapshot = self.snapshot()
                if tuple(snapshot.next) != (Stage.EXECUTION.value,):
                    raise ValueError('Unable to restore the execution checkpoint safely.')
                self.record.visited_phases = [p for p in self.record.visited_phases if p not in (WorkflowPhase.EXECUTION, WorkflowPhase.EVALUATION)]
                self.record.failure_phase = None
                with self._view_lock:
                    self._visible = dict(snapshot.values)
                self.log.info('Orchestrator', 'Restored blocked execution for a new confinement attempt.')
        # A single migration recovery for terminal citation-only failures. Preserve
        # the original request and transition counters, and do not execute code again.
        if not snapshot.next and record.status == Status.FAILED and record.failure_phase == WorkflowPhase.EVALUATION:
            from experiment.output_contract import inspect_metrics
            audit = state.report_evaluation
            if (state.report_attempts == Constants.MAX_REPAIR_ATTEMPTS
                    and state.error.startswith('Final report audit failed: Unverified report URLs:')
                    and audit and audit.decision == EvaluationDecision.APPROVE
                    and not audit.blocking_issues and audit.issues
                    and all(issue.startswith('Unverified report URLs:') for issue in audit.issues)
                    and execution_succeeded(state.execution_result)
                    and self._approved(state.results_evaluation)
                    and self._approved(state.responsible_ai_evaluation)
                    and state.approved_design_digest and state.approved_design_digest == design_digest(state.experiment_design)
                    and state.approved_code_digest and state.approved_code_digest == code_digest(state.generated_code, state.dependencies)
                    and state.code_check and state.code_check.passed and self._approved(state.safety_evaluation)
                    and self.config.requests_used < self.config.max_requests - 1
                    and state.workflow_transitions < Constants.MAX_WORKFLOW_TRANSITIONS - 2):
                metrics, issue = inspect_metrics(self._file(state, 'metrics.json'))
                if (issue or not metrics or metrics != state.execution_result.metrics
                        or self._file(state, Constants.PYTHON_FILENAME).read_text(encoding='utf-8') != state.generated_code):
                    raise ValueError('Saved results or approved source changed; cannot resume final report safely.')
                self._prepare_data(state, copy_data=False)
                self.graph.update_state(self.graph_config, {
                    'status': Status.RUNNING, 'error': '',
                    'report_attempts': state.report_attempts + 1,
                    'user_feedback': 'Correct citations using the supplied catalog. ' + '\n'.join(audit.issues),
                    'report_evaluation': None, 'next_node': AgentType.RESEARCH_WRITER.value,
                    }, as_node=AgentType.RESPONSIBLE_AI_EVALUATOR.value)
                snapshot = self.snapshot()
                if tuple(snapshot.next) != (AgentType.RESEARCH_WRITER.value,):
                    raise ValueError('Unable to reopen the final report checkpoint safely.')
                self._checkpoint.path('terminal.json').unlink(missing_ok=True)
                self.record.failure_phase = None
                with self._view_lock:
                    self._visible = dict(snapshot.values)
                self.log.info('Orchestrator', 'Reopened citation-only report failure; preserved verified execution and budgets.')
        # Older versions could discard a verified input merely because other inputs
        # were absent. Reopen only that legacy data-discovery failure for review.
        if (not snapshot.next and record.status == Status.FAILED
                and record.failure_phase == WorkflowPhase.DATA
                and state.error == f'Cumulative discovery limit reached: {AgentType.DATA_RESEARCHER.value}.'
                and state.experiment_design is None and state.execution_result is None
                and (self._approved(state.research_evaluation) or state.evidence_override)
                and state.methodology_revisions < Constants.MAX_METHODOLOGY_REVISIONS):
            candidates = recoverable_candidates(state, self.security)
            if candidates:
                urls = {item.url for item in candidates}
                self.graph.update_state(self.graph_config, {
                    'status': Status.RUNNING, 'error': '', 'datasets': candidates,
                    'rejected_dataset_urls': [url for url in state.rejected_dataset_urls if url not in urls],
                    'join_profiles': self.baseball_data.join_profiles(candidates, state.experiment_id),
                    'data_gap': 'Reassess cached verified candidates; relevance and feasibility still require independent review. ' + state.data_gap,
                    'evidence_audit': None, 'design_review': None, 'methodology_audit': None,
                    'approved_design_digest': '', 'approved_code_digest': '', 'data_override': False,
                    'next_node': Stage.DATA_DECISION.value}, as_node=AgentType.DATA_RESEARCHER.value)
                snapshot = self.snapshot()
                if tuple(snapshot.next) != (Stage.DATA_DECISION.value,):
                    raise ValueError('Unable to reopen the data review checkpoint safely.')
                self._checkpoint.path('terminal.json').unlink(missing_ok=True)
                self.record.failure_phase = None
                self.record.visited_phases = [p for p in self.record.visited_phases
                    if p in (WorkflowPhase.PLANNING, WorkflowPhase.RESEARCH)]
                with self._view_lock:
                    self._visible = dict(snapshot.values)
                self.log.info('Orchestrator', 'Restored checksum-verified cached candidates for methodology revision; original discovery and request budgets preserved.')
        if not snapshot.next:
            self.record.status = Status(snapshot.values.get('status', Status.FAILED))
            self.record.error = snapshot.values.get('error', '')
            self._checkpoint.write('terminal.json', True)
            self.storage.save(self.record)
            return None
        self._current_node = snapshot.next[0]
        self.log.set_phase(phase_for(self._current_node))
        waiting = any(task.interrupts for task in snapshot.tasks)
        self.record.status = Status.WAITING_FOR_USER if waiting else Status.RUNNING
        self.record.error = ''
        self.record.failure_phase = None
        self.storage.save(self.record)
        self.log.info('Orchestrator', 'Restored experiment checkpoint.')
        if waiting:
            return None
        return self.graph.stream(None, self.graph_config, stream_mode='updates', durability='sync')

    def delete_experiment(self, identifier: str) -> None:
        """Deletes an inactive experiment and releases its checkpoint session.

        @params {str} identifier: Experiment UUID.
        @returns {None}:
        """
        if self.busy:
            raise ValueError('Stop the active experiment before deleting files.')
        if self.record and self.record.experiment_id == identifier:
            self._detach_checkpoint()
            self.record = None
        self.storage.delete(identifier)

    def start(self, question: str) -> Iterator[dict[str, Any]]:
        """Creates a distinct UUID and begins a genuine research graph run.

        @params {str} question: User-provided research objective.
        @returns {Iterator[dict[str, Any]]}: Stream of graph updates.
        """
        if self.busy or (self.record and self.record.status == Status.WAITING_FOR_USER):
            raise ValueError('Stop or finish the active experiment first.')
        if not question.strip():
            raise ValueError('Enter a research question.')
        if not self.config.has_key:
            raise ValueError('Set OPENAI_API_KEY before starting research.')
        record = self.storage.create(question.strip())
        self._attach_checkpoint(record.experiment_id, restore=False)
        self.record = record
        self._thread_id = record.experiment_id
        self.record.status = Status.RUNNING
        self.storage.save(self.record)
        self.log.clear()
        self.rag.clear()
        self.config.reset_budget()
        self._current_node = AgentType.RESEARCH_PLANNER.value
        with self._view_lock:
            self._visible = {'research_question': question.strip(), 'experiment_id': self._thread_id}
        return self.graph.stream({'research_question': question.strip(), 'experiment_id': self._thread_id,
                                  'status': Status.RUNNING}, self.graph_config, stream_mode='updates', durability='sync')

    def resume(self, approval: Approval) -> Iterator[dict[str, Any]]:
        """Resumes the current paused graph using the submitted human decision.

        @params {Approval} approval: Selected decision and optional custom answers.
        @returns {Iterator[dict[str, Any]]}: Stream of subsequent graph updates.
        """
        if self.busy or not self.record or self.record.status != Status.WAITING_FOR_USER:
            raise ValueError('No paused experiment is available to resume.')
        self.config.cancel.clear()
        if self.record:
            self.record.status = Status.RUNNING
            self.storage.save(self.record)
        return self.graph.stream(Command(resume=approval.model_dump(mode='json')), self.graph_config,
                                 stream_mode='updates', durability='sync')

    def snapshot(self) -> StateSnapshot:
        """Retrieves the latest persisted graph checkpoint.

        @returns {StateSnapshot}: Latest shared state and interrupt information.
        """
        return self.graph.get_state(self.graph_config)

    def visible_values(self) -> dict[str, Any]:
        """Returns a thread-safe snapshot of the latest completed agent outputs.

        @returns {dict[str, Any]}: Partial state available for live UI rendering.
        """
        with self._view_lock:
            return dict(self._visible)

    def _save_view(self, values: dict[str, Any]) -> None:
        """Save a read-only presentation snapshot alongside the protected graph checkpoint."""
        if not self._checkpoint:
            return
        try:
            state = ResearchState.model_validate(values)
            data = json.loads(state.model_dump_json(exclude={'source_catalog': {'__all__': {'full_text'}},
                                                            'research_sources': {'__all__': {'full_text'}}}))
            # Retain availability information without duplicating full documents.
            for key in ('source_catalog', 'research_sources'):
                for item, original in zip(data[key], getattr(state, key)):
                    item['full_text'] = '[Retrieved text stored in graph checkpoint]' if original.full_text else ''
            self._checkpoint.write('view.json', data)
        except (OSError, ValueError, TypeError) as error:
            self.log.warning('Orchestrator', 'Presentation snapshot unavailable: ' + type(error).__name__)

    def note_update(self, update: dict[str, Any]) -> None:
        """Updates progress only when a major stage succeeds or is explicitly accepted.

        @params {dict[str, Any]} update: Streamed LangGraph node update.
        @returns {None}:
        """
        if self.record is None:
            return
        next_to_phase = {AgentType.RESEARCH_PLANNER: WorkflowPhase.PLANNING,
                         AgentType.LITERATURE_RESEARCHER: WorkflowPhase.RESEARCH,
                         AgentType.DATA_RESEARCHER: WorkflowPhase.DATA,
                         AgentType.DATA_SCIENTIST: WorkflowPhase.METHODOLOGY,
                         AgentType.PYTHON_DEVELOPER: WorkflowPhase.DEVELOPMENT}
        for node, values in update.items():
            if not isinstance(values, dict):
                continue
            with self._view_lock:
                self._visible.update(values)
            next_node = values.get('next_node')
            completed = None
            if node == Stage.RESEARCH_APPROVAL and values.get('approval_decision') == UserDecision.APPROVE:
                completed = WorkflowPhase.PLANNING
            elif node in (AgentType.RESEARCH_EVALUATOR, Stage.RESEARCH_DECISION) and next_node == AgentType.DATA_RESEARCHER:
                completed = WorkflowPhase.RESEARCH
            elif node == Stage.EVIDENCE_AUDIT and next_node in (AgentType.DATA_SCIENTIST, Stage.DESIGN_REVIEW):
                completed = WorkflowPhase.DATA
            elif node == Stage.DESIGN_APPROVAL and next_node == AgentType.PYTHON_DEVELOPER:
                completed = WorkflowPhase.METHODOLOGY
            elif node == Stage.SAFETY_EVALUATION and next_node == Stage.EXECUTION:
                completed = WorkflowPhase.DEVELOPMENT
            elif node == Stage.EXECUTION and execution_succeeded(values.get('execution_result')):
                completed = WorkflowPhase.EXECUTION
            elif node == Stage.FINISH:
                completed = WorkflowPhase.EVALUATION
            if completed and completed not in self.record.visited_phases:
                self.record.visited_phases.append(completed)
            destination = next_to_phase.get(next_node)
            order = list(WorkflowPhase)
            if destination:
                self.record.visited_phases = [phase for phase in self.record.visited_phases if order.index(phase) < order.index(destination)]
        self.storage.save(self.record)
        self._save_view(self.visible_values())

    def _consume(self, updates: Iterator[dict[str, Any]]) -> None:
        """Consumes graph events in a worker thread and updates local run metadata.

        @params {Iterator[dict[str, Any]]} updates: Active LangGraph update stream.
        @returns {None}:
        """
        try:
            for update in updates:
                self.note_update(update)
            snapshot = self.snapshot()
            waiting = any(task.interrupts for task in snapshot.tasks)
            self._save_view(dict(snapshot.values))
            if self.record:
                self.record.status = (Status.CANCELLED if self.config.cancel.is_set() else Status.WAITING_FOR_USER if waiting else Status(snapshot.values.get('status', Status.FAILED)))
                self.record.error = 'Cancelled by user.' if self.config.cancel.is_set() else snapshot.values.get('error', '')
                if self.record.status in (Status.FAILED, Status.BLOCKED, Status.CANCELLED):
                    self.record.failure_phase = phase_for(self.current_node)
                else:
                    self.record.failure_phase = None
                if not snapshot.next and self._checkpoint and self.record.status != Status.BLOCKED:
                    self._checkpoint.write('terminal.json', True)
                self.storage.save(self.record)
        except Exception as error:
            # Provider exceptions can contain credentials or request bodies: expose only the class and safe policy errors.
            message = f'Workflow stopped ({type(error).__name__}).'
            if isinstance(error, ApplicationError):
                message += ' ' + str(error)[:500]
            elif type(error).__name__ in ('AuthenticationError', 'PermissionDeniedError'):
                message += ' Check OpenAI organization credentials and model permissions.'
            elif transient_failure(error):
                message += ' Temporary API failure. Continue the experiment from its saved checkpoint; completed stages and request counts are retained.'
            elif isinstance(error, (ValueError, RuntimeError)) and type(error).__module__ == 'builtins':
                message += ' ' + str(error)[:500]
            self.log.exception('Orchestrator', message, error)
            if self.record:
                self.record.status = (Status.CANCELLED if self.config.cancel.is_set() else
                                      Status.BLOCKED if transient_failure(error) else Status.FAILED)
                self.record.error = f'{message} | {self.log.describe_exception(error)}'
                self.record.failure_phase = phase_for(self.current_node)
                self.storage.save(self.record)

    def launch(self, updates: Iterator[dict[str, Any]]) -> None:
        """Starts a session worker so Streamlit can refresh logs and accept cancellation.

        @params {Iterator[dict[str, Any]]} updates: New or resumed graph update iterator.
        @returns {None}:
        """
        if self.busy:
            raise RuntimeError('An experiment is already running.')
        self._worker = Thread(target=self._consume, args=(updates,), daemon=True)
        self._worker.start()

    def stop(self) -> None:
        """Requests cancellation of subsequent API calls and any active experiment process.

        @returns {None}: In-flight network requests may finish first.
        """
        self.config.cancel.set()
        self.log.warning('Orchestrator', 'Cancellation requested.')
        if not self.busy and self.record and self.record.status == Status.WAITING_FOR_USER:
            self.record.status = Status.CANCELLED
            self.record.error = 'Cancelled by user.'
            self.storage.save(self.record)
