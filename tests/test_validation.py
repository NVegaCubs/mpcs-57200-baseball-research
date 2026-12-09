import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiment.design import feature_issues
from experiment.storage import ExperimentStorage
from utils.enums import AgentType, DatasetSource, Stage, WorkflowPhase
from utils.log import Log
from utils.models import Dataset, ExperimentDesign, FeatureMapping
from utils.security import Security
from utils.workflow import phase_for


class ValidationTests(unittest.TestCase):
    def test_phase_logging(self) -> None:
        log = Log()
        log.set_phase(phase_for(AgentType.RESEARCH_PLANNER))
        log.info('Planner', 'Plan generated')
        log.set_phase(phase_for(Stage.CODE_EVALUATION))
        log.warning('Quality', 'Revision required')
        self.assertEqual([item.phase for item in log.get_entries()],
                         [WorkflowPhase.PLANNING, WorkflowPhase.DEVELOPMENT])
        log.clear()
        self.assertEqual(log.get_entries(), [])

    def test_feature_mapping(self) -> None:
        dataset = Dataset(name='Example', source=DatasetSource.OTHER,
                          url='https://example.org/test.csv', verified=True,
                          profile={'columns': ['SO', 'IPouts']})
        design = ExperimentDesign(objective='Test', datasets=[dataset],
                                  features=['K/9', 'Spin rate'], feature_mapping=[
                                      FeatureMapping(feature='K/9', dataset_url=dataset.url,
                                                     columns=['SO', 'IPouts'], derivation='27 * SO / IPouts'),
                                      FeatureMapping(feature='Spin rate', dataset_url=dataset.url,
                                                     columns=['spin_rate'])])
        self.assertEqual(feature_issues(design), ['Spin rate: unavailable columns spin_rate.'])
        design.features = ['K/9']
        self.assertEqual(feature_issues(design), [])
        design.feature_mapping = []
        self.assertTrue(feature_issues(design))

    def test_empty_predictive_design(self) -> None:
        design = ExperimentDesign(objective='Forecast performance', analysis_type='predictive')
        issues = feature_issues(design)
        self.assertIn('No model features were specified.', issues)
        self.assertIn('Predictive design requires an explicit validation procedure.', issues)
        self.assertIn('Predictive design requires evaluation metrics.', issues)
        self.assertIn('Predictive design requires candidate models and baselines.', issues)

    def test_nonpredictive_designs_without_forecasting_target(self) -> None:
        dataset = Dataset(name='Example team data', source=DatasetSource.OTHER,
                          url='https://example.org/teams.csv', verified=True,
                          profile={'columns': ['team', 'wins', 'games', 'payroll']})
        for analysis_type, objective, variable in (
                ('descriptive', 'Compare team winning percentages', 'wins'),
                ('historical', 'Examine historical schedule length', 'games'),
                ('optimization', 'Allocate a team payroll budget', 'payroll'),
                ('causal', 'Estimate effects of a policy change', 'wins'),
                ('simulation', 'Simulate a league schedule', 'games')):
            with self.subTest(analysis_type=analysis_type):
                design = ExperimentDesign(objective=objective, analysis_type=analysis_type,
                                          datasets=[dataset], features=[variable],
                                          feature_mapping=[FeatureMapping(feature=variable,
                                              dataset_url=dataset.url, columns=[variable])])
                self.assertEqual(feature_issues(design), [])

    def test_descriptive_outcome_without_predictors(self) -> None:
        dataset = Dataset(name='Team results', source=DatasetSource.OTHER,
                          url='https://example.org/results.csv', verified=True,
                          profile={'columns': ['wins', 'games']})
        design = ExperimentDesign(objective='Summarize winning percentage',
                                  analysis_type='descriptive', target_feature='win_pct',
                                  datasets=[dataset], features=['win_pct'],
                                  feature_mapping=[FeatureMapping(feature='win_pct',
                                      dataset_url=dataset.url, columns=['wins', 'games'],
                                      derivation='wins / games')])
        self.assertEqual(feature_issues(design), [])

    def test_delete_only_selected_experiment(self) -> None:
        with TemporaryDirectory() as root:
            storage = ExperimentStorage(Security(Path(root)))
            first = storage.create('First experiment')
            second = storage.create('Second experiment')
            storage.delete(first.experiment_id)
            self.assertEqual([item.experiment_id for item in storage.history()],
                             [second.experiment_id])


if __name__ == '__main__':
    unittest.main()
