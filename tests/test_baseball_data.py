import unittest
import json
from urllib.parse import parse_qs, urlparse

from data.season_tables import season_candidates, season_frame
from experiment.design import feature_issues, verified_metric_options
from utils.enums import DatasetSource
from utils.models import Dataset, ExperimentDesign, FeatureMapping, FeatureSource


class BaseballDataTests(unittest.TestCase):
    def test_direct_provider_candidates(self) -> None:
        candidates = season_candidates('Player performance, 2015–2017')
        self.assertEqual({item.source for item in candidates},
                         {DatasetSource.MLB, DatasetSource.BASEBALL_SAVANT})
        for item in candidates:
            self.assertFalse(item.verified)
            self.assertEqual(len(item.season_urls), 3)
            self.assertEqual(item.url, item.season_urls[0])
            for year, url in zip(range(2015, 2018), item.season_urls):
                params = parse_qs(urlparse(url).query)
                self.assertEqual(params.get('year', params.get('season')), [str(year)])
        self.assertEqual(season_candidates('Pitching in 1990')[0].source, DatasetSource.MLB)
        self.assertTrue(all(item.source == DatasetSource.MLB for item in season_candidates('Historical team attendance 1900–1920')))
        self.assertEqual(len(candidates), 4)

    def test_mlb_json_normalization(self) -> None:
        payload = {'stats': [{'totalSplits': 1, 'splits': [
            {'season': '2022', 'player': {'id': 123, 'fullName': 'Test Player'},
             'stat': {'hits': 132, 'gamesPlayed': 130, 'atBats': 480}}]}]}
        result = season_frame(json.dumps(payload).encode(), 'mlb_season', 2022)
        self.assertEqual(result.loc[0, 'player_id'], 123)
        self.assertEqual(result.loc[0, 'gamesPlayed'], 130)
        self.assertEqual(result.loc[0, 'year'], 2022)
        payload['stats'][0]['totalSplits'] = 2
        with self.assertRaises(ValueError):
            season_frame(json.dumps(payload).encode(), 'mlb_season', 2022)

    def test_savant_csv_validation(self) -> None:
        body = b'player_id,year,k_percent,xwoba\n123,2021,27.3,0.312\n'
        result = season_frame(body, 'savant_season', 2021)
        self.assertEqual(result.loc[0, 'xwoba'], 0.312)
        for bad, year in ((body, 2022), (b'<html>blocked</html>', 2021),
                          (b'player_id,year,k_percent,xwoba\n,2021,27,3\n', 2021)):
            with self.assertRaises(ValueError):
                season_frame(bad, 'savant_season', year)

    def test_derived_and_joined_features(self) -> None:
        lahman = Dataset(name='Lahman', source=DatasetSource.LAHMAN, url='https://example.org/lahman',
                         verified=True, profile={'columns': ['playerID', 'yearID', 'ER', 'IPouts', 'SO', 'BB', 'HR']})
        choices = {item['feature']: item for item in verified_metric_options([lahman])}
        self.assertFalse(any(name.endswith('_next') for name in choices))
        self.assertIn('yearID', choices['k_per_9']['columns'])
        self.assertIn('k_per_9', choices)
        self.assertNotIn('k_minus_bb_pct', choices)
        self.assertNotIn('spin_rate', choices)
        mlb = Dataset(name='MLB', source=DatasetSource.MLB, url='https://example.org/mlb',
                      verified=True, profile={'columns': ['player_id', 'year', 'hits', 'atBats']})
        savant = Dataset(name='Savant', source=DatasetSource.BASEBALL_SAVANT, url='https://example.org/savant',
                         verified=True, profile={'columns': ['player_id', 'year', 'xwoba']})
        design = ExperimentDesign(objective='Forecast batting average', analysis_type='predictive', target_feature='future_batting_average',
                                  candidate_models=['Prior batting average baseline', 'Ridge'], validation_method='Expanding season folds', evaluation_metrics=['MAE'],
                                  datasets=[mlb, savant], features=['future_batting_average', 'xwoba'], feature_mapping=[
            FeatureMapping(feature='future_batting_average', dataset_url=mlb.url, columns=['player_id', 'year', 'hits', 'atBats'],
                           derivation='Exact player-season t+1 join'),
            FeatureMapping(feature='xwoba', dataset_url=savant.url, columns=['player_id', 'year', 'xwoba'],
                           additional_sources=[FeatureSource(dataset_url=mlb.url, columns=['player_id', 'year', 'atBats'])],
                           join_keys='player_id and year', derivation='Join MLB playing time to Statcast expected performance')])
        self.assertEqual(feature_issues(design), [])
        design.feature_mapping[1].additional_sources[0].columns.append('invented_column')
        self.assertTrue(any('invented_column' in issue for issue in feature_issues(design)))
        design.feature_mapping[1].additional_sources[0].columns.pop()
        design.feature_mapping[1].join_keys = ''
        self.assertTrue(any('join keys' in issue for issue in feature_issues(design)))
        design.target_feature = ''
        self.assertTrue(any('target_feature' in issue for issue in feature_issues(design)))


if __name__ == '__main__':
    unittest.main()
