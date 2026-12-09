from utils.models import Dataset, ExperimentDesign


def usable_columns(dataset: Dataset) -> set[str]:
    """Return inspected columns excluding measurements known to be entirely empty."""
    rows = dataset.profile.get('rows')
    missing = dataset.profile.get('missing', {})
    return {c for c in dataset.profile.get('columns', [])
            if not (isinstance(rows, int) and rows > 0 and missing.get(c) == rows)}


def predictive_design(design: ExperimentDesign) -> bool:
    return any(word in design.analysis_type.lower().split() for word in ('predictive', 'prediction', 'forecasting', 'forecast'))


def feature_issues(design: ExperimentDesign) -> list[str]:
    """Check proposed feature mappings against inspected dataset schemas.

    This validates column availability, not the statistical correctness of a
    proposed derivation. Multi-table derivations require an inspected join.

    @params {ExperimentDesign} design: Proposed design with verified datasets.
    @returns {list[str]}: Missing or invalid source-column mappings.
    """
    schemas = {item.url: usable_columns(item)
               for item in design.datasets if item.verified}
    issues = []
    if not design.features:
        issues.append('No model features were specified.')
    if predictive_design(design):
        if not design.target_feature.strip():
            issues.append('Predictive design requires a separately identified target_feature.')
        if not any(model.strip() for model in design.candidate_models):
            issues.append('Predictive design requires candidate models and baselines.')
        if not design.validation_method.strip():
            issues.append('Predictive design requires an explicit validation procedure.')
        if not any(metric.strip() for metric in design.evaluation_metrics):
            issues.append('Predictive design requires evaluation metrics.')
    if design.target_feature and design.target_feature not in design.features:
        issues.append('The identified target must have its own feature and source mapping.')
    if (predictive_design(design) and design.target_feature
            and not any(f != design.target_feature for f in design.features)):
        issues.append('No predictors remain after separating the target.')
    if len(set(design.features)) != len(design.features):
        issues.append('Duplicate feature identifiers; specify each feature once.')
    for feature in design.features:
        matching = [item for item in design.feature_mapping if item.feature == feature]
        if len(matching) > 1:
            issues.append(f'{feature}: multiple mappings; exactly one is required.')
            continue
        if not matching or not matching[0].columns:
            issues.append(f'{feature}: no verified source-column mapping.')
            continue
        mapping = matching[0]
        sources = [(mapping.dataset_url, mapping.columns)] + [
            (source.dataset_url, source.columns) for source in mapping.additional_sources]
        if mapping.additional_sources and not mapping.join_keys.strip():
            issues.append(f'{feature}: multi-table mapping requires explicit join keys.')
        if mapping.additional_sources and not mapping.derivation.strip():
            issues.append(f'{feature}: multi-table mapping requires a derivation.')
        for url, columns in sources:
            if url not in schemas:
                issues.append(f'{feature}: dataset has not been verified.')
                continue
            if not columns:
                issues.append(f'{feature}: no columns specified for {url}.')
                continue
            missing = set(columns) - schemas[url]
            if missing:
                issues.append(f'{feature}: unavailable columns {", ".join(sorted(missing))}.')
    return issues


def verified_metric_options(datasets: list[Dataset]) -> list[dict]:
    """Suggest standard baseball derivations only from observed source schemas.

    @params {list[Dataset]} datasets: Inspected datasets.
    @returns {list[dict]}: Candidate feature definitions, not computed statistics.
    """
    result = []
    definitions = (
        ('era', ('ER', 'IPouts'), '27 * ER / IPouts'),
        ('k_per_9', ('SO', 'IPouts'), '27 * SO / IPouts'),
        ('bb_per_9', ('BB', 'IPouts'), '27 * BB / IPouts'),
        ('hr_per_9', ('HR', 'IPouts'), '27 * HR / IPouts'),
        ('whip', ('H', 'BB', 'IPouts'), '3 * (H + BB) / IPouts'),
        ('k_minus_bb_pct', ('SO', 'BB', 'BFP'), '100 * (SO - BB) / BFP'),
        ('starter_share', ('GS', 'G'), 'GS / G'),
        ('batting_average', ('H', 'AB'), 'H / AB'),
        ('on_base_pct', ('H', 'BB', 'HBP', 'AB', 'SF'), '(H + BB + HBP) / (AB + BB + HBP + SF)'),
        ('slugging_pct', ('H', '2B', '3B', 'HR', 'AB'), '(H + 2B + 2 * 3B + 3 * HR) / AB'),
        ('era', ('earnedRuns', 'outs'), '27 * earnedRuns / outs'),
        ('k_per_9', ('strikeOuts', 'outs'), '27 * strikeOuts / outs'),
        ('bb_per_9', ('baseOnBalls', 'outs'), '27 * baseOnBalls / outs'),
        ('hr_per_9', ('homeRuns', 'outs'), '27 * homeRuns / outs'),
        ('whip', ('hits', 'baseOnBalls', 'outs'), '3 * (hits + baseOnBalls) / outs'),
        ('k_minus_bb_pct', ('strikeOuts', 'baseOnBalls', 'battersFaced'), '100 * (strikeOuts - baseOnBalls) / battersFaced'),
        ('starter_share', ('gamesStarted', 'gamesPlayed'), 'gamesStarted / gamesPlayed'),
        ('k_minus_bb_pct', ('k_percent', 'bb_percent'), 'k_percent - bb_percent; confirm both are percentages'),
    )
    for dataset in datasets:
        if not dataset.verified:
            continue
        observed = usable_columns(dataset)
        keys = next((list(pair) for pair in (('playerID', 'yearID'), ('player_id', 'year'))
                     if set(pair).issubset(observed)), [])
        for feature, columns, formula in definitions:
            if set(columns).issubset(observed):
                result.append({'feature': feature, 'dataset_url': dataset.url,
                               'columns': list(dict.fromkeys([*keys, *columns])),
                               'derivation': formula,
                               'conditions': 'Verify metric semantics, aggregate additive components across disjoint stints before rates, reject zero denominators and respect missing values. For forecasting, derive from information available at the prediction date.'})
        for mapping in (('yearID', 'ER', 'IPouts', 'HR', 'BB', 'HBP', 'SO'),
                        ('year', 'earnedRuns', 'outs', 'homeRuns', 'baseOnBalls', 'hitBatsmen', 'strikeOuts')):
            if set(mapping).issubset(observed):
                season, earned, outs, homers, walks, hbp, strikeouts = mapping
                numerator = f'(13 * {homers} + 3 * ({walks} + {hbp}) - 2 * {strikeouts})'
                result.append({'feature': 'fip', 'dataset_url': dataset.url,
                               'columns': list(dict.fromkeys([*keys, *mapping])),
                               'derivation': f'3 * {numerator} / {outs} + season-specific FIP constant; calculate the constant as 27 * sum({earned}) / sum({outs}) minus 3 * sum({numerator}) / sum({outs}) across complete MLB totals for {season}.',
                               'conditions': 'Conditional: only use after confirming complete, non-overlapping league-season totals, verified HBP/BB definitions and positive outs, or obtain a separately verified season-specific constant. Do not label an unverified approximation FIP.'})
    return result


def design_requirements(design: ExperimentDesign) -> list[str]:
    """Return explicit essential gaps; legacy unclassified requests are reviewed independently."""
    if not design:
        return []
    schemas = {d.url: usable_columns(d) for d in design.datasets if d.verified}
    valid = {m.feature for m in design.feature_mapping
             if m.columns and all(cols and set(cols).issubset(schemas.get(url, set()))
                 for url, cols in [(m.dataset_url, m.columns)] +
                 [(src.dataset_url, src.columns) for src in m.additional_sources])
             and (not m.additional_sources or (m.join_keys.strip() and m.derivation.strip()))
             and sum(other.feature == m.feature for other in design.feature_mapping) == 1}
    return list(dict.fromkeys(x.strip() for x in design.essential_data
                             if x.strip() and x.strip() not in valid))


def design_contract_issues(design: ExperimentDesign) -> list[str]:
    """Validate explicit semantic roles without guessing roles from baseball column names."""
    if design is None:
        return ['No methodology was produced.']
    issues = feature_issues(design)
    if not design.objective.strip() or not design.analysis_type.strip():
        issues.append('Specify an objective and analysis type.')
    if not design.observation_unit.strip():
        issues.append('Specify the observation unit.')
    if not design.eligibility.strip():
        issues.append('Specify population eligibility.')
    if not design.missing_data_policy.strip():
        issues.append('Specify missing-data handling.')
    if predictive_design(design):
        predictors = set(design.predictor_features)
        keys = set(design.key_features)
        if not predictors:
            issues.append('Specify explicit predictor feature identifiers.')
        if predictors & keys or design.target_feature in predictors or design.target_feature in keys:
            issues.append('Predictors, identifiers and target must be disjoint.')
        if not (predictors | keys).issubset(set(design.features)):
            issues.append('Predictor and key identifiers must have verified feature mappings.')
        if not design.baseline.strip():
            issues.append('Specify an appropriate predictive baseline.')
        if not design.temporal_alignment.strip():
            issues.append('Specify information availability and alignment, or why temporal alignment is not applicable.')
    return issues
