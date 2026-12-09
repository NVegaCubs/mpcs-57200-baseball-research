import hashlib
from pathlib import Path

from utils.constants import Constants
from utils.exceptions import SecurityError

from pydantic import BaseModel, Field, create_model

from experiment.design import usable_columns
from utils.models import Dataset, DesignOutline, FeatureMapping, FeatureSource


def dataset_id(dataset: Dataset) -> str:
    """Return a stable identifier for a verified dataset's canonical URL."""
    return 'ds_' + hashlib.sha256(dataset.url.encode()).hexdigest()[:16]


def verified_catalog(datasets: list[Dataset]) -> dict[str, Dataset]:
    """Expose only inspected datasets with observed source columns."""
    return {dataset_id(item): item for item in datasets
            if item.verified and item.profile.get('columns')}


def catalog_context(datasets: list[Dataset]) -> list[dict]:
    """Describe canonical identifiers and exact observed columns without acquisition URLs."""
    return [{'dataset_id': key, 'name': item.name, 'columns': sorted(usable_columns(item)), 'empty_columns': sorted(set(item.profile['columns']) - usable_columns(item)),
             'description': item.description, 'rows': item.profile.get('rows'),
             'profile': {k: v for k, v in item.profile.items()
                         if k not in ('columns', 'sample', 'sha256', 'season_retrieval')}}
            for key, item in verified_catalog(datasets).items()]


def complete_roles(outline: DesignOutline) -> DesignOutline:
    """Require mappings for all explicitly declared variables, including outcome and keys."""
    features = list(dict.fromkeys(x for x in [*outline.features, *outline.predictor_features,
                                              *outline.key_features, outline.target_feature] if x))
    return outline.model_copy(update={'features': features})


def mapping_schema(outline: DesignOutline, datasets: list[Dataset]) -> type[BaseModel]:
    """Parse proposed mappings; enforce catalog membership independently for each row."""
    catalog = verified_catalog(datasets)
    if not catalog or not outline.features:
        raise ValueError('Source mapping requires verified schemas and declared variables.')
    # Validate references per row after parsing, so one invalid identifier cannot discard valid rows.
    dataset_ref = str
    feature_ref = str
    source = create_model('CatalogSource', dataset_id=(dataset_ref, ...),
                          columns=(list[str], Field(default_factory=list)))
    mapping = create_model('CatalogFeatureMapping', feature=(feature_ref, ...),
                           dataset_id=(dataset_ref, ...), columns=(list[str], Field(default_factory=list)),
                           derivation=(str, ''), additional_sources=(list[source], Field(default_factory=list)),
                           join_keys=(str, ''))
    return create_model('CatalogMappings', feature_mapping=(list[mapping], Field(default_factory=list)),
                        essential_data=(list[str], ...),
                        unmapped_features=(list[feature_ref], Field(default_factory=list)))


def resolve_mappings(response: BaseModel, datasets: list[Dataset], allowed_features: list[str] | None = None) -> tuple[list[FeatureMapping], list[str]]:
    """Convert catalog references to trusted URLs and reject unsupported columns.

    Invalid mappings are omitted with explicit diagnostics, not silently substituted.
    """
    catalog = verified_catalog(datasets)
    mappings, issues = [], []
    for item in response.feature_mapping:
        if allowed_features is not None and item.feature not in allowed_features:
            issues.append("Mapping returned outside the requested feature set; ignored.")
            continue
        references = [item, *item.additional_sources]
        errors = []
        for source in references:
            if not source.columns:
                errors.append(f'{item.feature}: source columns are missing.')
            dataset = catalog.get(source.dataset_id)
            if dataset is None:
                errors.append(f'{item.feature}: unknown dataset identifier.')
            else:
                missing = sorted(set(source.columns) - usable_columns(dataset))
                if missing:
                    errors.append(f'{item.feature}: {dataset.name} lacks columns {", ".join(missing)}.')
        if errors:
            issues.extend(errors)
            continue
        if item.additional_sources and (not item.join_keys.strip() or not item.derivation.strip()):
            issues.append(f'{item.feature}: additional sources require explicit join keys and derivation.')
            continue
        mappings.append(FeatureMapping(feature=item.feature, dataset_url=catalog[item.dataset_id].url,
                         columns=item.columns, derivation=item.derivation, join_keys=item.join_keys,
                         additional_sources=[FeatureSource(dataset_url=catalog[s.dataset_id].url, columns=s.columns)
                                             for s in item.additional_sources]))
    return mappings, issues


def complete_direct_mappings(outline: DesignOutline, mappings: list[FeatureMapping],
                             datasets: list[Dataset]) -> list[FeatureMapping]:
    """Map unique raw columns, including explicit essential inputs outside the feature list.

    Register recovered essential inputs in the outline without making them predictors.
    Never infer derived outcomes or joins.
    """
    result = list(mappings)
    mapped = {m.feature for m in result}
    candidates = list(dict.fromkeys(outline.features + outline.essential_data))
    for feature in candidates:
        if feature in mapped or feature == outline.target_feature:
            continue
        matches = [d for d in verified_catalog(datasets).values() if feature in usable_columns(d)]
        if len(matches) == 1:
            result.append(FeatureMapping(feature=feature, dataset_url=matches[0].url, columns=[feature]))
            if feature not in outline.features:
                outline.features.append(feature)
    return result


def omit_unmapped_optional(outline: DesignOutline, mappings: list[FeatureMapping]) -> DesignOutline:
    """Remove only explicitly nonessential unmapped variables, preserving required roles."""
    protected = set(outline.key_features + outline.essential_data + [outline.target_feature])
    optional = set(outline.beneficial_data + outline.optional_data) - protected
    omitted = optional.intersection(outline.features) - {m.feature for m in mappings}
    if not omitted:
        return outline
    return outline.model_copy(update={
        'features': [f for f in outline.features if f not in omitted],
        'predictor_features': [f for f in outline.predictor_features if f not in omitted],
        'limitations': outline.limitations + ['Unmapped nonessential variables omitted: ' + ', '.join(sorted(omitted)) + '. Review affected hypotheses before approval.']})


def recoverable_candidates(state, security) -> list[Dataset]:
    """Recheck cached data from a failed discovery checkpoint before reconsideration.

    Legacy exclusions without reasons remain provisional; explicit exclusions
    cannot be revived by checkpoint recovery. This grants no design approval.
    """
    recovered = {}
    for item in state.inspected_datasets + state.datasets:
        if (not item.verified or item.url in state.dataset_rejection_reasons
                or not usable_columns(item) or not item.local_path):
            continue
        relative = Path(item.local_path)
        if relative.is_absolute() or len(relative.parts) < 2 or relative.parts[0] != 'data':
            continue
        try:
            path = security.validate_experiment_path(state.experiment_id, relative)
            expected = item.profile.get('sha256')
            if (not expected or not path.is_file() or path.stat().st_size > Constants.MAX_DOWNLOAD_BYTES
                    or hashlib.sha256(path.read_bytes()).hexdigest() != expected):
                continue
        except (SecurityError, OSError, ValueError):
            continue
        recovered[item.url] = item
    return list(recovered.values())
