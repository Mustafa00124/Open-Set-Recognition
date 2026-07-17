# Data Workflow Status

The Data dashboard covers data-diversity, semantic-embedding, class-similarity,
and custom-model workflows. For the concepts, inputs, and artifact locations,
see [Geometry and diversity](GEOMETRY_AND_DIVERSITY.md).

## Current implementation boundary

Unlike the Home and Results workflows, the Data workflow does not yet expose a
stable `dashboard.services.data` API. Its dashboard behavior is centred in
`dashboard/pages/3_Data.py`; reusable metric computation is mainly in
`geometric/data_metrics.py`, while custom diversity-model training is in
`geometric/utils/custom_diversity_training.py`.

Do not rely on older examples that import `dashboard.services.data.*`: that
package is not present in the current repository. When the Data page is split
into services, this document can become the operational API reference.
