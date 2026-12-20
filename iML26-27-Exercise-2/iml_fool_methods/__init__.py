"""iML 26/27 Exercise 2: fooling feature-importance methods on real datasets."""

from iml_fool_methods.data import Dataset, load_credit_default, load_diamonds, load_house_sales
from iml_fool_methods.importance import (
    CFIResult,
    ConditionalSampler,
    FormulaSampler,
    MarginalSampler,
    TreeSubgroupSampler,
    conditional_feature_importance,
    loco_cross_validated,
    permutation_importance_classifier,
    pimp_null_distribution,
    pimp_p_values,
)

__all__ = [
    "CFIResult",
    "ConditionalSampler",
    "Dataset",
    "FormulaSampler",
    "MarginalSampler",
    "TreeSubgroupSampler",
    "conditional_feature_importance",
    "load_credit_default",
    "load_diamonds",
    "load_house_sales",
    "loco_cross_validated",
    "permutation_importance_classifier",
    "pimp_null_distribution",
    "pimp_p_values",
]
