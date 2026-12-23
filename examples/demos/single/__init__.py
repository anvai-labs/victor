"""Single-agent demos, one per domain, run on the real framework runtime."""

from .claim_significance import demo as claim_significance_demo
from .comparison_matrix import demo as comparison_matrix_demo
from .fact_check_sources import demo as fact_check_sources_demo
from .invoice_extraction import demo as invoice_extraction_demo
from .plan_build_hidden_tests import demo as plan_build_hidden_tests_demo
from .review_seeded_defects import demo as review_seeded_defects_demo

DEMOS = (
    review_seeded_defects_demo,
    plan_build_hidden_tests_demo,
    claim_significance_demo,
    fact_check_sources_demo,
    comparison_matrix_demo,
    invoice_extraction_demo,
)
