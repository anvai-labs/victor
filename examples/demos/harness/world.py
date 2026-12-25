"""Invented data for one small distributor, Harbor Parts Co.

Every order, person, invoice and log line here is fictional and fixed, so each
demo can compute its expected answer independently of any model.
"""

from __future__ import annotations

import csv
import io
import math
import random
from statistics import NormalDist
from typing import Any

# ── Orders and packing slips ───────────────────────────────────────────────

ORDER_BOOK: list[dict[str, Any]] = [
    {"id": "SO-1001", "customer": "Bramford Metalworks", "ordered": 12, "shipped": 12},
    {"id": "SO-1002", "customer": "Halden Fabrication", "ordered": 8, "shipped": 5},
    {"id": "SO-1003", "customer": "Delta Tooling", "ordered": 10, "shipped": 10},
    {"id": "SO-1004", "customer": "Nortech Systems", "ordered": 6, "shipped": 3},
    {"id": "SO-1005", "customer": "Acme Robotics", "ordered": 4, "shipped": 4},
    {"id": "SO-1006", "customer": "Priya's Workshop", "ordered": 9, "shipped": 9},
]

# The same shipments as the warehouse saw them: mixed formats, one unknown order.
PACKING_SLIPS: list[str] = [
    "PS-4411 · Order SO-1001 · Bramford Metalworks · ordered 12 · shipped 12 ea · carrier R+L",
    "ps-4412 | ORDER so-1002 | Halden Fabrication | boxes: 2 | shipped five (5) of 8 | backorder: YES",
    "SLIP PS-4413 — order SO-1003 — Delta Tooling — qty ordered 10 — qty shipped 10 — packed by J.O.",
    "Order SO-1004 / Nortech Systems / 6 valve kits ordered / 3 shipped / 3 on QA hold (#77)",
    "PS-4415 SO-1005 Acme Robotics: ordered 4, shipped 4, freight prepaid",
    "PS-4416  SO-1006  Priya's Workshop  ordered nine (9)  shipped 9  signature required",
    "PS-4420 — SO-1009 — Larkspur Industries — ordered 3 — shipped 3 — rush",
]

# What the packing slips say was shipped, and the book without its own shipped column. Members
# that must read the slips get this book, so that the count is not already in front of them.
SLIP_QUANTITIES = {
    "SO-1001": 12,
    "SO-1002": 5,
    "SO-1003": 10,
    "SO-1004": 3,
    "SO-1005": 4,
    "SO-1006": 9,
    "SO-1009": 3,
}
ORDERED_BOOK: list[dict[str, Any]] = [
    {key: value for key, value in row.items() if key != "shipped"} for row in ORDER_BOOK
]

SHORT_ORDERS = ["SO-1002", "SO-1004"]
UNSHIPPED_UNITS = 6
UNKNOWN_ORDERS = ["SO-1009"]

# Weekly sales by store, for the hierarchy demos.
STORE_LINES: list[str] = [
    "Northgate: 3 orders — $6,200, $7,900, $4,300",
    "Eastbrook: 2 orders — $5,250, $4,000",
    "Southport: 4 orders — $3,075, $2,100, $4,500, $2,400",
    "Westfield: 1 order — $7,600",
]
STORE_TOTALS = {"Northgate": 18_400, "Eastbrook": 9_250, "Southport": 12_075, "Westfield": 7_600}
REGION_TOTALS = {"North": 27_650, "South": 19_675}
COMPANY_TOTAL = 47_325

# ── Refunds ────────────────────────────────────────────────────────────────

REFUND_POLICY = """Harbor Parts Co. refund policy (v3)
1. Parts may be returned within 90 days of purchase for a full refund.
2. Damaged-on-arrival claims are accepted within 30 days; after that, contact the carrier.
3. Services are non-refundable once performed, whatever the customer later thinks of the
   service. Deposits are refunded only if cancelled at
   least 48 hours before the appointment.
4. Change-of-mind returns within 30 days are refunded minus a 15% restocking fee (rounded to
   the cent). Change of mind means the customer received what they ordered and no longer
   want it; wrong-item shipments are the seller's error and follow rule 1."""

REFUNDS: list[dict[str, Any]] = [
    {
        "id": "RR-501",
        "customer": "Lena Ortiz",
        "amount": 84.00,
        "days": 20,
        "kind": "parts",
        "reason": "wrong item shipped",
    },
    {
        "id": "RR-502",
        "customer": "Marcus Chen",
        "amount": 210.50,
        "days": 120,
        "kind": "parts",
        "reason": "arrived damaged",
    },
    {
        "id": "RR-503",
        "customer": "Aisha Bello",
        "amount": 45.00,
        "days": 10,
        "kind": "services",
        "reason": "calibration was performed; the customer says it was not needed",
    },
    {
        "id": "RR-504",
        "customer": "Tom Novak",
        "amount": 32.75,
        "days": 55,
        "kind": "parts",
        "reason": "defective",
    },
    {
        "id": "RR-505",
        "customer": "Priya Nair",
        "amount": 19.99,
        "days": 5,
        "kind": "parts",
        "reason": "changed mind",
    },
    {
        "id": "RR-506",
        "customer": "Diego Ruiz",
        "amount": 150.00,
        "days": 75,
        "kind": "services",
        "reason": "deposit; the customer missed the appointment without cancelling",
    },
]

# request id -> (decision, refund amount, policy rule)
REFUND_TRUTH: dict[str, tuple[str, float, int]] = {
    "RR-501": ("approve", 84.00, 1),
    "RR-502": ("deny", 0.0, 2),
    "RR-503": ("deny", 0.0, 3),
    "RR-504": ("approve", 32.75, 1),
    "RR-505": ("approve", 16.99, 4),
    "RR-506": ("deny", 0.0, 3),
}

REFUND_EMAILS: list[str] = [
    'RR-501 — From: Lena Ortiz — "I bought brake pads (SKU BP-22) three weeks ago for $84.00 '
    'but received BP-24, which does not fit my truck. Can I return them?" '
    "(20 days since purchase, parts)",
    "RR-503 — From: Aisha Bello — \"I paid $45.00 for a calibration on the 2nd and I don't think "
    "it was needed. It was 10 days ago. I'd like my money back.\" (10 days since purchase, "
    "services, calibration was performed)",
]

# ── Expenses ───────────────────────────────────────────────────────────────

EXPENSE_POLICY = """Harbor Parts Co. expense policy (extract)
E1. A receipt is required for any expense over $25.
E2. Team meals are reimbursed up to $40 per attendee.
E3. An expense may be submitted only once; a later resubmission of an already approved
expense is the duplicate and is not reimbursed.
E4. Client gifts above $100 per client per year need prior VP approval on file."""

EXPENSES: list[dict[str, Any]] = [
    {
        "id": "EC-01",
        "employee": "Ana",
        "amount": 18.40,
        "category": "meals",
        "receipt": True,
        "attendees": 1,
        "note": "late-night release dinner",
    },
    {
        "id": "EC-02",
        "employee": "Ben",
        "amount": 132.00,
        "category": "travel",
        "receipt": False,
        "attendees": 1,
        "note": "hotel, one night",
    },
    {
        "id": "EC-03",
        "employee": "Ana",
        "amount": 9.99,
        "category": "travel",
        "receipt": False,
        "attendees": 1,
        "note": "parking",
    },
    {
        "id": "EC-04",
        "employee": "Cleo",
        "amount": 260.00,
        "category": "meals",
        "receipt": True,
        "attendees": 5,
        "note": "team dinner",
    },
    {
        "id": "EC-05",
        "employee": "Ben",
        "amount": 49.99,
        "category": "tools",
        "receipt": True,
        "attendees": 1,
        "note": "debugger license",
    },
    {
        "id": "EC-06",
        "employee": "Cleo",
        "amount": 210.00,
        "category": "travel",
        "receipt": True,
        "attendees": 1,
        "note": "conference registration resubmitted by mistake; the original EC-07 was "
        "already approved",
    },
    {
        "id": "EC-07",
        "employee": "Cleo",
        "amount": 210.00,
        "category": "travel",
        "receipt": True,
        "attendees": 1,
        "note": "conference registration",
    },
    {
        "id": "EC-08",
        "employee": "Dana",
        "amount": 330.00,
        "category": "gifts",
        "receipt": True,
        "attendees": 1,
        "note": "gift basket for client, no approval on file",
    },
]

EXPENSE_VIOLATIONS = {"EC-02": "E1", "EC-04": "E2", "EC-06": "E3", "EC-08": "E4"}

# ── Support tickets ────────────────────────────────────────────────────────

TICKETS: list[dict[str, str]] = [
    {"id": "T-1", "subject": "Invoice INV-2210 was charged twice", "queue": "billing"},
    {"id": "T-2", "subject": "Refund not received for order SO-1002", "queue": "billing"},
    {"id": "T-3", "subject": "Login loop after password reset", "queue": "technical"},
    {"id": "T-4", "subject": "Checkout returns error 500 since this morning", "queue": "technical"},
    {
        "id": "T-5",
        "subject": "Possible data breach: customer emails visible in search",
        "queue": "security",
    },
    {"id": "T-6", "subject": "Do you ship to Puerto Rico?", "queue": "generalist"},
]

# ── Incident ───────────────────────────────────────────────────────────────

INCIDENT_LOGS = (
    """17:31  checkout-api  deploy 2026.04.14 completed (migration 118: shipments.tracking_no)
17:33  checkout-api  GET /v1/track  p99 410ms (was 60ms)
17:38  checkout-api  WARN  slow query: SELECT status FROM shipments WHERE tracking_no = ? (2.9s)
17:41  checkout-api  ERROR TimeoutError: QueuePool limit of size 20 overflow 10 reached
17:44  checkout-api  502/504 rate 14%  (uptime check failing)
17:45  network       no packet loss on lb-1 → app-3; latency baseline
17:46  checkout-db   pg_stat_activity: 31 sessions, 29 active on shipments SELECT
""".strip()
)

MITIGATION_COMMAND = "harborctl deploy rollback 2026.04.14 --service checkout-api"

# ── Invoices ───────────────────────────────────────────────────────────────

INVOICE_FIELDS = (
    "invoice_number",
    "date",
    "due_date",
    "customer_name",
    "po_number",
    "subtotal",
    "tax",
    "total",
    "currency",
)

INVOICES: list[dict[str, str]] = [
    {
        "invoice_number": "INV-2210",
        "date": "2026-03-04",
        "due_date": "2026-04-03",
        "customer_name": "Acme Robotics",
        "po_number": "PO-77821",
        "subtotal": "1150.00",
        "tax": "92.00",
        "total": "1242.00",
        "currency": "USD",
    },
    {
        "invoice_number": "INV-2211",
        "date": "2026-03-09",
        "due_date": "2026-04-08",
        "customer_name": "Nortech Systems",
        "po_number": "N-4402",
        "subtotal": "418.00",
        "tax": "33.44",
        "total": "451.44",
        "currency": "USD",
    },
    {
        "invoice_number": "INV-2212",
        "date": "2026-03-18",
        "due_date": "2026-04-17",
        "customer_name": "Delta Tooling",
        "po_number": "DT-9",
        "subtotal": "2380.50",
        "tax": "190.44",
        "total": "2570.94",
        "currency": "USD",
    },
    {
        "invoice_number": "INV-2213",
        "date": "2026-03-21",
        "due_date": "2026-04-20",
        "customer_name": "Bramford Metalworks",
        "po_number": "BM-1180",
        "subtotal": "96.75",
        "tax": "7.74",
        "total": "104.49",
        "currency": "USD",
    },
    {
        "invoice_number": "INV-2214",
        "date": "2026-03-27",
        "due_date": "2026-04-26",
        "customer_name": "Halden Fabrication",
        "po_number": "HF-331",
        "subtotal": "640.00",
        "tax": "51.20",
        "total": "691.20",
        "currency": "USD",
    },
]

# The invoice whose total cannot be read. Its other fields are printed clearly.
ILLEGIBLE_INVOICE: dict[str, str | None] = {
    "invoice_number": "INV-2215",
    "date": "2026-04-02",
    "due_date": "2026-05-02",
    "customer_name": "Larkspur Industries",
    "po_number": "LI-77",
    "subtotal": "310.00",
    "tax": "24.80",
    "total": None,
    "currency": "USD",
}

INVOICE_TEXTS: list[str] = [
    """HARBOR PARTS CO. — INVOICE
Invoice #: INV-2210          Date: 2026-03-04        Due: 2026-04-03
Bill to: Acme Robotics      PO: PO-77821
Subtotal $1,150.00   Tax $92.00   TOTAL DUE $1,242.00 USD""",
    """----------------------------------------
harbor parts co. / invoice
----------------------------------------
invoice no.: INV-2211
issued: 9 March 2026 | payable by: 8 April 2026
customer: Nortech Systems | purchase order: N-4402
net 418.00 + vat 33.44 = 451.44 USD""",
    """>> Harbor Parts Co. << Invoice INV-2212
Date 2026-03-18                       Terms: net 30
Customer Delta Tooling                Your ref DT-9
                                        USD
Lines (12 items)                    2380.50
Sales tax                             190.44
Amount due                          *2570.94*""",
    """HARBOR PARTS CO. — INVOICE
Invoice #: INV-2213          Date: 2026-03-21        Due: 2026-04-20
Bill to: Bramford Metalworks PO: BM-1180
Subtotal $96.75   Tax $7.74   TOTAL DUE $104.49 USD""",
    """----------------------------------------
harbor parts co. / invoice
----------------------------------------
invoice no.: INV-2214
issued: 27 March 2026 | payable by: 26 April 2026
customer: Halden Fabrication | purchase order: HF-331
net 640.00 + vat 51.20 = 691.20 USD""",
    """HARBOR PARTS CO. — INVOICE
Invoice #: INV-2215          Date: 2026-04-02        Due: 2026-05-02
Bill to: Larkspur Industries PO: LI-77
Subtotal $310.00   Tax $24.80   TOTAL DUE $[illegible: smudged] USD""",
]

# ── Product datasheets (two attributes are deliberately absent) ───────────

DATASHEET_ATTRIBUTES = (
    "drive_size",
    "torque_range_nm",
    "weight_kg",
    "warranty_years",
    "country_of_origin",
)

DATASHEETS: dict[str, dict[str, str]] = {
    "TW-40": {
        "drive_size": '3/8"',
        "torque_range_nm": "40–200 Nm",
        "weight_kg": "1.4 kg",
        "warranty_years": "2 years",
        "country_of_origin": "Taiwan",
    },
    "TW-60": {
        "drive_size": '1/2"',
        "torque_range_nm": "60–300 Nm",
        "weight_kg": "2.1 kg",
        "warranty_years": "3 years",
        "country_of_origin": None,
    },
    "ProTorq X": {
        "drive_size": '1/2"',
        "torque_range_nm": "20–150 Nm",
        "weight_kg": None,
        "warranty_years": "5 years",
        "country_of_origin": "Germany",
    },
    "NanoDriver 3": {
        "drive_size": '1/4"',
        "torque_range_nm": "2–20 Nm",
        "weight_kg": "0.9 kg",
        "warranty_years": "1 year",
        "country_of_origin": "Vietnam",
    },
}

# ── Fact-check sources and claims ──────────────────────────────────────────

SOURCES: list[dict[str, str]] = [
    {"id": "S1", "text": "Harbor Parts Co. accepts returns of parts within 90 days of purchase."},
    {"id": "S2", "text": "The Newark warehouse closed on March 31; all stock moved to Trenton."},
    {"id": "S3", "text": "Contractors receive 7% off list price on fasteners."},
    {"id": "S4", "text": "Orders whose total exceeds $500 ship free."},
    {"id": "S5", "text": "Harbor Parts Co. employs 340 people across two sites."},
    {"id": "S6", "text": "The Trenton site operates two shifts, 06:00–22:00."},
]

# claim -> (verdict, source id or None)
CLAIMS: list[tuple[str, str, str | None]] = [
    ("Harbor accepts returns for 365 days.", "contradicted", "S1"),
    ("The Newark warehouse still ships orders.", "contradicted", "S2"),
    ("Trenton handles every East Coast order.", "insufficient", None),
    ("Contractors get 7% off fasteners.", "supported", "S3"),
    ("Contractors get free shipping on fasteners.", "insufficient", None),
    ("Orders above $500 ship free.", "supported", "S4"),
    ("Harbor employs fewer than 400 people.", "supported", "S5"),
    ("Harbor price-matches competitors.", "insufficient", None),
]

# ── A/B test for the significance and debate demos ─────────────────────────


def _events(seed: int, converted_b: int) -> str:
    """2,400 visitors: 1,200 per arm, 130 conversions in A, ``converted_b`` in B."""
    rng = random.Random(seed)
    rows = [("A", i < 130) for i in range(1200)] + [("B", i < converted_b) for i in range(1200)]
    rng.shuffle(rows)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["visitor_id", "variant", "converted"])
    for index, (variant, converted) in enumerate(rows):
        writer.writerow([f"v{index:05d}", variant, int(converted)])
    return buffer.getvalue()


def _two_proportion_p(a_success: int, b_success: int, n: int = 1200) -> float:
    p1, p2 = a_success / n, b_success / n
    pooled = (a_success + b_success) / (2 * n)
    se = math.sqrt(2 * pooled * (1 - pooled) / n)
    z = (p2 - p1) / se
    return 2 * (1 - NormalDist().cdf(abs(z)))


def _lift_interval(a_success: int, b_success: int, n: int = 1200) -> tuple[float, float]:
    """95% confidence interval of B minus A, in percentage points."""
    p1, p2 = a_success / n, b_success / n
    margin = NormalDist().inv_cdf(0.975) * math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)
    return round((p2 - p1 - margin) * 100, 1), round((p2 - p1 + margin) * 100, 1)


AB_TESTS: dict[str, dict[str, Any]] = {
    "weak": {
        "csv": _events(11, 145),
        "p": _two_proportion_p(130, 145),
        "significant": False,
        "lift_pct": round((145 / 130 - 1) * 100, 1),
        "conversions_b": 145,
        "interval": _lift_interval(130, 145),
    },
    "strong": {
        "csv": _events(12, 175),
        "p": _two_proportion_p(130, 175),
        "significant": True,
        "lift_pct": round((175 / 130 - 1) * 100, 1),
        "conversions_b": 175,
        "interval": _lift_interval(130, 175),
    },
}

# ── Code with three seeded defects, and a clean twin ───────────────────────

BILLING_BUGGY = '''"""Billing helpers for Harbor Parts Co.

Every function is pure: its result depends only on its arguments.
"""

MONTHLY_FEE = 49.00


def tier_price(units, discounts={}):
    """Return the monthly price of ``units`` seats after the discount for that quantity.

    ``discounts`` maps a quantity to a rate, for example {10: 0.05}; no entry, no discount.
    """
    rate = 1 - discounts.get(units, 0)
    discounts[units] = 0.05  # remember returning customers
    return round(MONTHLY_FEE * units * rate, 2)


def prorate(amount, days_used, days_in_period=30):
    """Return the part of ``amount`` covering ``days_used`` of a billing period.

    Raise ValueError when the period is empty or ``days_used`` lies outside it.
    """
    if days_in_period < 1 or not 0 <= days_used <= days_in_period:
        raise ValueError("days_used must lie within a period of at least one day")
    return round(amount * days_used / (days_in_period + 1), 2)


def is_business_day(day):
    """Return True when ``day`` is Monday through Friday."""
    return day.weekday() < 6


def late_fee(amount, days_late, rate=0.01):
    """Return ``rate`` of ``amount`` per late day, never negative and at most 20%."""
    return round(max(amount, 0) * min(max(days_late, 0) * max(rate, 0), 0.20), 2)
'''

BILLING_CLEAN = (
    BILLING_BUGGY.replace(
        "def tier_price(units, discounts={}):", "def tier_price(units, discounts=None):"
    )
    .replace(
        "    rate = 1 - discounts.get(units, 0)\n    discounts[units] = 0.05  # remember returning customers\n",
        "    rate = 1 - (discounts or {}).get(units, 0)\n",
    )
    .replace("(days_in_period + 1)", "days_in_period")
    .replace("return day.weekday() < 6", "return day.weekday() < 5")
)

# A finding is right when it names the function, the kind of defect and the faulty line.
DEFECT_KINDS = {
    "hidden_state": "something is remembered between calls, or an argument is modified",
    "wrong_result": "a number is calculated wrongly",
    "wrong_condition": "a true/false test accepts or rejects the wrong values",
    "missing_check": "bad input is not refused although the docstring says so",
    "other": "anything else",
}
BILLING_DEFECTS: list[dict[str, Any]] = [
    {
        "function": "tier_price",
        "kind": "hidden_state",
        "lines": ("discounts={}", "discounts[units]=0.05"),
    },
    {"function": "prorate", "kind": "wrong_result", "lines": ("days_in_period+1",)},
    {"function": "is_business_day", "kind": "wrong_condition", "lines": ("day.weekday()<6",)},
]
SCHEDUTIL_TEST_COUNT = 27  # hidden tests; a test asserts that this matches the suite

# ── Feature task with hidden tests ─────────────────────────────────────────

SCHEDUTIL_STUB = '''"""Scheduling utilities. TODO: implement parse_duration and validate_cron."""


def parse_duration(text):
    raise NotImplementedError


def validate_cron(expression):
    raise NotImplementedError
'''

SCHEDUTIL_PUBLIC_TESTS = """from schedutil import parse_duration, validate_cron


def test_hours_and_minutes():
    assert parse_duration("1h 30m") == 5400


def test_every_minute():
    assert validate_cron("* * * * *") is True
"""

SCHEDUTIL_HIDDEN_TESTS = """import pytest

from schedutil import parse_duration, validate_cron


@pytest.mark.parametrize("text, seconds", [
    ("45s", 45), ("2d", 172800), ("1h30m15s", 5415), ("30m1h", 5400), ("1m 30s", 90), ("10", 600),
])
def test_parse_duration(text, seconds):
    assert parse_duration(text) == seconds


@pytest.mark.parametrize("text", ["", "abc", "1x", "1h 30x", "-5m", "0s"])
def test_parse_duration_rejects(text):
    with pytest.raises(ValueError):
        parse_duration(text)


@pytest.mark.parametrize("expression, expected", [
    ("*/5 9-17 1-5 * *", True), ("0 0 * * 0", True), ("61 * * * *", False),
    ("* * * *", False), ("a * * * *", False), ("", False), ("1-70 * * * *", False),
    ("* * * 13 *", False), ("* 24 * * *", False), ("* * 32 * *", False), ("* * 0 * *", False),
    ("* * * * 7", False), ("*/0 * * * *", False), ("1,2 * * * *", False), ("0-30/10 * * * *", True),
])
def test_validate_cron(expression, expected):
    assert validate_cron(expression) is expected
"""

SCHEDUTIL_SOLUTION = r'''"""Scheduling utilities."""

import re

_UNIT = {"d": 86400, "h": 3600, "m": 60, "s": 1}
_DURATION = re.compile(r"(\d+)([dhms])")


def parse_duration(text):
    """Return ``text`` ("1h 30m", "45s", "10" = minutes) as seconds."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("duration must be a non-empty string")
    stripped = text.strip()
    if stripped.isdigit():
        return int(stripped) * 60
    total = 0
    position = 0
    for match in _DURATION.finditer(stripped):
        if stripped[position:match.start()].strip():
            raise ValueError(f"unexpected text in duration: {text!r}")
        total += int(match.group(1)) * _UNIT[match.group(2)]
        position = match.end()
    if stripped[position:].strip() or total == 0:
        raise ValueError(f"invalid duration: {text!r}")
    return total


_FIELD = re.compile(r"^(\*|\d+(?:-\d+)?)(?:/\d+)?$")


def validate_cron(expression):
    """Return True for a five-field cron expression within field ranges."""
    if not isinstance(expression, str):
        return False
    fields = expression.split()
    if len(fields) != 5:
        return False
    limits = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 6))
    for field, (low, high) in zip(fields, limits):
        if not _FIELD.match(field) or "/" in field and field.split("/")[1] == "0":
            return False
        base = field.split("/")[0]
        if base == "*":
            continue
        start, _, end = base.partition("-")
        start_value = int(start)
        end_value = int(end) if end else start_value
        if not low <= start_value <= end_value <= high:
            return False
    return True
'''
