"""
Canonical transaction schema for the MW analytics pipeline — DRAFT.

The pipeline (MWSalesSumm → DonorClassifier → forecast_*) today reads a
Salesforce-shaped DataFrame renamed to friendly column names inside
MW_functions.load_sales_file. The plan is to lift that shape into a
documented contract so other ticketing systems (Tessitura, PatronManager,
Spektrix, etc.) can feed the same downstream.

Each source gets an adapter under `sources/<vendor>.py` whose single public
function is:

    def load(path, logger) -> pd.DataFrame

The returned frame MUST satisfy `validate(df)` — one row per
transaction-line (one ticket line item, one dues line item, one donation
line item), with the columns defined below.

Derived columns the pipeline computes downstream are **not** part of the
canonical schema (AccountId hash, Subscriber flag, PatronStatus,
ChorusMember, Student, DuesTxn, Latitude/Longitude, RFM scores). Adapters
return raw transactions only.

**Final-state contract.** Every row in the returned frame represents the
current, authoritative state of a transaction line. Adapters MUST drop
superseded/placeholder/exchanged rows so downstream analytics don't
double-count. Concrete examples:
  - Salesforce-MW: subscription purchases create placeholder rows that are
    later marked TicketStatus='Deleted' when the subscriber picks specific
    performances (new rows are created for the chosen events). The adapter
    drops the Deleted rows so revenue and attendance are counted once.
  - Tessitura: 'Exchange' and 'Returned' statuses carry similar semantics;
    the adapter decides based on the exchange audit trail which row is
    final.
Audit trails belong in the source system, not in the canonical frame.

Status: DRAFT — the column list is extracted from the current
Salesforce-MW path. Mark up what should move to optional / be removed /
renamed before this is wired into the pipeline.
"""

from __future__ import annotations
import pandas as pd


# ─── Schema contract ─────────────────────────────────────────────────────
#
# Each entry:
#   dtype     : canonical pandas dtype the pipeline expects
#   required  : adapter MUST produce this column (missing → validation error)
#   nullable  : values may be NaN/None; False means every row must have a value
#   pii       : flag for the anonymization path (anon_DataMerge.csv etc.)
#   notes     : one-line description, including source-mapping hints
#
# "string" dtype means pandas 'string' / 'object'. "float64" / "int64" are
# the numpy types; datetimes are "datetime64[ns]".

CANONICAL_COLUMNS = {
    # ── Patron identity ─────────────────────────────────────────────────
    "AccountName": {
        "dtype": "string", "required": True, "nullable": False, "pii": True,
        "notes": "Primary patron identifier. Walk-up sales → literal 'Walk Up Sales'. "
                 "Downstream join key for donations.",
    },
    "FirstName": {
        "dtype": "string", "required": False, "nullable": True, "pii": True,
        "notes": "Used for board-roster merge; splittable from AccountName if adapter can't source directly.",
    },
    "LastName": {
        "dtype": "string", "required": False, "nullable": True, "pii": True,
        "notes": "Pair with FirstName for board-roster merge.",
    },
    "Email": {
        "dtype": "string", "required": False, "nullable": True, "pii": True,
        "notes": "Order-level email.",
    },
    "ContactEmail": {
        "dtype": "string", "required": False, "nullable": True, "pii": True,
        "notes": "Contact-record email (SF-specific; optional for other sources).",
    },
    "Address": {
        "dtype": "string", "required": False, "nullable": True, "pii": True,
        "notes": "Street. Normalized downstream (title-case, abbreviations).",
    },
    "City": {
        "dtype": "string", "required": False, "nullable": True, "pii": True,
        "notes": "Regex-corrected downstream via city_corrections.json.",
    },
    "State": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "US state 2-letter code preferred.",
    },
    "ZIP": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "String (preserves leading zeros). ZIP+4 stripped downstream.",
    },
    "ContactId": {
        "dtype": "string", "required": False, "nullable": True, "pii": True,
        "notes": "SF Contact-object ID (prefix '003'). Different from AccountId "
                 "(prefix '001'). Keep if source has per-contact IDs; "
                 "other vendors may fill with their own identifier.",
    },

    # ── Event identity ─────────────────────────────────────────────────
    "EventId": {
        "dtype": "string", "required": True, "nullable": False, "pii": False,
        "notes": "Stable per-event identifier. Joins to EventManifest.xlsx.",
    },
    "EventName": {
        "dtype": "string", "required": True, "nullable": False, "pii": False,
        "notes": "Source-name of the event. Pipeline overlays manifest EventName if different.",
    },
    "InstanceId": {
        "dtype": "string", "required": True, "nullable": False, "pii": False,
        "notes": "Per-performance identifier. Manifest keys on this. Adapters MUST "
                 "synthesize if the source doesn't distinguish instances (e.g. "
                 "single-performance-per-event systems): conventional synthesis is "
                 "f'{EventId}::{EventDate:%Y-%m-%d}' when a date is present, else "
                 "f'{EventId}::single'. Synthesis is deterministic and reversible.",
    },
    "EventInstance": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "Human-readable instance label (e.g. '2025-10-04 7:30pm').",
    },
    "EventDate": {
        "dtype": "datetime64[ns]", "required": True, "nullable": False, "pii": False,
        "notes": "Performance date (naive date, not tz-aware).",
    },
    "VenueName": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "Source venue name. Manifest VenueName wins downstream; keep for diagnostics.",
    },

    # ── Transaction identity ───────────────────────────────────────────
    "OrderNumber": {
        "dtype": "string", "required": True, "nullable": False, "pii": False,
        "notes": "Order-level grouping ID. Multiple ticket lines share one OrderNumber.",
    },
    "OrderItem": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "Line-item ID within an order. Optional; pipeline doesn't need "
                 "it today but keep if source has it.",
    },
    "OrderModifiedDate": {
        "dtype": "datetime64[ns]", "required": True, "nullable": False, "pii": False,
        "notes": "Order modification timestamp (was misnamed 'CreatedDate' in the SF path; "
                 "renamed at the canonical boundary). Used for recency / 'yearsOfData' "
                 "pruning downstream. Integration of this schema will require renaming "
                 "'CreatedDate' → 'OrderModifiedDate' across MW_functions / get_patron_details.",
    },

    # ── Ticket economics ───────────────────────────────────────────────
    "Quantity": {
        "dtype": "int64", "required": True, "nullable": False, "pii": False,
        "notes": "Ticket count on this line (1 for most; bulk buys > 1).",
    },
    "ItemPrice": {
        "dtype": "float64", "required": False, "nullable": True, "pii": False,
        "notes": "Per-ticket price before discounts.",
    },
    "TicketTotal": {
        "dtype": "float64", "required": True, "nullable": False, "pii": False,
        "notes": "Line-total actually paid. 0 for comps. Primary dollar signal.",
    },
    "PreDiscountTotal": {
        "dtype": "float64", "required": False, "nullable": True, "pii": False,
        "notes": "Line total before discount applied.",
    },
    "DiscountTotal": {
        "dtype": "float64", "required": False, "nullable": True, "pii": False,
        "notes": "Discount applied (signed convention matches source).",
    },
    "UnitDiscount": {
        "dtype": "float64", "required": False, "nullable": True, "pii": False,
        "notes": "Per-ticket discount amount.",
    },
    "UnitDiscountType": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "Discount mechanism label (percent, dollar, free comp, etc.).",
    },
    "DiscountCode": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "Discount-code name. Pipeline reads for 'Chorus Dues' detection.",
    },
    "AmountPaid": {
        "dtype": "float64", "required": False, "nullable": True, "pii": False,
        "notes": "Order-level payment total. Not currently used downstream; keep for audit.",
    },

    # ── Ticket attributes ──────────────────────────────────────────────
    "TicketType": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "Price-level name (General, Student, Member, etc.). "
                 "Pipeline reads for 'Student' flag.",
    },
    "TicketStatus": {
        "dtype": "string", "required": True, "nullable": False, "pii": False,
        "notes": "Row status for the FINAL-state transaction (Active, Comp, etc.). "
                 "Adapter MUST have already removed superseded/placeholder rows "
                 "per the final-state contract above — Salesforce-MW drops "
                 "TicketStatus='Deleted' because those are subscription-slot "
                 "placeholders replaced when the subscriber chooses specific "
                 "performances; other sources handle their own exchange/return "
                 "semantics. Downstream pipeline treats all surviving rows as "
                 "real sales.",
    },
    "PriceLevel": {
        "dtype": "float64", "required": False, "nullable": True, "pii": False,
        "notes": "Numeric face-value of the price tier.",
    },
    "Allocation": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "Seat allocation / section name.",
    },
    # IsComp intentionally NOT in the ticket schema. Downstream derives a comp
    # flag from TicketTotal == 0 (see forecast_comp_split, forecast_2526_full_season).
    # In MW's SF data the two signals match on every row (78,837/78,837), and
    # ticket donations live in the separate donor-history stream (Account Name +
    # Donation Name records, e.g. "returned tickets for resale"), not as ticket
    # rows with IsComp=True & TicketTotal>0. Other vendors (Tessitura, Spektrix,
    # PatronManager) keep the same separation at the record boundary.

    # ── Donation add-ons ──────────────────────────────────────────────
    # Ticket-time donations are real and load-bearing — ~4.5% of MW revenue
    # ($299k across 4,762 rows in the current dataset). They're NOT duplicates
    # of the donor-history stream: ticket-time donations capture giving
    # attached to a ticket purchase, while donor history captures the rest
    # (Annual Fund, major gifts). A complete donor picture sums both.
    "DonationAmount": {
        "dtype": "float64", "required": False, "nullable": True, "pii": False,
        "notes": "Donation amount attached to a ticket order. Subscription "
                 "orders in Salesforce inflate this ~7× (SF duplicates the "
                 "donation across every subscribed performance); the adapter "
                 "MUST keep the amount on the Subscription row only and zero "
                 "it on the chosen-performance rows, per the final-state "
                 "contract. See MW_functions.final_processing_and_output for "
                 "the SF implementation.",
    },
    "DonationName": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "Donation program/fund name. Free text (e.g. 'Annual Fund 2025', "
                 "'Unused Ticket Donation'). PII-adjacent in some vendor exports.",
    },

    # ── Order metadata (optional, used only for diagnostics today) ─────
    "OrderStatus": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "Order-level status (Paid, Pending, Refunded).",
    },
    "OrderSource": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "Channel (web, box office, phone).",
    },
    "Method": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "Delivery method (mail, print-at-home, will-call).",
    },
    "Origin": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "Order origin tag.",
    },
    "PaymentMethod": {
        "dtype": "string", "required": False, "nullable": True, "pii": False,
        "notes": "Credit card, cash, check, etc.",
    },
}


REQUIRED_COLUMNS = [c for c, s in CANONICAL_COLUMNS.items() if s["required"]]
OPTIONAL_COLUMNS = [c for c, s in CANONICAL_COLUMNS.items() if not s["required"]]
PII_COLUMNS      = [c for c, s in CANONICAL_COLUMNS.items() if s.get("pii")]


# ─── Validation entry point ──────────────────────────────────────────────

class SchemaValidationError(ValueError):
    """Raised when an adapter's output doesn't satisfy the canonical contract."""


def validate(df: pd.DataFrame, source: str = "<unknown>", strict: bool = True) -> None:
    """Validate an adapter's return DataFrame against the canonical schema.

    Raises SchemaValidationError on any violation. `strict=False` downgrades
    dtype mismatches and unknown-column warnings to logger.warning
    (required-column and null-in-non-nullable always raise).

    Rules checked:
      1. All REQUIRED_COLUMNS are present.
      2. No column has a dtype grossly incompatible with its canonical dtype.
         (We allow object/string interchange and numeric width promotion.)
      3. Non-nullable columns have no null values.
      4. If strict: unknown columns raise; if not strict: logged.
    """
    errors: list[str] = []
    warnings_: list[str] = []

    # 1. Required columns
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        errors.append(f"missing required columns: {missing}")

    # 2+3. dtype and nullability
    for col, spec in CANONICAL_COLUMNS.items():
        if col not in df.columns:
            continue
        s = df[col]
        if not spec["nullable"] and s.isna().any():
            errors.append(
                f"{col}: {int(s.isna().sum())} null values but column is non-nullable"
            )
        expected = spec["dtype"]
        if not _dtype_compatible(s, expected):
            msg = f"{col}: dtype {s.dtype} not compatible with canonical {expected!r}"
            (errors if strict else warnings_).append(msg)

    # 4. Unknown columns
    unknown = [c for c in df.columns if c not in CANONICAL_COLUMNS]
    if unknown:
        msg = f"columns outside canonical schema: {unknown}"
        (errors if strict else warnings_).append(msg)

    if warnings_:
        import logging
        log = logging.getLogger(__name__)
        for w in warnings_:
            log.warning("[%s] schema warning: %s", source, w)

    if errors:
        bullet = "\n  - ".join(errors)
        raise SchemaValidationError(
            f"[{source}] canonical schema validation failed:\n  - {bullet}"
        )


def _dtype_compatible(series: pd.Series, expected: str) -> bool:
    """Loose dtype compatibility — object/string interchange, numeric upcast."""
    actual = str(series.dtype)
    if expected == actual:
        return True
    if expected == "string" and actual in ("object", "string"):
        return True
    if expected == "float64" and actual in ("float32", "float64", "int64", "int32", "Int64"):
        return True
    if expected == "int64" and actual in ("int32", "int64", "Int64"):
        return True
    if expected == "datetime64[ns]" and actual.startswith("datetime64"):
        return True
    if expected == "boolean" and actual in ("bool", "boolean"):
        return True
    return False


# ─── Adapter helpers ─────────────────────────────────────────────────────

def coerce_to_canonical(df: pd.DataFrame) -> pd.DataFrame:
    """Best-effort dtype coercion for a mostly-canonical frame.

    Adapters can call this after renaming columns to avoid hand-coding
    `pd.to_datetime` / `pd.to_numeric` for every canonical column.
    Non-destructive: unknown columns pass through untouched.
    """
    out = df.copy()
    for col, spec in CANONICAL_COLUMNS.items():
        if col not in out.columns:
            continue
        dtype = spec["dtype"]
        if dtype == "datetime64[ns]":
            out[col] = pd.to_datetime(out[col], errors="coerce")
        elif dtype in ("float64", "int64"):
            out[col] = pd.to_numeric(out[col], errors="coerce")
            if dtype == "int64":
                out[col] = out[col].fillna(0).astype("int64")
        elif dtype == "string":
            out[col] = out[col].astype("string")
        elif dtype == "boolean":
            out[col] = out[col].astype("boolean")
    return out
