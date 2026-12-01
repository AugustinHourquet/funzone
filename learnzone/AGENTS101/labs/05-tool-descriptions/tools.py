"""AGENTS101 lab 05: the three tools, a small JSON Schema check, and the one TODO.

The tools are real code that runs on the fictional filings in fixtures/. They are
deliberately tolerant, like many internal APIs: a year they cannot parse quietly
becomes the latest year, and a bare year as a rate date quietly becomes 31 December.
That tolerance is what lets a vague call return wrong data without an error.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"
FILINGS: dict = {k: v for k, v in json.loads((FIXTURES / "filings.json").read_text()).items()
                 if not k.startswith("_")}
FX_RATES: dict = {k: v for k, v in json.loads((FIXTURES / "fx_rates.json").read_text()).items()
                  if not k.startswith("_")}
LINE_ITEMS = ["cash", "ebitda", "net_debt", "net_income", "revenue", "total_assets"]


class ToolError(Exception):
    """A tool execution failure. `code` is what an opaque error shows; `message` is the detail."""

    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def estimate_tokens(text: str) -> int:
    """Rough size in tokens: 4 characters per token. An estimate, not a tokenizer."""
    return math.ceil(len(text) / 4)


# ----------------------------------------------------------------------------
# The tools. Each returns (text for the context window, size in tokens).
# ----------------------------------------------------------------------------
def _company(name) -> tuple[str, dict]:
    for key, data in FILINGS.items():
        if isinstance(name, str) and name.strip().lower() == key.lower():
            return key, data
    raise ToolError(404, f"company {name!r} not found")


def _fiscal_year(value, company: str, data: dict) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        year = value
    elif isinstance(value, str) and re.fullmatch(r"\s*\d{4}\s*", value):
        year = int(value)
    else:  # None, "latest", "FY24", "last year": quietly use the latest year
        year = max(int(y) for y in data["years"])
    if str(year) not in data["years"]:
        raise ToolError(404, f"fiscal_year {year} not found for {company}")
    return year


def _result(payload: dict) -> tuple[str, int]:
    text = json.dumps(payload)
    return text, estimate_tokens(text)


def filings_get_line_item(company=None, fiscal_year=None, line_item=None, **_) -> tuple[str, int]:
    name, data = _company(company)
    year = _fiscal_year(fiscal_year, name, data)
    items = data["years"][str(year)]["line_items"]
    if line_item not in items:
        raise ToolError(404, f"line_item {line_item!r} not found")
    page = data["years"][str(year)]["pages"][0]
    return _result({"company": name, "fiscal_year": year, "period_end": f"{year}-{data['fiscal_year_end']}",
                    "line_item": line_item, "value": items[line_item], "currency": data["currency"],
                    "scale": data["scale"], "source": f"p. {page['page']}, {page['section']}"})


def filings_search_report(company=None, fiscal_year=None, query="", response_format="detailed",
                          **_) -> tuple[str, int]:
    name, data = _company(company)
    year = _fiscal_year(fiscal_year, name, data)
    pages = data["years"][str(year)]["pages"]
    terms = [t for t in re.findall(r"[a-z0-9]+", str(query).lower()) if len(t) >= 3]
    scored = sorted(((sum(t in p["text"].lower() for t in terms), p) for p in pages),
                    key=lambda sp: (-sp[0], sp[1]["page"]))
    hits = [p for score, p in scored if score > 0][:2]
    if not hits:
        return _result({"company": name, "fiscal_year": year, "matches": 0,
                        "sections": [p["section"] for p in pages]})
    if response_format == "concise":
        snippets = []
        for p in hits:
            sentences = [s for s in re.split(r"(?<=\.)\s+", p["text"]) if any(t in s.lower() for t in terms)]
            snippets.append({"page": p["page"], "section": p["section"], "snippet": " ".join(sentences)[:200]})
        return _result({"company": name, "fiscal_year": year, "matches": snippets})
    # "detailed": whole pages. The page texts are short stand-ins; count their design size.
    text = json.dumps({"company": name, "fiscal_year": year,
                       "pages": [{"page": p["page"], "section": p["section"], "text": p["text"]} for p in hits]})
    return text, sum(p["design_tokens"] for p in hits)


def fx_get_closing_rate(base_currency=None, quote_currency="EUR", rate_date=None, **_) -> tuple[str, int]:
    base = str(base_currency).strip().upper()
    if base not in FX_RATES or str(quote_currency).strip().upper() != "EUR":
        raise ToolError(404, f"no {base}/{quote_currency} rates in the table")
    rates = FX_RATES[base]
    if rate_date is None:
        rate_date = max(rates)                       # quietly the latest date
    elif re.fullmatch(r"\d{4}", str(rate_date).strip()):
        rate_date = f"{str(rate_date).strip()}-12-31"  # quietly 31 December
    if rate_date not in rates:
        raise ToolError(404, f"no {base}/EUR closing rate on {rate_date}")
    return _result({"base_currency": base, "quote_currency": "EUR", "rate_date": rate_date,
                    "rate": rates[rate_date], "meaning": f"1 {base} = {rates[rate_date]} EUR"})


TOOLS = {f.__name__: f for f in (filings_search_report, filings_get_line_item, fx_get_closing_rate)}


# ----------------------------------------------------------------------------
# Schema check: the subset of JSON Schema the tool definitions use.
# ----------------------------------------------------------------------------
_TYPES = {"string": str, "integer": int, "number": (int, float), "object": dict, "array": list, "boolean": bool}


def check_schema(definition: dict, args: dict) -> list[str]:
    """Return the problems with `args` against one tool definition's parameters (empty = valid)."""
    schema = definition["function"]["parameters"]
    properties = schema.get("properties", {})
    problems = [f"{name} is required" for name in schema.get("required", []) if name not in args]
    for name, value in args.items():
        spec = properties.get(name)
        if spec is None:
            if schema.get("additionalProperties") is False:
                problems.append(f"{name} is not a parameter")
            continue
        expected = _TYPES.get(spec.get("type"))
        if expected and (not isinstance(value, expected) or (isinstance(value, bool) and spec["type"] != "boolean")):
            problems.append(f"{name} must be {spec['type']}")
            continue
        if "enum" in spec and value not in spec["enum"]:
            problems.append(f"{name} must be one of the enum values")
        if "pattern" in spec and not re.search(spec["pattern"], str(value)):
            problems.append(f"{name} must match {spec['pattern']}")
        if "minimum" in spec and value < spec["minimum"] or "maximum" in spec and value > spec["maximum"]:
            problems.append(f"{name} out of range")
    return problems


# ----------------------------------------------------------------------------
# The one TODO: actionable errors (used by --errors actionable)
# ----------------------------------------------------------------------------
def validate_args(tool_name: str, args: dict) -> dict | None:
    """Check fiscal_year and line_item against what the filings actually hold.

    Return None when the arguments are fine (or the check does not apply), else a
    tool execution error in MCP style: {"isError": True, "content": "..."}.
    """
    # TODO (the only one, 10 lines or fewer). Applies to filings_get_line_item and
    # filings_search_report when args["company"] is a key of FILINGS (else return None).
    # Available years: FILINGS[company]["years"] (keys are strings, "2024"; compare as
    # int). Available line items: LINE_ITEMS. For the first of fiscal_year, line_item
    # that is in args but not available, return {"isError": True, "content":
    # "<field> <value> not available for <company>. Available: <sorted list>."}, e.g.
    # "fiscal_year 2025 not available for ACME SA. Available: 2022, 2023, 2024."
    # Until you write this, --errors actionable falls back to opaque errors.
    # Confirm with: uv run check.py
    raise NotImplementedError
