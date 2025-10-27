"""Company enrichment helper using the OpenAI Responses API.

This script reads company names from an Excel workbook, uses the OpenAI
Responses API to gather additional information, and writes the enriched
information back to the workbook.  It is intentionally light on external
dependencies – only :mod:`openpyxl` is required for Excel IO – so that it can be
used in simple environments.

The module exposes a :func:`main` entry point and can be executed as a script.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence

try:  # ``openpyxl`` is optional but required for reading/writing Excel files.
    from openpyxl import load_workbook
    from openpyxl.workbook import Workbook
except ImportError:  # pragma: no cover - handled at runtime when the dependency is missing.
    load_workbook = None  # type: ignore[assignment]
    Workbook = None  # type: ignore[assignment]

try:  # The OpenAI client is only imported when available so that unit tests can stub it.
    from openai import OpenAI
    from openai import APIConnectionError, APIError, APIStatusError, RateLimitError
except Exception:  # pragma: no cover - the script can still be inspected without the SDK.
    OpenAI = None  # type: ignore[assignment]
    APIConnectionError = APIError = APIStatusError = RateLimitError = Exception  # type: ignore

__all__ = [
    "CompanyPayload",
    "collect_company_names",
    "enrich_companies",
    "main",
    "request_company_info",
    "write_enriched_data",
]

LOGGER = logging.getLogger(__name__)


@dataclass
class CompanyPayload:
    """Structured representation for the information returned by the model."""

    公司名称: str
    网站: Optional[str]
    行业: Optional[str]
    产品: Optional[str]
    联系人: Optional[str]
    联系方式: Optional[str]
    邮箱: Optional[str]
    地址: Optional[str]

    def to_row(self) -> Dict[str, Optional[str]]:
        return {
            "公司名称": self.公司名称,
            "网站": self.网站,
            "行业": self.行业,
            "产品": self.产品,
            "联系人": self.联系人,
            "联系方式": self.联系方式,
            "邮箱": self.邮箱,
            "地址": self.地址,
        }


PROMPT_TEMPLATE = """你是一名商业调研助手，请根据提供的公司名称补充下列字段。\n\n```
{{
  "公司名称": "原始公司名称",
  "网站": "公司的官方网址或常用业务网站，如未知请写 null",
  "行业": "公司所在行业的简短描述",
  "产品": "公司的主要产品或服务",
  "联系人": "公开可获得的联系人（职位+姓名），若没有则填 null",
  "联系方式": "主要联系电话或客服电话，若未知填 null",
  "邮箱": "公开邮箱地址，若未知填 null",
  "地址": "公开的公司办公地址，若未知填 null"
}}
```
\n请严格输出一个 JSON 对象，不要包含额外说明。\n\n公司名称：{company_name}\n"""


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enrich company information using OpenAI Responses API")
    parser.add_argument("workbook", help="Path to the Excel workbook that包含公司名称")
    parser.add_argument(
        "--output",
        help="Path of the enriched workbook. When omitted the source workbook is updated in-place.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", "gpt-4.1-mini"),
        help="Model name to use when querying the Responses API.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Number of times each request is retried on transient errors.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.5,
        help="Delay in seconds between API calls to avoid hitting rate limits.",
    )
    parser.add_argument(
        "--start-row",
        type=int,
        default=2,
        help="Row index (1-based) in the worksheet from which company names should be read.",
    )
    return parser.parse_args(argv)


def ensure_openpyxl_available() -> None:
    if load_workbook is None:
        raise RuntimeError(
            "openpyxl is required to read and write Excel workbooks. Install it with `pip install openpyxl`."
        )


def collect_company_names(path: str, start_row: int = 2, column: int = 1) -> List[str]:
    """Collect company names from the specified workbook column."""

    ensure_openpyxl_available()
    wb = load_workbook(path)
    ws = wb.active

    names: List[str] = []
    for row in ws.iter_rows(min_row=start_row, min_col=column, max_col=column):
        cell = row[0]
        value = cell.value
        if value is None:
            continue
        name = str(value).strip()
        if name:
            names.append(name)
    return names


def build_prompt(company_name: str) -> str:
    return PROMPT_TEMPLATE.format(company_name=company_name)


def _create_response_with_compatibility(
    client: "OpenAI", *, kwargs: MutableMapping[str, object]
):
    """Invoke ``client.responses.create`` handling SDKs without ``response_format``.

    Older versions of the OpenAI Python SDK (<=1.36) do not support the
    ``response_format`` keyword argument.  In that case we transparently retry
    without it so that existing installations continue to work.
    """

    kwargs = dict(kwargs)  # shallow copy so callers do not see mutations
    try:
        return client.responses.create(**kwargs)
    except TypeError as exc:
        if "response_format" in kwargs and "unexpected keyword argument 'response_format'" in str(exc):
            LOGGER.warning(
                "OpenAI SDK does not support `response_format`; falling back to prompt-based JSON enforcement."
            )
            kwargs.pop("response_format", None)
            return client.responses.create(**kwargs)
        raise


def _response_text(payload: object) -> str:
    """Extract free-form text from the Responses API payload."""

    if payload is None:
        return ""

    if hasattr(payload, "output") and isinstance(payload.output, Iterable):
        pieces: List[str] = []
        for block in payload.output:  # type: ignore[attr-defined]
            block_type = getattr(block, "type", None)
            if block_type == "output_text":
                pieces.append(getattr(block, "text", ""))
        if pieces:
            return "".join(pieces)

    if hasattr(payload, "output_text"):
        text = getattr(payload, "output_text")
        if isinstance(text, str):
            return text

    if hasattr(payload, "choices") and isinstance(payload.choices, Sequence):
        from typing import Any  # local import to avoid top-level dependency

        texts: List[str] = []
        for choice in payload.choices:  # type: ignore[attr-defined]
            message = getattr(choice, "message", None)
            if message is None:
                continue
            content = getattr(message, "content", None)
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, Sequence):
                texts.extend(str(part) for part in content)
        if texts:
            return "\n".join(texts)

    return str(payload)


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        _, _, remainder = text.partition("\n")
        if remainder.startswith("json"):
            remainder = remainder.partition("\n")[2]
        text = remainder.rsplit("```", 1)[0].strip()
    return text


def request_company_info(
    client: "OpenAI",
    company_name: str,
    model: str,
    *,
    max_retries: int = 3,
    retry_delay: float = 1.5,
) -> CompanyPayload:
    """Request structured company information from the OpenAI Responses API."""

    prompt = build_prompt(company_name)
    response_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "CompanyInformation",
            "schema": {
                "type": "object",
                "properties": {
                    "公司名称": {"type": "string"},
                    "网站": {"type": ["string", "null"]},
                    "行业": {"type": ["string", "null"]},
                    "产品": {"type": ["string", "null"]},
                    "联系人": {"type": ["string", "null"]},
                    "联系方式": {"type": ["string", "null"]},
                    "邮箱": {"type": ["string", "null"]},
                    "地址": {"type": ["string", "null"]},
                },
                "required": ["公司名称", "网站", "行业", "产品", "联系人", "联系方式", "邮箱", "地址"],
                "additionalProperties": False,
            },
        },
    }

    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            kwargs: Dict[str, object] = {
                "model": model,
                "input": prompt,
                "temperature": 0.2,
                "response_format": response_format,
            }
            raw_response = _create_response_with_compatibility(client, kwargs=kwargs)
            text = _strip_code_fence(_response_text(raw_response))
            data = json.loads(text)
            payload = CompanyPayload(**data)
            return payload
        except json.JSONDecodeError as exc:
            last_error = exc
            LOGGER.warning("Failed to decode JSON for %s on attempt %s/%s", company_name, attempt, max_retries)
        except (APIError, APIStatusError, APIConnectionError, RateLimitError) as exc:
            last_error = exc
            LOGGER.warning("OpenAI API error for %s on attempt %s/%s: %s", company_name, attempt, max_retries, exc)
        except Exception as exc:  # pragma: no cover - defensive fallback
            last_error = exc
            LOGGER.warning("Unexpected error while processing %s: %s", company_name, exc)
        if attempt < max_retries:
            time.sleep(retry_delay)
    raise RuntimeError(f"Failed to fetch info for {company_name}: {last_error}")


def enrich_companies(
    client: "OpenAI",
    company_names: Sequence[str],
    model: str,
    *,
    max_retries: int = 3,
    delay: float = 1.5,
) -> Dict[str, CompanyPayload]:
    """Enrich all provided companies and return a mapping keyed by name."""

    enriched: Dict[str, CompanyPayload] = {}
    for idx, name in enumerate(company_names, start=1):
        LOGGER.info("[%s/%s] 查询 %s", idx, len(company_names), name)
        enriched[name] = request_company_info(
            client,
            name,
            model,
            max_retries=max_retries,
            retry_delay=delay,
        )
        time.sleep(delay)
    return enriched


def write_enriched_data(
    workbook_path: str,
    data: Mapping[str, CompanyPayload],
    *,
    output_path: Optional[str] = None,
    start_row: int = 2,
) -> str:
    """Write the enriched data back to the workbook and return the saved path."""

    ensure_openpyxl_available()
    wb = load_workbook(workbook_path)
    ws = wb.active

    headers = [cell.value for cell in ws[1]]
    header_to_index = {str(header).strip(): idx + 1 for idx, header in enumerate(headers) if header is not None}

    for row_idx, row in enumerate(ws.iter_rows(min_row=start_row), start=start_row):
        name_cell = row[0]
        if name_cell.value is None:
            continue
        name = str(name_cell.value).strip()
        payload = data.get(name)
        if not payload:
            continue
        for header, value in payload.to_row().items():
            if header == "公司名称":
                continue
            column_idx = header_to_index.get(header)
            if column_idx is None:
                continue
            ws.cell(row=row_idx, column=column_idx, value=value)

    destination = output_path or workbook_path
    wb.save(destination)
    return destination


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    args = parse_args(argv)

    ensure_openpyxl_available()
    if OpenAI is None:
        raise RuntimeError("The openai package is required. Install it with `pip install openai`." )

    client = OpenAI()
    company_names = collect_company_names(args.workbook, start_row=args.start_row)
    if not company_names:
        LOGGER.info("No company names found – nothing to do.")
        return 0

    enriched = enrich_companies(
        client,
        company_names,
        args.model,
        max_retries=args.max_retries,
        delay=args.delay,
    )
    output_path = write_enriched_data(
        args.workbook,
        enriched,
        output_path=args.output,
        start_row=args.start_row,
    )
    LOGGER.info("Enriched workbook saved to %s", output_path)
    return 0


if __name__ == "__main__":  # pragma: no cover - script entry point
    sys.exit(main())
