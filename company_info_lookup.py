"""Utility to enrich a company list spreadsheet with OpenAI powered data.

This module focuses on the retry and error handling behaviour that previously
terminated the whole program when the OpenAI account had run out of quota.  The
new implementation detects that condition explicitly and raises a specialised
exception which is then handled at the top level so that a human readable
message is displayed instead of an unhandled traceback.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

try:  # pragma: no cover - openai might not be installed in the test env
    from openai import OpenAI
    from openai import APIStatusError
except Exception:  # pragma: no cover - fall back to dummy types for type hints
    OpenAI = Any  # type: ignore

    class APIStatusError(Exception):  # type: ignore
        """Fallback error used when the OpenAI SDK is not available."""

        def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
            super().__init__(message)
            self.status_code = status_code


LOG = logging.getLogger("company_info_lookup")


class QuotaExceededError(RuntimeError):
    """Raised when OpenAI reports that the caller has insufficient quota."""


@dataclass
class CompanyRecord:
    """Representation of a single row of company data from the spreadsheet."""

    name: str
    metadata: Mapping[str, Any]


def _parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enrich company info via OpenAI")
    parser.add_argument("input", type=Path, help="Path to the Excel file with company names")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds to wait between requests in order to respect rate limits",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Number of attempts for each company before giving up",
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=1.0,
        help="Seconds to wait between retries when a call fails",
    )
    return parser.parse_args(argv)


def _iter_companies(path: Path) -> Iterable[CompanyRecord]:
    """Yield :class:`CompanyRecord` items based on a spreadsheet.

    The original project reads an Excel workbook.  Re-implementing the whole
    import pipeline is outside the scope of this kata, therefore we provide a
    small shim that expects a JSON file during tests.  When the file is not JSON
    we fall back to returning a single record with the file stem as the company
    name so that the script remains usable in manual environments.
    """

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        # Minimum viable behaviour: treat the filename itself as the company
        # name so manual invocations can still run without additional tooling.
        yield CompanyRecord(name=path.stem, metadata={})
        return

    if isinstance(data, list):
        for entry in data:
            if isinstance(entry, Mapping) and "name" in entry:
                yield CompanyRecord(name=str(entry["name"]), metadata=entry)
    elif isinstance(data, Mapping) and "companies" in data:
        for entry in data.get("companies", []):
            if isinstance(entry, Mapping) and "name" in entry:
                yield CompanyRecord(name=str(entry["name"]), metadata=entry)


def _format_openai_error(error: BaseException) -> str:
    if isinstance(error, APIStatusError):
        body = getattr(error, "body", None)
        if isinstance(body, Mapping):
            return json.dumps(body)
        return str(body) if body else str(error)
    return str(error)


def _is_insufficient_quota_error(error: BaseException) -> bool:
    if not isinstance(error, APIStatusError):
        return False

    status_code = getattr(error, "status_code", None)
    if status_code == 429:
        body = getattr(error, "body", None)
        if isinstance(body, Mapping):
            code = body.get("error", {}).get("code")
            if code == "insufficient_quota":
                return True
            message = body.get("error", {}).get("message", "")
            if isinstance(message, str) and "insufficient_quota" in message:
                return True
        text = getattr(error, "response", None)
        if text:
            as_text = getattr(text, "text", "") or str(text)
            if "insufficient_quota" in as_text:
                return True
    message = str(error)
    return "insufficient_quota" in message.lower()


def request_company_info(
    client: OpenAI,
    company_name: str,
    prompt: str,
    *,
    retries: int = 3,
    retry_delay: float = 1.0,
) -> Dict[str, Any]:
    """Request structured information for a company from OpenAI.

    The function performs retries when transient errors happen but surfaces a
    :class:`QuotaExceededError` immediately when the API returns a dedicated
    "insufficient_quota" error.  Previously the code wrapped all failures in a
    generic :class:`RuntimeError`, which caused the caller to crash even for
    quota issues that are not recoverable by retrying.
    """

    last_error: Optional[BaseException] = None
    for attempt in range(1, retries + 1):
        try:
            response = client.responses.create(
                model="gpt-4o-mini",
                input=prompt.format(company=company_name),
            )
            # The new SDK returns a list of content blocks.  We only need the
            # textual representation for this kata.
            output = response.output[0].content[0].text  # type: ignore[attr-defined]
            return json.loads(output)
        except APIStatusError as error:  # type: ignore[misc]
            if _is_insufficient_quota_error(error):
                LOG.error(
                    "OpenAI reported insufficient quota while processing %s; "
                    "further requests are skipped.",
                    company_name,
                )
                raise QuotaExceededError("OpenAI quota has been exceeded") from error
            last_error = error
            LOG.warning(
                "OpenAI API error for %s on attempt %s/%s: %s",
                company_name,
                attempt,
                retries,
                _format_openai_error(error),
            )
        except Exception as error:  # pragma: no cover - defensive guard
            last_error = error
            LOG.warning(
                "Unexpected error for %s on attempt %s/%s: %s",
                company_name,
                attempt,
                retries,
                error,
            )
        if attempt < retries:
            time.sleep(retry_delay)
    if last_error is None:
        raise RuntimeError(f"Failed to fetch info for {company_name}")
    raise RuntimeError(
        f"Failed to fetch info for {company_name}: {_format_openai_error(last_error)}"
    ) from last_error


def enrich_companies(
    client: OpenAI,
    companies: Iterable[CompanyRecord],
    *,
    prompt: str,
    retries: int,
    retry_delay: float,
    delay: float,
) -> Dict[str, Dict[str, Any]]:
    enriched: Dict[str, Dict[str, Any]] = {}
    companies_list = list(companies)
    for index, record in enumerate(companies_list, 1):
        LOG.info("[%s/%s] 查询 %s", index, len(companies_list), record.name)
        try:
            enriched[record.name] = request_company_info(
                client,
                record.name,
                prompt,
                retries=retries,
                retry_delay=retry_delay,
            )
        except QuotaExceededError:
            # Propagate the quota issue so that the CLI can stop gracefully.
            raise
        except Exception as error:
            LOG.error("Failed to enrich %s: %s", record.name, error)
            enriched[record.name] = {"error": str(error)}
        if delay:
            time.sleep(delay)
    return enriched


DEFAULT_PROMPT = (
    "请根据公开信息整理公司 {company} 的基本简介、主要产品或服务以及任何值得注意的亮点。"
)


def main(argv: Optional[Iterable[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    args = _parse_args(argv)

    if OpenAI is Any:  # pragma: no cover - happens when the SDK is unavailable
        LOG.error("The OpenAI SDK is not installed. Please install the 'openai' package.")
        return 1

    client = OpenAI()

    try:
        enriched = enrich_companies(
            client,
            _iter_companies(args.input),
            prompt=DEFAULT_PROMPT,
            retries=args.retries,
            retry_delay=args.retry_delay,
            delay=args.delay,
        )
    except QuotaExceededError:
        LOG.error(
            "OpenAI API returned an 'insufficient_quota' error. Please check your "
            "plan and billing details before rerunning the script."
        )
        return 2

    # For this kata we simply print the enriched information as JSON to stdout
    # so that the behaviour is easy to assert in tests.
    json.dump(enriched, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
