"""Command line tool to enrich company list with industry and contact information using OpenAI."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd
from openai import OpenAI


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enrich an Excel list of companies with industry, product, and contact information via OpenAI"
    )
    parser.add_argument(
        "input",
        help="Path to the Excel file that contains the company list.",
    )
    parser.add_argument(
        "--company-column",
        default="公司名称",
        help="Name of the column that stores company names. Defaults to '公司名称'.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to save the enriched Excel file. Defaults to '<input>_enriched.xlsx'.",
    )
    parser.add_argument(
        "--model",
        default="gpt-4o-mini",
        help="OpenAI model to use for data enrichment.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=1.5,
        help="Seconds to wait between OpenAI API calls to avoid rate limits.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum number of retries when an API call fails.",
    )
    return parser.parse_args()


@dataclass
class CompanyInfo:
    公司名称: str
    行业: Optional[str]
    产品或服务: Optional[str]
    官网: Optional[str]
    联系人: Optional[str]
    联系方式: Optional[str]
    邮箱: Optional[str]
    地址: Optional[str]
    数据来源说明: Optional[str]


SYSTEM_PROMPT = (
    "你是一名企业信息调研助手。\n"
    "请根据提供的公司名称，在公开网络上检索可靠信息，总结以下字段：行业、主要产品或服务、官网、联系人、联系方式、邮箱、地址。\n"
    "如果某一项无法找到，请返回 null 并在数据来源说明里写明原因。"
)


JSON_SCHEMA: Dict[str, Any] = {
    "name": "company_information",
    "schema": {
        "type": "object",
        "properties": {
            "industry": {"type": ["string", "null"]},
            "products": {"type": ["string", "null"]},
            "website": {"type": ["string", "null"]},
            "contact_name": {"type": ["string", "null"]},
            "phone": {"type": ["string", "null"]},
            "email": {"type": ["string", "null"]},
            "address": {"type": ["string", "null"]},
            "source_note": {"type": ["string", "null"]},
        },
        "required": [
            "industry",
            "products",
            "website",
            "contact_name",
            "phone",
            "email",
            "address",
            "source_note",
        ],
        "additionalProperties": False,
    },
}


def load_companies(path: str, column: str) -> List[str]:
    df = pd.read_excel(path)
    if column not in df.columns:
        raise KeyError(
            f"Column '{column}' not found in Excel file. Available columns: {', '.join(df.columns)}"
        )
    series = df[column].dropna()
    return [str(name).strip() for name in series if str(name).strip()]


def create_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY environment variable is required.")
    return OpenAI(api_key=api_key)


def request_company_info(
    client: OpenAI, company_name: str, model: str, max_retries: int = 3
) -> Dict[str, Any]:
    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.responses.create(
                model=model,
                input=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"公司名称：{company_name}\n请用中文返回数据，并引用具体的数据来源网站或链接。",
                    },
                ],
                response_format={"type": "json_schema", "json_schema": JSON_SCHEMA},
            )
            return parse_response(response)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(min(2**attempt, 10))
    raise RuntimeError(f"Failed to fetch info for {company_name}: {last_error}")


def parse_response(response: Any) -> Dict[str, Any]:
    """Extract JSON payload from an OpenAI responses API result."""
    if hasattr(response, "output"):
        candidates: Iterable[Any] = response.output
    elif hasattr(response, "choices"):
        candidates = response.choices
    else:
        candidates = []

    for item in candidates:
        content_list = getattr(item, "content", None)
        if not content_list:
            continue
        for content in content_list:
            text = getattr(content, "text", None)
            if not text:
                continue
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                continue
    raise ValueError("Unable to parse JSON response from OpenAI API")


def enrich_companies(
    client: OpenAI,
    company_names: Iterable[str],
    model: str,
    sleep_seconds: float,
    max_retries: int,
) -> List[CompanyInfo]:
    results: List[CompanyInfo] = []
    for name in company_names:
        payload = request_company_info(client, name, model, max_retries=max_retries)
        info = CompanyInfo(
            公司名称=name,
            行业=payload.get("industry"),
            产品或服务=payload.get("products"),
            官网=payload.get("website"),
            联系人=payload.get("contact_name"),
            联系方式=payload.get("phone"),
            邮箱=payload.get("email"),
            地址=payload.get("address"),
            数据来源说明=payload.get("source_note"),
        )
        results.append(info)
        time.sleep(max(sleep_seconds, 0.0))
    return results


def save_results(path: str, records: List[CompanyInfo]) -> None:
    df = pd.DataFrame([asdict(record) for record in records])
    df.to_excel(path, index=False)


def main() -> None:
    args = parse_args()
    output_path = args.output or _default_output_path(args.input)
    client = create_client()
    companies = load_companies(args.input, args.company_column)
    enriched = enrich_companies(
        client,
        companies,
        model=args.model,
        sleep_seconds=args.sleep,
        max_retries=args.max_retries,
    )
    save_results(output_path, enriched)
    print(f"Saved enriched data to {output_path}")


def _default_output_path(input_path: str) -> str:
    base, ext = os.path.splitext(input_path)
    if not ext:
        ext = ".xlsx"
    return f"{base}_enriched{ext}"


if __name__ == "__main__":
    main()
