import os
from llama_cloud import LlamaCloud, AsyncLlamaCloud

import time
import requests

url = 'https://raw.githubusercontent.com/run-llama/llama_cloud_services/refs/heads/main/examples/extract/data/sec_filings/nvda_10k.pdf'

LLAMA_CLOUD_API_KEY = "llx-AgyUpNPRC4XYGEuL5IXSnwoPhvadYoKIbFFkHjjRQsN43ZtM"
# Could use async or sync clients, this page will use the sync client
client = LlamaCloud(api_key=LLAMA_CLOUD_API_KEY)

from pydantic import BaseModel, Field
from enum import Enum

class FilingType(str, Enum):
    ten_k = '10 K'
    ten_q = '10-Q'
    ten_ka = '10-K/A'
    ten_qa = '10-Q/A'

class FinancialReport(BaseModel):
    company_name: str = Field(description="The name of the company")
    description: str = Field(description="Short description of the filing and what it contains")
    filing_type: FilingType = Field(description="Type of SEC filing")
    filing_date: str = Field(description="Date when filing was submitted to SEC")
    fiscal_year: int = Field(description="Fiscal year")
    unit: str = Field(description="Unit of financial figures (thousands, millions, etc.)")
    revenue: int = Field(description="Total revenue for period")


response = requests.get(url)
response.raise_for_status()
with open('nvda_10k.pdf', 'wb') as f:
    f.write(response.content)

file_obj = client.files.create(
  file="nvda_10k.pdf",
  purpose="extract",
)
file_id = file_obj.id

job = client.extract.create(
    file_input=file_id,
    configuration={
        "data_schema": FinancialReport.model_json_schema(),
        "tier": "agentic",
        "cite_sources": True,
    },
)

# Poll for completion
while job.status not in ("COMPLETED", "FAILED", "CANCELLED"):
    time.sleep(2)
    job = client.extract.get(job.id)

print(job.extract_result)

# Fetch metadata, which is not returned by default
detailed = client.extract.get(job.id, expand=["extract_metadata"])
print(detailed.extract_metadata)
