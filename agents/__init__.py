"""Agent implementations for SAS vs. MAS replication."""

from agents.mas_attempts import make_mas_attempts_agent
from agents.mas_coordinator import make_mas_coord_agent
from agents.mas_one_context import make_mas_one_context_agent
from agents.s0_baseline import S0_SYSTEM_PROMPT, extract_final_answer, make_s0_agent
from agents.sas_v1_guardrails import make_sas_b2_agent
from agents.sas_v2_verify import extract_confidence, make_sas_b3_agent
from agents.sas_v3_continuation import make_sas_b4_agent
from agents.sas_v4_final import EvidenceNotebook, make_sas_final_agent

__all__ = [
    "EvidenceNotebook",
    "S0_SYSTEM_PROMPT",
    "extract_confidence",
    "extract_final_answer",
    "make_mas_attempts_agent",
    "make_mas_coord_agent",
    "make_mas_one_context_agent",
    "make_s0_agent",
    "make_sas_b2_agent",
    "make_sas_b3_agent",
    "make_sas_b4_agent",
    "make_sas_final_agent",
]
