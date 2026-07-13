"""LangGraph incident-response agent.

Sits ON TOP of the statistical drift agents - it never runs per-frame.
When a DriftAgent fires WARN/DRIFT, this graph activates:

    collect -> diagnose(LLM) --[conditional]--> apply_mitigation -> report
                              \\--------------> escalate --------/

Design principles:
  - Bounded autonomy: the LLM can only auto-apply mitigations from a
    pre-approved whitelist, and only above a confidence floor. Anything
    else escalates to human review.
  - Provider-swappable: Groq by default; a rule-based fallback keeps the
    pipeline functional with no API key (useful for offline demos).
"""
import datetime
import json
import os
from typing import Literal, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

# ------------------------------------------------------------ whitelist

MITIGATIONS: dict[str, str] = {
    "night": "switch fast path to night-tuned variant; conf 0.35 -> 0.45",
    "rain": "switch fast path to weather-robust variant; conf 0.35 -> 0.45",
    "glare": "enable exposure-compensation preprocessing; conf 0.35 -> 0.45",
    "sensor_degradation": "increase reliance on radar/lidar weighting; "
                          "alert maintenance",
}
CONFIDENCE_FLOOR = 0.7

Cause = Literal["night", "rain", "glare", "sensor_degradation", "unknown"]


class Diagnosis(BaseModel):
    cause: Cause = Field(description="most likely cause of the drift")
    confidence: float = Field(ge=0, le=1)
    reasoning: str = Field(description="2-3 sentence justification")


class IncidentState(TypedDict):
    agent_name: str
    scene: str
    scene_notes: str          # VLM scene description (stage 6); for now
                              # dataset metadata stands in - see README
    reports: list[dict]       # recent DriftReport rows that triggered this
    evidence: str
    diagnosis: dict
    action: str
    auto_applied: bool
    incident_report: dict


# ---------------------------------------------------------------- nodes

def collect_evidence(state: IncidentState) -> dict:
    rows = state["reports"]
    psis = [r["embedding_psi"] for r in rows]
    evidence = (
        f"Model under watch: {state['agent_name']}\n"
        f"Scene: {state['scene']}\n"
        f"Scene notes: {state['scene_notes']}\n"
        f"Frames in trigger window: {len(rows)}\n"
        f"Embedding PSI: min={min(psis):.2f} max={max(psis):.2f} "
        f"(calibrated normal ceiling was the WARN threshold)\n"
        f"Confidence PSI: {rows[-1]['confidence_psi']:.2f}\n"
        f"Detections/frame: {rows[-1]['dets_per_frame']:.1f}\n"
        f"States observed: {sorted(set(r['state'] for r in rows))}"
    )
    return {"evidence": evidence}


def diagnose(state: IncidentState) -> dict:
    llm = _get_llm()
    if llm is None:
        return {"diagnosis": _fallback_diagnosis(state).model_dump()}
    prompt = (
        "You are the incident-diagnosis component of an ADAS perception "
        "monitoring system. A statistical drift monitor has fired. Based "
        "on the evidence, classify the most likely cause.\n\n"
        f"Evidence:\n{state['evidence']}\n\n"
        f"Allowed causes: {list(MITIGATIONS) + ['unknown']}. If the "
        "evidence does not clearly support a specific cause, answer "
        "'unknown' with your best reasoning - do not guess confidently."
    )
    result: Diagnosis = llm.with_structured_output(Diagnosis).invoke(prompt)
    return {"diagnosis": result.model_dump()}


def route(state: IncidentState) -> str:
    d = state["diagnosis"]
    if d["cause"] in MITIGATIONS and d["confidence"] >= CONFIDENCE_FLOOR:
        return "apply_mitigation"
    return "escalate"


def apply_mitigation(state: IncidentState) -> dict:
    return {"action": MITIGATIONS[state["diagnosis"]["cause"]],
            "auto_applied": True}


def escalate(state: IncidentState) -> dict:
    return {"action": "no automatic action - human review required",
            "auto_applied": False}


def write_report(state: IncidentState) -> dict:
    report = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "agent": state["agent_name"],
        "scene": state["scene"],
        "diagnosis": state["diagnosis"],
        "action": state["action"],
        "auto_applied": state["auto_applied"],
        "evidence": state["evidence"],
    }
    return {"incident_report": report}


# ---------------------------------------------------------------- graph

def build_incident_graph():
    g = StateGraph(IncidentState)
    g.add_node("collect_evidence", collect_evidence)
    g.add_node("diagnose", diagnose)
    g.add_node("apply_mitigation", apply_mitigation)
    g.add_node("escalate", escalate)
    g.add_node("write_report", write_report)

    g.set_entry_point("collect_evidence")
    g.add_edge("collect_evidence", "diagnose")
    g.add_conditional_edges("diagnose", route,
                            {"apply_mitigation": "apply_mitigation",
                             "escalate": "escalate"})
    g.add_edge("apply_mitigation", "write_report")
    g.add_edge("escalate", "write_report")
    g.add_edge("write_report", END)
    return g.compile()


# ------------------------------------------------------------ providers

def _get_llm():
    """Groq if a key is present, else None (rule-based fallback)."""
    if os.environ.get("GROQ_API_KEY"):
        from langchain_groq import ChatGroq
        return ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    return None


def _fallback_diagnosis(state: IncidentState) -> Diagnosis:
    """Deterministic stub so the pipeline runs without any API key.
    Clearly weaker than the LLM path - keyword matching only."""
    notes = state["scene_notes"].lower()
    for cause in MITIGATIONS:
        if cause.split("_")[0] in notes:
            return Diagnosis(cause=cause, confidence=0.75,
                             reasoning="Rule-based fallback: keyword match "
                                       "in scene notes (no LLM key set).")
    return Diagnosis(cause="unknown", confidence=0.3,
                     reasoning="Rule-based fallback: no keyword match.")


def save_incident(report: dict, path: str = "incidents.json") -> None:
    incidents = []
    if os.path.exists(path):
        incidents = json.loads(open(path, encoding="utf-8").read())
    incidents.append(report)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(incidents, f, indent=2)
