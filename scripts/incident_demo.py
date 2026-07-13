"""Stage-4b demo: LangGraph incident response on a real drift event.

Reads drift_demo.csv (produced by stage 4), finds the first window where
the agent left OK, and runs the incident graph on it.

    python scripts/incident_demo.py

Note on scene_notes: in the final system (stage 6), the VLM reasoning
path generates the scene description from pixels. Until then, the
nuScenes scene metadata stands in - same information channel, different
producer. This is stated in the README.
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.incident_graph import build_incident_graph, save_incident
from ingestion import NuScenesSource


def main():
    rows = list(csv.DictReader(open("drift_demo.csv", encoding="utf-8")))
    for r in rows:
        r["embedding_psi"] = float(r["embedding_psi"])
        r["confidence_psi"] = float(r["confidence_psi"])
        r["dets_per_frame"] = float(r["dets_per_frame"])

    # first non-OK window: the trigger scene and everything after it there
    trigger = next((r for r in rows if r["state"] != "OK"), None)
    assert trigger, "no WARN/DRIFT rows in drift_demo.csv - rerun stage 4"
    window = [r for r in rows if r["scene"] == trigger["scene"]]
    print(f"Trigger: scene {trigger['scene']} "
          f"(first non-OK state: {trigger['state']})")

    src = NuScenesSource("data/nuscenes")
    scene_notes = next(s["description"] for s in src.nusc.scene
                       if s["name"] == trigger["scene"])

    graph = build_incident_graph()
    final = graph.invoke({
        "agent_name": "fast_path",
        "scene": trigger["scene"],
        "scene_notes": scene_notes,
        "reports": window,
    })

    report = final["incident_report"]
    print("\n=== Incident report ===")
    print(json.dumps(report, indent=2))
    save_incident(report)
    print("\nAppended -> incidents.json")


if __name__ == "__main__":
    main()
