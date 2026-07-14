# ADAS perception with drift monitoring agents

Perception models work fine until conditions change. Night, rain, a new
city, and they start missing things without any warning. This project is
a camera, lidar and radar pipeline that notices when its input has
changed, reports it, and reacts.

Live demo: (https://adas-perception-agents-dblghvnpztbgjvbq4dhbeh.streamlit.app/).

## What it does

The fast path is a YOLOv8n detector quantized to INT8 with static
calibration on real nuScenes frames. It runs at 70 fps on an RTX 2070
and about 20 fps on plain CPU.

Lidar points are projected through the full calibration chain onto the
camera image, so every detection gets a metric depth. The app shows
"truck, 10.1 m" instead of just "truck".

Each model is watched by a monitoring agent. The agent embeds every
frame with a frozen ResNet-18, compares the embedding statistics of a
rolling window against a reference using PSI (Population Stability Index), and also tracks the
detector's confidence distribution. It has three states. OK does
nothing. WARN raises the confidence threshold. DRIFT recommends a model
variant swap and flags the frames for a retraining queue.

When an agent fires, a LangGraph workflow collects the evidence, asks an
LLM to classify the likely cause, and either applies a mitigation from a
fixed whitelist or escalates to a human. The LLM cannot take any action
outside that whitelist. A real report from the night demo:

```json
{
  "scene": "scene-1077",
  "diagnosis": {
    "cause": "night",
    "confidence": 0.8,
    "reasoning": "The scene notes indicate it is night, and the embedding
      PSI values are above the normal ceiling..."
  },
  "action": "switch fast path to night-tuned variant; conf 0.35 -> 0.45",
  "auto_applied": true
}
```

There is a Streamlit app to try all of this on nuScenes scenes, on your
own dashcam video with live playback and live monitoring, or on your
webcam. There is also a small FastAPI service with the same detector and
drift analysis.

## Does the drift detection work?

The agent was fit on daytime nuScenes scenes and calibrated on separate
day scenes, which put WARN at 4.40 and DRIFT at 5.50. It was then run on
data it had never used:

| stream            | PSI        | agent state |
|-------------------|------------|-------------|
| day (control)     | 3.8 to 4.1 | OK          |
| night scene 1094  | 5.0        | WARN        |
| night scene 1077  | 5.8        | DRIFT       |
| night scene 1100  | 6.9        | DRIFT       |

The control stayed clean, all three night scenes were caught, and the
severity grading matches how dark the scenes actually are. The full per
frame log is in drift_demo.csv, the calibrated thresholds in
drift_thresholds.json and the reports in incidents.json.

The thresholds are learned from held out normal data, not taken from the
usual PSI tables. The textbook values fired on everything. That failure
and the fix are both in the commit history, and the lesson is worth
stating: calibrate thresholds by replaying the exact production scoring
on data the monitor should consider normal.

A second lesson: drift is a reason to investigate, not to retrain.
Something transient like a tunnel gets a temporary mitigation. Something
recurring like night gets its own model variant. Only persistent drift
with a measured accuracy impact and enough collected data justifies a
retrain.

## The quantization problem

Quantizing the whole model to INT8 produced zero detections. The YOLOv8
detection head does precision sensitive box decoding and does not
survive 8 bit. Quantizing only the convolutional backbone, which holds
about 90 percent of the compute, and keeping the head in FP32 restored
full accuracy with a 1.3x CPU speedup and a 3x smaller file.

## Run it

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# download nuScenes v1.0-mini (free) into data/nuscenes/
python scripts/visualize_frame.py
python scripts/drift_demo.py
streamlit run app/streamlit_app.py
```

Without the dataset the app still runs from the bundled demo_assets
folder.

## Limitations and next steps

The incident LLM currently reads scene notes from dataset metadata. The
next stage is a compact VLM that writes them from pixels.

User footage has no lidar, so it is detection only. Monocular depth
estimation is planned to close that gap.

The ingestion layer is pluggable through a single FrameBundle interface.
A live sensor adapter for lidar or ToF over a network is a documented
extension point. I have not tested one, since I do not have the
hardware, and I would rather say that than pretend.

This is a perception and MLOps project, not a safety system. Frame level
safety in a real car belongs to redundant certified stacks. This kind of
monitoring works on the scale of minutes and fleets.

Built with nuScenes mini, ultralytics, ONNX Runtime, hand rolled PSI
monitoring, LangGraph with Groq, Streamlit and FastAPI.
