# Small Vehicle Detection & Tracking

Detects and tracks small moving two-wheelers in 720p, 10 FPS traffic video.
Pipeline: YOLO11s (tiled) + a custom Kalman / Hungarian tracker written from scratch.

![frame 1](screenshot1.png)
![frame 2](screenshot2.png)
![frame 3](screenshot3.png)

## Setup and run
1. Open `pipeline.ipynb` in Google Colab (Runtime > Change runtime type > T4 GPU).
2. Install: `pip install -r requirements.txt`
3. Put `clip.mp4` in the working folder and run all cells.
Outputs: `output.mp4` (boxes + track IDs), `tracks.csv` (frame, id, box).
The tracker is in `tracker.py` (numpy + scipy only).

## Data
- Source: Pexels, "Highway Overpass Traffic Bike..." by pipop kunachon (@daddysky), https://www.pexels.com/@daddysky/
- Converted with ffmpeg to 1280x720, 10 FPS, 45 s (450 frames), no audio.
- Busy junction, fixed high camera. Many bikes ride close together and cross paths.

## Assumptions
- "Small": a box under about 40x40 px.
- "Moving": a track counts only after its centre travels more than
  max(30 px, 1.5 x its own body size) from where it started. Parked bikes
  therefore never get an ID. This assumes a static camera.

## Detection
- Detector: YOLO11s pretrained on COCO (classes: motorcycle, bicycle).
  Chosen because it is fast, accurate enough, needs no training, and runs on one consumer GPU.
- Small-object problem: each frame is cut into overlapping 720x720 tiles
  (15% overlap), run at imgsz=800 in one batch, boxes shifted back to full-frame
  coordinates and merged with NMS. Confidence threshold is low (0.15) because
  small bikes score low; the tracker filters the noise.
- Measured on one test frame: full-frame detection found 5 motorcycles; see
  the tiled count in the notebook.the tiled version found more bikes on the same frame, including smaller ones.

## Tracker (written from scratch)
- Motion model: constant-velocity Kalman filter on the box centre (x, y, vx, vy);
  width and height smoothed separately.
- Association: at 10 FPS a small bike can move more than its own width between
  frames, so IoU would fail. Cost = distance between predicted centre and
  detection divided by the track's body size, plus a size-change term.
  A gate rejects matches farther than 4 body sizes (the gate widens after misses).
  Solved with the Hungarian algorithm (scipy).
- Two-stage matching: confident detections (>= 0.30) are matched first; leftover
  confirmed tracks are then matched to low-confidence detections to survive weak detections.
- Birth: a track is confirmed after 3 hits. Only confident detections can start a track.
- Death: confirmed tracks are deleted after 8 missed frames; unconfirmed after 2.
- Output: only confirmed AND moving tracks are drawn.

## Results and throughput
- Hardware: Google Colab, Tesla T4 GPU.
- Throughput: 22.3 FPS (detector + tracker), 450 frames.
- Detector (tiled): 41 ms/frame. Tracker: 2.2 ms/frame.
- Output: 44 unique moving track IDs, 4,183 boxes over 450 frames.
- No ground truth was available, so there is no MOTA/IDF1 score. Quality was
  judged by watching the output video.

## Where it fails
1. ID switches: when bikes cross paths or ride side by side at a junction, a track can swap or restart with a new ID, because only distance and     box size are used, not appearance.
2. Merged or missed detections: bikes riding very close together can be detected
   as one box, and the smallest bikes are missed or flicker.
3. Static-camera assumption: the "moving" rule uses pixel displacement, so a
   shaking or moving camera would make parked bikes count as moving.
4. Tiling gives the detector 3 tiles per frame, which costs speed.

## What I would fix first with another week
- Fine-tune the detector on a small labelled set of overhead two-wheelers.
- Add appearance features (a small re-ID embedding) to reduce ID switches in crossings.
- Compute proper metrics (IDF1, ID switches) on a hand-labelled 15 s segment.
