# Small Vehicle Detection and Tracking

## Overview
This project detects and tracks small vehicles (mainly motorcycles and
cars far from the camera) in a 720p, 10 FPS traffic video, using a custom
tracker written from scratch.

## Approach
1. Detection: YOLOv8n (pretrained). The frame. The frame
   is split into tiles so small, distant vehicles are detected better.
2. Tracking (tracker.py): a constant-velocity Kalman filter predicts each
   vehicle's position, and the Hungarian algorithm matches predictions to
   detections. Matching uses distance (measured in vehicle sizes) and
   box-size change.
3. Two-stage matching: high-confidence detections are matched first.
   Low-confidence detections are then used only to keep existing tracks
   alive. New tracks start only from high-confidence detections.
4. Track rules: a track is confirmed after 3 hits and removed after 8
   missed frames.
5. Moving vehicles only: a vehicle is shown only after it moves more than
   max(30 px, 1.5 x its own size) from where it first appeared. Stopped
   vehicles are not output.

## Results
- Video: 450 frames, 720p, 10 FPS (about 45 seconds)
- Unique moving track IDs: 44
- Track quality: 0 tracks shorter than 5 frames; average track length
  95.1 frames
- GPU: Tesla T4
- Speed: 15.2 FPS for the whole pipeline (faster than the 10 FPS input)
- Detector (tiled): 46 ms/frame; tracker: 2.4 ms/frame

## Output files
- output.mp4: video with boxes and track IDs
- tracks.csv: frame, id, x1, y1, x2, y2
- tracker.py: the tracker
- screenshot1.png, screenshot2.png, screenshot3.png: example frames

## Limitations
- Some small or far-away vehicles are missed by the detector.
- Vehicles stopped in traffic are not output, by design.
- The tracker uses only position and size, not appearance, so it can
  confuse vehicles that cross paths.

## Possible improvements
- Add appearance features to re-identify vehicles after occlusion.
- Use a stronger or fine-tuned detector for small vehicles.
- Tune the thresholds (confidence, matching gate, max_age) for this scene.