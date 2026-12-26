# CampusVision

A local, single-camera demo for the iCloudEMS Smart Campus task. Use a fixed camera that shows the entrance and occupied area. The side of the line marked inside should cover the room. A doorway-only view cannot show people sitting out of sight.

## Windows setup

Extract the files into the folder containing your existing venv. Open PowerShell there. Skip the first command if venv already exists.

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m unittest -v
.\venv\Scripts\python.exe main.py --check
.\venv\Scripts\python.exe main.py
```

Use desktop Python 3.12 if starting fresh. The first launch downloads yolo26n-pose.pt, so run the check online before the demo. It prints up to five samples and releases the camera. Zero people can be a valid result. Test the actual window too. Q or Esc quits and R clears counts. Restart to change sources.

## Live demo

1. Keep the laptop still and step back until your hips, knees and ankles are visible. Start on the left. The orange line is the entrance and the right half is inside.
2. Walk across, pause, sit side-on, stand, then leave. Expect one entry, then one exit. Cross again while continuously visible to test ID reuse.
3. Test two people in opposite directions. Pause near the line to check for repeated events. Cover the lens briefly to check blur.
4. Try a new clip. This example places a horizontal line 40% down the frame and counts the bottom area as inside.

```powershell
.\venv\Scripts\python.exe main.py --source "D:\Videos\room.mp4" --inside bottom --line 0.40
```

Use --inside left or right for a vertical boundary and top or bottom for a horizontal one. The fraction is measured from the left or top. Place it where people can be seen on both sides. If the line cuts through seating, those outside are excluded.

## How it works

OpenCV reads a camera or plays a file against a clock. The loop targets 8 samples per second and skips late frames to limit lag. YOLO26 Nano Pose finds people and body joints in one pass. ByteTrack links detections across samples using temporary IDs. The orange dot marks the bottom centre of each box.

For each ID, a dictionary stores the side, posture and last observation time. A first sighting establishes the side without an entry. A crossing must pass 3.5% beyond the centre line to change an established side. Entered IDs go into a set. Exiting reduces presence while leaving the set unchanged. The count includes inside tracks seen within 0.8 seconds. A person out of view longer drops from presence without a confirmed exit.

NumPy calculates the knee angle from reliable hip, knee and ankle points. An average below 125 degrees suggests sitting. Otherwise the person is classed as standing or moving. Hidden legs produce Unknown. Walking with bent knees, crouching and front-facing seats can confuse this rule.

OpenCV compares smoothed grayscale samples for motion. A change above 22 intensity levels in more than 0.8% of pixels triggers motion. Low Laplacian variance flags blur. A bright, clear, empty frame triggers a possible lights-on warning. Daylight, camera shake, low texture and automatic exposure can cause false alarms. Blurry frames remain visible and counts may be unreliable.

## Why this stack

Python keeps the demo small. A pretrained nano pose model avoids a separate posture model and training. ByteTrack is included in Ultralytics and avoids a second appearance network. OpenCV handles input, image checks and display in one process. NumPy handles angles and pixel statistics. The lap package supports matching. No paid API, database or hosted server is needed. Review the Ultralytics AGPL-3.0 terms before redistribution or commercial deployment.

## Troubleshooting

- Camera unavailable? Close Teams or Zoom, allow desktop camera access in Windows and try --source 1.
- Lag? Use --size 320 --fps 5. Smaller inputs can miss distant people. For small people try --size 640.
- Too many blur warnings? Try --blur 35. Increase --light 145 to a higher value such as 180 to reduce brightness alerts.
- Missing IDs? Improve lighting, avoid overlap and check that both sides of the line are visible. For an unexplained count reset with R and inspect the ID labels.
- If imshow fails, use a desktop environment with opencv-python. Remove conflicting headless builds and reinstall the desktop package.

## Submission questions

### How would this scale to 500 cameras?

I would run capture and inference on campus edge machines, with one tracker per camera. I would send counts, alerts and health metrics to a central dashboard. Video decoding and inference would likely saturate first, so I would benchmark streams per machine and drop stale frames when queues grow.

### How would you handle a person briefly leaving view?

ByteTrack can reconnect short gaps and the app retains a missing track for 0.8 seconds. A set prevents repeated entries with the same ID from increasing the unique count. A new ID can still cause double-counting, so for longer gaps I would test appearance matching with a short retention window and measure ID switches.

### What would you do with a consistently blurry feed?

The demo flags individual frames and continues displaying estimates. In production I would track the fraction of blurry samples over time, mark sustained failures as unreliable and suspend automatic attendance updates. I would alert maintenance and resume after several clear samples.

## Interview explanation

“I built a local video pipeline that checks who is visible inside a room. YOLO detects people and body joints, and ByteTrack follows each person between frames. I compare each track's position with a doorway line to record entries and exits. I use knee angles for sitting and OpenCV for motion, blur and brightness. The main limitation is that IDs can change when someone disappears, so unique entries are estimates.”

## GitHub

Create an empty CampusVision repository. In the project folder run the commands below after replacing YOUR_USERNAME. Skip git remote add if origin already exists. Keep video files, weights and the virtual environment out of Git.

```powershell
git init
git add main.py analytics.py test_project.py requirements.txt README.md .gitignore
git commit -m "Build live room monitoring with pose tracking"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/CampusVision.git
git push -u origin main
```