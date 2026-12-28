# charuco

## Overview

ChArUco boards, whose markers identify the corners when only a part is visible.

## Components

| Component | Description |
|---|---|
| [board.py](board.py) | `CharucoBoard`: size and markers of the board |
| [marker_dictionary.py](marker_dictionary.py) | `MarkerDictionary`: the ArUco dictionaries |
| [corner_detector.py](corner_detector.py) | `CharucoCornerDetector`: detection by OpenCV |
| [detection_settings.py](detection_settings.py) | `CharucoDetectionSettings`: options of the detection |
