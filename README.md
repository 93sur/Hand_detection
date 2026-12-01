# Real-Time Hand Detection with Python and OpenCV

## Project Overview

This project implements real-time hand detection and landmark tracking using Python, OpenCV, and MediaPipe.

The application captures video from a webcam, detects up to two hands, and visualizes 21 landmarks for each detected hand by drawing points and connecting lines.

## Technologies Used

- Python
- OpenCV
- MediaPipe
- NumPy

## Features

- Real-time webcam video capture
- Hand detection using MediaPipe
- Tracking of 21 hand landmarks
- Visualization of hand connections
- Support for detecting up to two hands

## Installation

1. Clone this repository:

```bash
git clone https://github.com/93sur/opencv-hand-detection.git
cd opencv-hand-detection
```

2. Create a virtual environment:

```bash
python -m venv venv
```

3. Activate the environment on Windows:

```bash
venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run the application:

```bash
python less1.py
```

Make sure your webcam is connected.

Press `q` to close the application.

## Author

GitHub: https://github.com/93sur