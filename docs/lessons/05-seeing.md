# Lesson 5: teaching the rover to see

Files: `scripts/collect_images.py` (makes the data), `training/model.py` (the network),
`training/train.py` (training and scoring), `src/mars_perception/mars_perception/segmenter.py`
(runs it on the rover).

![What the network sees](../img/segmentation.png)

## 1. The task
**Semantic segmentation**: give every pixel a class. Ours are soil, sand, bedrock, rock, sky.

## 2. Free labels
Labelling images by hand takes ages. We built the planet, so the computer can do it: the depth image tells
us where each pixel lies in 3D, and the true map tells us what is there. 56 random worlds x
20 cameras = 1120 labelled images with no hand labelling.

## 3. Making it hard on purpose
At first every terrain had its own flat colour. A network would have learned "orange = sand"
and nothing else. So every world gets random mineral colours, dust tint, sun direction and
brightness, and each material has a pattern: pebbles, wind streaks, cracks. This is
**domain randomisation**: if colour is unreliable, the network must learn pattern and shape.

## 4. The network: a small U-Net (0.92 million numbers to learn)
- Going down it shrinks the image and learns *what* is there.
- Going up it enlarges again and recovers *where*.
- **Skip connections** carry fine detail straight across.

Training repeats: guess, measure how wrong (the **loss**), nudge every number to be less
wrong. 40 passes over 800 images took 3 minutes on the RTX 4050. Rocks are 0.8% of pixels,
so mistakes on rare classes count for more; otherwise "there are no rocks" scores 99%.

## 5. Honest scoring
Worlds are split, not images: 40 to train, 6 to choose the best version, 10 only for the
final score. **IoU** = overlap / combined area; 1 is perfect.

| Test worlds (simulated) | soil | sand | bedrock | rock | sky | mean |
|---|---|---|---|---|---|---|
| Network | 0.97 | 0.97 | 0.95 | 0.71 | 1.00 | 0.92 |
| Nearest-colour rule | 0.25 | 0.38 | 0.26 | 0.03 | 0.84 | 0.35 |

Rock is lowest because many rocks are a few pixels wide, where one wrong edge pixel costs a
lot. Within 12 m it is 0.77.

**What this does not show:** the test worlds have new shapes and colours but come from the
same generator. It says nothing about real Mars photos.

## 6. On the rover
The trained network is exported to one file, `terrain.onnx`, and run with OpenCV. It gives the
same answer as PyTorch on every pixel checked and takes 22 ms per image on the CPU, so the rover needs neither
PyTorch nor a GPU.

## 7. Two bugs
- About one world in ten gave no images. I first took it for flaky startup and added retries, but
  the *same* worlds failed every time: their sun was brighter than 1.0 and Gazebo refuses
  such a file. Repeatable failures have causes; retrying hides them.
- PyTorch's install brought a NumPy that the system OpenCV cannot use. The project's
  `.venv` now pins NumPy 1.26.4.

## Run it again

    uv venv --python /usr/bin/python3 --system-site-packages .venv
    uv pip install --python .venv/bin/python torch onnx numpy==1.26.4
    python3 scripts/collect_images.py data/train 1000 40     # also data/val 2050 6, data/test 3060 10
    .venv/bin/python training/train.py
