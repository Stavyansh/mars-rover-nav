# Lesson 11: real Mars photos

Files: `scripts/ai4mars_fetch.py`, `training/ai4mars_data.py`, `training/real.py`, `scripts/plot_real.py`

Up to now the terrain network had only seen pictures from our own simulator. It scored 0.92 there, but
that number says nothing about Mars. This stage tests it on real Curiosity photos.

Data: **AI4Mars** by Swan, Ono, Atha et al. (NASA JPL), CC-BY-4.0,
https://doi.org/10.5281/zenodo.15995036. It has Curiosity navigation-camera (NAVCAM) photos. Volunteers
labelled the training photos and rover planners labelled the test photos. Their classes are soil, bedrock, sand and big rock, which are
almost the same as ours.

![Real photos, expert labels, and the two networks](../img/real.png)

## Step by step

1. **Fetch only what is needed** (`ai4mars_fetch.py`). The zip is 16 GB, but we only need the
   Curiosity NAVCAM part, which is about 6 GB.
   - A zip keeps its table of contents at the end, so we read that first.
   - Then we ask the server for just those bytes, using HTTP range requests.
   - Files that sit next to each other in the zip are fetched in one request, because Zenodo limits how many requests you can make.
2. **Make arrays** (`ai4mars_data.py`).
   - Photos are shrunk to 256 × 256 and stay grey. The network takes 3 channels, so the grey is copied into all three.
   - Labels are renumbered into our class order.
   - The rover's own body and ground more than 30 m away are ignored, as the dataset's authors do.
3. **A fair split.** Photos taken minutes apart show the same rocks. A random split would mark the
   network on places it has already seen. So the photos are sorted by the spacecraft's clock, and every 10th block of
   100 photos becomes validation.
4. **A test set touched once.** There are three expert test sets, called min1, min2 and min3: 1, 2 or 3 experts had to agree on each pixel. Each has 322 photos.
   Settings were chosen on validation only, and each final model is scored once on the test sets.
5. **Score** with IoU per class (intersection over union), then the mean over the 4 classes. If the simulation
   network says "sky", that counts as a miss.

## Results (`data/real_results.txt`)

| Network | val | test min1 | min2 | min3 |
|---|---|---|---|---|
| Simulation-trained, unchanged | 0.24 | 0.22 | 0.23 | 0.23 |
| Trained on all 14,464 real photos | 0.76 | 0.64 | 0.69 | 0.75 |
| Same, starting from simulation weights | 0.76 | 0.64 | 0.69 | 0.74 |
| 10 % of the real photos (1,446) | 0.69 | 0.63 | 0.68 | 0.75 |
| Same, starting from simulation weights | 0.70 | 0.62 | 0.67 | 0.74 |
| 1 % (144), mean of 3 random subsets | 0.53 | 0.48 | 0.52 | 0.56 |
| Same, starting from simulation weights | 0.58 | 0.52 | 0.56 | 0.62 |

- **What happens to the simulation network on real photos (the domain gap):** it scores 0.92 on simulated pictures but 0.22 on real ones. Per class on min1:
  soil 0.43, bedrock 0.38, sand 0.07 and rock 0.00. Real sand and rock look nothing like ours: rocks in our simulator
  are smooth ellipsoids, and the real camera is grey while ours is colour.
- **With real labels:** soil is 0.89, sand 0.82 and bedrock 0.78 (min1, all photos), but **rock is only 0.08**.
  Rocks are small and rare in the test set: 51 photos have any, and min3 has only 5. Rock scores therefore jump around from
  one run to the next.
- **Does simulation help?** Only when real labels are scarce. With 1 % of the photos, starting from the
  simulation weights was better on every one of 3 subsets: on min1, 0.52 (0.51 to 0.53) against
  0.48 (0.44 to 0.51). It also varied less. With 10 % or 100 % of the photos there was no difference.
- 10 % of the labels gets close to 100 %: 0.63 against 0.64 on min1.

## Limits

- One seed for each of the 10 % and 100 % runs, and three for 1 %. That is too few to give a precise size for the benefit.
- I did not compare with the AI4Mars paper's own numbers: I couldn't download the paper here.
  The image size and the treatment of rock differ from theirs, so the numbers are not directly comparable anyway.
- The rover in the simulator still uses the simulation network. The real-photo network is not wired in,
  because our simulated camera does not look like NAVCAM.
- 256 × 256 loses small rocks; a bigger image size was not tried.

## Try it

    python3 scripts/ai4mars_fetch.py msl/ncam/ --workers 6    # about 6 GB
    python3 training/ai4mars_data.py
    .venv/bin/python training/real.py zeroshot --test
    scripts/real_grid.sh; scripts/real_seeds.sh                # hours on one GPU
    .venv/bin/python scripts/plot_real.py
    .venv/bin/python scripts/show_real.py --live              # watch it label photo after photo
