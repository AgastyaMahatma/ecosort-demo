# EcoSort web demo

A static website that classifies waste photos with the v3 (seed 42) models from the Comparative CNN Research project. You pick one of the 8 models, take a photo, and the page shows the predicted class with the probabilities for the 4 final groups and the 8 subclasses.

GitHub Pages can only serve static files, and a browser cannot read `.pth` files. So the models are converted once to ONNX and run in the browser with onnxruntime-web. Nothing is uploaded; the photo stays on the device.

## Set it up

1. **Convert the weights.** On a computer with Python:

   ```
   pip install torch torchvision timm onnx onnxruntime
   python convert_to_onnx.py --pth-dir models
   ```

   The script finds files named `<model>_s42_EcoSort_<accuracy>.pth`, writes `models/<model>.onnx`, and compares each ONNX output with the PyTorch output. A model with no matching `.pth` is skipped and shows as "not exported yet" on the page.

2. **Upload to GitHub.** Push this whole folder, including `models/`, to a repository. Each ONNX file is a few to about 20 MB, well under GitHub's 100 MB file limit.

3. **Turn on Pages.** Repository Settings, Pages, "Deploy from a branch", branch `main`, folder `/ (root)`. After a minute the site is at `https://<user>.github.io/<repo>/`.

## Try it on your own computer first

```
python -m http.server 8000
```

Open `http://localhost:8000`. The camera works on `localhost` and on any HTTPS site, so it works on GitHub Pages. It will not work if you open `index.html` straight from disk.

## Taking the photo on another device

Press "Use another device" on the page. A QR code appears; scanning it opens the same site on the phone in camera mode. The phone takes the photo, sends it to the computer page, and the computer runs the selected model. The phone also shows the result.

- The photo travels directly between the two devices (WebRTC). Only the connection setup goes through PeerJS's free public server, which sees connection IDs but not the photo.
- Both devices need internet. On some strict networks (some school or office Wi-Fi, some mobile carriers) a direct connection is blocked; if the phone says it could not connect, try both devices on the same Wi-Fi or use a phone hotspot.
- The computer page must stay open while the phone sends.
- The page loads PeerJS and a QR library from the jsDelivr CDN, like onnxruntime-web.

## Notes

- Input is 160 x 160, ImageNet mean and std, the whole image squashed to a square, the same as v3 training. The browser resizes with canvas smoothing, which differs slightly from the Pillow resize used in training, so a probability can move by a point or two compared with the notebook.
- The "final class" is the sum of the subclass probabilities in each group: Kaca, Logam, Berbahaya and Medical make up B3, and Kardus and Kertas make up Kertas.
- The page warns when the top group is below 60%. That number is a display default, not the B3 operating point chosen in the notebook. If you use this for B3 decisions, apply your validated threshold in `app.js`.
- The script loads onnxruntime-web from the jsDelivr CDN. To work offline, download that package and change the two URLs in `index.html` and `app.js`.
- To use a different seed or resolution, change `--seed` in the converter and `IMG_SIZE` in `app.js` and in the converter.
