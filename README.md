# MNIST Digit Classification

**[Try the live classifier](https://techyynihal.github.io/MNIST-Digit-Classification/)** · [Mobile view](docs/mobile.png) · [Test metrics](metrics.json)

Draw a single digit with a finger or mouse and select **Classify digit**. You can also upload a PNG, JPEG or WebP image up to 5 MB, or click a sample to see how the model scores all ten digits. Images stay in the browser.

![The classifier recognizing a handwritten seven](docs/desktop.png)

## Results

The convolutional neural network classified **9,846 of 10,000** held-out MNIST images correctly. It made 154 errors. Its most frequent mix-up was reading a 2 as a 7, which happened 11 times.

| Measure | Result |
|---|---:|
| Test accuracy | 98.46% |
| Macro F1 | 0.9845 |
| Best validation accuracy | 98.16% at epoch 4 |
| Trainable parameters | 5,258 |

[metrics.json](metrics.json) contains every validation score and the confusion matrix. Rows represent the true digit, columns the prediction. The test score applies to MNIST. Handwriting on a phone, unusual strokes, multiple digits and cluttered photographs can produce confident mistakes.

## Run the project

The model weights are included. Open `index.html` in a browser to use the demo offline. For Python, start in a terminal with Python 3.12 installed.

```sh
git clone https://github.com/Techyynihal/MNIST-Digit-Classification.git
cd MNIST-Digit-Classification
python -m venv .venv
```

Activate with `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` on macOS or Linux.

```sh
python -m pip install -r requirements.txt
python predict.py seven.png
python -m unittest -v
```

The included example returned `Digit 7 | confidence 99.98%`. Replace `seven.png` with your own image. For best results, use one thick digit on a plain background. The app detects light or dark ink, crops it, scales the longer side to about 20 pixels and centers the ink on a 28 × 28 canvas. Original MNIST samples are already prepared and skip this step.

## Training and evaluation

Run `python train.py` to reproduce training on CPU. The first run downloads [MNIST in NPZ format](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz). If needed, place the original file at `data/mnist.npz`. Training overwrites the bundled model, reference predictions and metrics. Small differences are possible across PyTorch versions and hardware.

1. **Check the data.** [dataset.py](dataset.py) verifies the archive checksum, dimensions, pixel type and digit labels. It preserves the official training and test partitions.
2. **Split and normalize.** [train.py](train.py) reserves 5,000 stratified validation images from the 60,000 training examples using seed 42. The remaining 55,000 train the network. Pixel intensities are divided by 255.
3. **Extract features.** [model.py](model.py) applies two 3 × 3 convolution layers with 8 and 16 filters. Each uses ReLU and 2 × 2 max pooling. The resulting 16 × 5 × 5 features feed a dropout layer and ten output logits.
4. **Optimize.** Adam minimizes cross-entropy over five epochs with batches of 256. The learning rate falls from 0.005 to 0.0015 at epoch four. The best validation checkpoint is evaluated on the untouched test set using scikit-learn.
5. **Publish.** The exported weights and one example per class are stored in `models.js`. [engine.js](engine.js) runs the same layers and softmax locally. [predict.py](predict.py) loads the weights into PyTorch for command-line inference.

## Verification

Five Python tests cover saved outputs, empty input, light and dark backgrounds, normalization and evaluation counts. The browser test checks all ten sample predictions, a hand-drawn seven, file uploads, corrupt images, reset and mobile layout. Across the ten reference images, the maximum difference in class probabilities between JavaScript and PyTorch was below 0.000001.

To rerun the browser test and regenerate both screenshots:

```sh
python -m pip install playwright
python -m playwright install chromium
python browser_test.py
```

## References

- [MNIST dataset description and attribution](https://keras.io/api/datasets/mnist/) — Yann LeCun, Corinna Cortes and Christopher J. C. Burges
- [PyTorch neural network layers](https://docs.pytorch.org/docs/stable/nn.html)
- [Scikit-learn classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)
