# Retro DCGAN (STL-10) 🎨

A pure PyTorch implementation of a **Deep Convolutional Generative Adversarial Network (DCGAN)** trained from scratch on the **STL-10 (`96×96`)** dataset.

Instead of chasing modern photorealism, this project embraces the nostalgic, surreal *"fever-dream"* aesthetic of early 2014–2015 neural networks—complete with dreamy object hybrids and classic `ConvTranspose2d` checkerboard artifacts.

---

## ✨ Sample Generations

![Generated Sample 1](assets/img.png)
![Generated Sample 2](assets/img1.png)
![Generated Sample 3](assets/img2.png)
![Generated Sample 4](assets/img_3.png)
![Generated Sample 5](assets/img_4.png)
![Generated Sample 6](assets/img_5.png)
![Generated Sample 7](assets/img3.png)


---

## 🧠 Architecture & Key Details

* **Input Latent Vector (`z`):** 100-dimensional standard normal noise `torch.randn(batch_size, 100)`
* **Generator:** `Linear(100 → 256×6×6)` → `Unflatten` → 4× `ConvTranspose2d` (`kernel=4, stride=2, padding=1`) with `BatchNorm2d` and `ReLU` → `Tanh` (`3×96×96` output)
* **Discriminator:** 4× `Conv2d` (`kernel=4, stride=2, padding=1`) with `LeakyReLU(0.2)` and `BatchNorm2d` (omitted on the first layer to preserve color/contrast scale) → `Flatten` → `Linear` → `Sigmoid`
* **Training Setup:**
  * **Dataset:** STL-10 (`96×96` RGB images, normalized to `[-1, 1]`)
  * **Optimizer:** Adam (`lr=0.0002`, `betas=(0.5, 0.999)`)
  * **Loss Function:** Binary Cross-Entropy (`nn.BCELoss`)
  * **Hardware:** Trained for 20 epochs on an NVIDIA GeForce GTX 1080

---

## 🚀 Quick Start

### 1. Clone the repository & install dependencies
```bash
git clone https://github.com/damn-user/fever-dream-dcgan.git
cd fever-dream-dcgan
pip install -r requirements.txt
```

### 2. Generate new images using pretrained weights
Make sure `gen_w.pth` is in the project root directory, then run:
```bash
python generate.py
```
This will load the pretrained generator in `.eval()` mode and save newly synthesized `96×96` images.

### 3. Train from scratch (Optional)
1. Download the **STL-10** image dataset and extract it into an `archive/` folder (structured for `torchvision.datasets.ImageFolder`).
2. Run the training script:
```bash
python learn.py
```

---

## 📁 Project Structure

```text
fever-dream-dcgan/
├── learn.py           # DCGAN training loop (Generator + Discriminator)
├── generate.py        # Inference script to generate images from saved weights
├── gen_w.pth           # Pretrained Generator weights (~6 MB)
├── requirements.txt   # PyTorch + CUDA dependencies
└── assets/            # Sample generated images for README
```

---

## 🛠️ Tech Stack
* **Python 3**
* **PyTorch & Torchvision**
