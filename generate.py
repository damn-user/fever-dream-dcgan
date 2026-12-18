import torch
import torch.nn as nn
import torchvision.transforms.functional as F

class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        self.G = nn.Sequential(
            nn.Linear(in_features=100, out_features=256*6*6),
            nn.ReLU(),
            nn.Unflatten(dim=1, unflattened_size=(256, 6, 6)),

            nn.ConvTranspose2d(in_channels=256, out_channels=128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.ConvTranspose2d(in_channels=32, out_channels=3, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.G(x)

gen = Generator()
gen.load_state_dict(torch.load("gen_w.pth"))
gen.eval()

noise = torch.randn(100).unsqueeze(0)

with torch.no_grad():
    prediction = gen(noise)
    prediction = (prediction + 1) / 2
    prediction = prediction.squeeze(0)

image = F.to_pil_image(prediction)
image.save("img.png")
image.show()
