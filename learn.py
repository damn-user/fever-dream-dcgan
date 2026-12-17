import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import torchvision.transforms.functional as F
from PIL import Image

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


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()

        self.D = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),

            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),

            nn.Flatten(),

            nn.Linear(in_features=256*6*6, out_features=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.D(x)

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"run on: {device}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    dataset = datasets.ImageFolder(root="archive", transform=transform)

    dataLoad = DataLoader(
        dataset,
        batch_size=128,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    gen = Generator().to(device)
    dis = Discriminator().to(device)

    gen_opt = optim.Adam(gen.parameters(), lr=0.0002, betas=(0.5, 0.999))
    dis_opt = optim.Adam(dis.parameters(), lr=0.0002, betas=(0.5, 0.999))

    Tloss = nn.BCELoss()

    ech = 20

    for ep in range(ech):
        for image, _ in dataLoad:
            image = image.to(device)

            dis_opt.zero_grad()

            Dpred = dis(image)
            Dloss_r = Tloss(Dpred, torch.ones_like(Dpred))

            noise = torch.randn(128, 100, device=device)

            Gpred = gen(noise)

            Dpred = dis(Gpred.detach())
            Dloss_f = Tloss(Dpred, torch.zeros_like(Dpred))
            Dloss = (Dloss_f + Dloss_r) / 2

            Dloss.backward()
            dis_opt.step()

            gen_opt.zero_grad()
            Gpred = gen(noise)
            Dpred = dis(Gpred)
            Gloss = Tloss(Dpred, torch.ones_like(Dpred))
            Gloss.backward()
            gen_opt.step()

        print(f"ech: {ep + 1}")

    gen.eval()

    noise = torch.randn(100, device=device).unsqueeze(0)

    with torch.no_grad():
        prediction = gen(noise)
        prediction = (prediction + 1) / 2
        prediction = prediction.squeeze(0).cpu()

    image = F.to_pil_image(prediction)
    image.save("test.png")
    image.show()

    torch.save(gen.state_dict(), "gen.pth")