import torch

class Encoder(torch.nn.Module):
    def __init__(self):
        super(Encoder, self).__init__()
        self.encoder = torch.nn.Sequential(
                        torch.nn.Conv2d(1, 32, 3, 1, padding=1, bias=False),
                        torch.nn.BatchNorm2d(32),
                        torch.nn.ReLU(),
                        torch.nn.Conv2d(32, 64, 3, 2, padding=1, bias=False),
                        torch.nn.BatchNorm2d(64),
                        torch.nn.ReLU(),
                        torch.nn.Conv2d(64, 128, 3, 2, padding=1, bias=False),
                        torch.nn.BatchNorm2d(128),
                        torch.nn.ReLU(),
                        torch.nn.Conv2d(128, 256, 3, 2, padding=1, bias=False),
                        torch.nn.BatchNorm2d(256),
                        torch.nn.ReLU(),
                       )
        self.decoder = torch.nn.Sequential(
                        torch.nn.ConvTranspose2d(256, 128, 3, 2, 1, output_padding=1, bias=False),
                        torch.nn.BatchNorm2d(128),
                        torch.nn.ReLU(),
                        torch.nn.ConvTranspose2d(128, 64, 3, 2, 1, output_padding=1, bias=False),
                        torch.nn.BatchNorm2d(64),
                        torch.nn.ReLU(),
                        torch.nn.ConvTranspose2d(64, 32, 3, 2, 1, output_padding=1, bias=False),
                        torch.nn.BatchNorm2d(32),
                        torch.nn.ReLU(),
                        torch.nn.Conv2d(32, 1, 3, 1, 1, bias=False)
                       )
        self.classifier = torch.nn.Sequential(
                    torch.nn.AdaptiveAvgPool2d((1,1)),
                    torch.nn.Flatten(),
                    torch.nn.Linear(256, 64),
                    torch.nn.ReLU(),
                    torch.nn.Dropout(0.25), #initial -> 0.5 | v2 -> decreases to 0.25
                    torch.nn.Linear(64, 3),
                  )
    def forward(self, x):
        output_img = self.encoder(x)
        output_class = self.classifier(output_img)
        output_img = self.decoder(output_img)
        return output_img, output_class


