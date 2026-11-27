
from fastapi import FastAPI, HTTPException, UploadFile, File
from torchvision import transforms
import uvicorn
import io
import torch
import torch.nn as nn
from PIL import Image

scissors_app = FastAPI(title="EuroSATClassification")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transforms_data = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])


class EuroSATClassification(nn.Module):
  def __init__(self, num_classes=100):
    super().__init__()

    self.first = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(256, 256, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )

    self.second = nn.Sequential(
        nn.AdaptiveAvgPool2d((4, 4)),
        nn.Flatten(),
        nn.Linear(256 * 4 * 4, 512),
        nn.ReLU(),
        nn.Linear(512, num_classes),
    )

  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x



model = EuroSATClassification(num_classes=100)
model.load_state_dict(torch.load("EuroSAT.pth",map_location=device))
model.to(device)
model.eval()

classes = ['AnnualCrop','Forest','HerbaceousVegetation','Highway','Industrial',
           'Pasture','PermanentCrop','Residential','River','SeaLake']


@scissors_app.post("/predict")
async def check_image(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Файл не добавлен"
            )

        img = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        img_tensor = transforms_data(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()

        if pred >= len(classes):
            raise HTTPException(
                status_code=500,
                detail="Неверный индекс класса"
            )

        return {
            "class_id": pred,
            "class_name": classes[pred]
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


if __name__ == "__main__":
    uvicorn.run(scissors_app, host="127.0.0.1", port=8000)
