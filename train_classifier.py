import torch
import torch.nn as nn

from torch.utils.data import DataLoader, random_split

from models.TempCNN import TempCNN
from mini_dataset import MiniBreizhDataset

# -------------------------------------------------
# Device
# -------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using:", device)

# -------------------------------------------------
# Dataset
# -------------------------------------------------

dataset = MiniBreizhDataset()

train_size = int(0.70 * len(dataset))
val_size = int(0.15 * len(dataset))
test_size = len(dataset) - train_size - val_size

train_dataset, val_dataset, test_dataset = random_split(
    dataset,
    [train_size, val_size, test_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

# -------------------------------------------------
# Model
# -------------------------------------------------

model = TempCNN(
    input_dim=13,
    sequencelength=45,
    num_classes=3
).to(device)

criterion = nn.NLLLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=5
)
# -------------------------------------------------
# Training
# -------------------------------------------------

best_accuracy = 0
epochs = 150

for epoch in range(epochs):

    model.train()

    running_loss = 0.0

    for raw_x, norm_x, y, pid in train_loader:

        norm_x = norm_x.float().to(device)
        y = y.long().to(device)

        optimizer.zero_grad()

        output = model(norm_x)

        loss = criterion(output, y)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    print(
        f"Epoch {epoch+1:03d}/{epochs}  "
        f"Loss = {running_loss/len(train_loader):.4f}"
    )
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for raw_x, norm_x, y, pid in val_loader:

        norm_x = norm_x.float().to(device)
        y = y.long().to(device)

        output = model(norm_x)

        pred = output.argmax(dim=1)

        correct += (pred == y).sum().item()
        total += y.size(0)

val_accuracy = 100 * correct / total

print(f"Validation Accuracy : {val_accuracy:.2f}%")

scheduler.step(val_accuracy)

if val_accuracy > best_accuracy:

    best_accuracy = val_accuracy

    torch.save(
        model.state_dict(),
        "best_model.pth"
    )

    print("Best model updated!")
# -------------------------------------------------
# Evaluation
# -------------------------------------------------
model.load_state_dict(torch.load("best_model.pth"))
model.eval()

correct = 0
total = 0

with torch.no_grad():

    for raw_x, norm_x, y, pid in test_loader:

        norm_x = norm_x.float().to(device)
        y = y.long().to(device)

        output = model(norm_x)

        pred = output.argmax(dim=1)

        correct += (pred == y).sum().item()
        total += y.size(0)

accuracy = 100 * correct / total

print("\n--------------------------------")
print(f"Test Accuracy : {accuracy:.2f}%")
print("--------------------------------")

torch.save(
    model.state_dict(),
    "crop_classifier.pth"
)

print("Model saved as crop_classifier.pth")