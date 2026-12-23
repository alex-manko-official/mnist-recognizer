import ubyte
from torch import nn
import kagglehub
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

def load_data():
    kagglehub.dataset_download("hojjatk/mnist-dataset", output_dir="data/")

    train_images_decoded = ubyte.decode_idx3_ubyte("data/train-images.idx3-ubyte")
    train_labels_decoded = ubyte.decode_idx1_ubyte("data/train-labels.idx1-ubyte")
    test_images_decoded = ubyte.decode_idx3_ubyte("data/t10k-images.idx3-ubyte")
    test_labels_decoded = ubyte.decode_idx1_ubyte("data/t10k-labels.idx1-ubyte")

    train_images = torch.as_tensor(train_images_decoded).float().reshape(-1, 1, 28, 28) / 255
    train_labels = torch.as_tensor(train_labels_decoded).long().reshape(-1)

    test_images = torch.as_tensor(test_images_decoded).float().reshape(-1, 1, 28, 28) / 255
    test_labels = torch.as_tensor(test_labels_decoded).long().reshape(-1)

    return (train_images, train_labels), (test_images, test_labels)

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.sequence = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 10)
        )

    def forward(self, x):
        return self.sequence(x)

def main():
    train_data, test_data = load_data()
    epochs = 3

    train_loader = DataLoader(
        TensorDataset(*train_data),
        batch_size=64,
        shuffle=True
    )

    test_loader = DataLoader(
        TensorDataset(*test_data),
        batch_size=64
    )

    model = SmallCNN()
    model.train()

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    for epoch in range(epochs):
        print(f"Epoch: {epoch}")

        for images, labels in train_loader:

            optimizer.zero_grad()
            
            predictions = model(images)
            loss = loss_fn(predictions, labels)

            loss.backward()
            optimizer.step()

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        print("Evaluating")
        for images, labels in test_loader:
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    
    accuracy = correct / total

    print(f"CNN accuracy: {accuracy:.2%}")

    model = KNeighborsClassifier(n_neighbors=4)

    X_train, y_train = train_data[0].reshape(-1, 784), train_data[1]
    X_test, y_test = test_data[0].reshape(-1, 784), test_data[1]

    model.fit(X_train, y_train)
    knn_predictions = model.predict(X_test)

    print(f"KNN accuracy: {accuracy_score(y_test, knn_predictions):.2%}")