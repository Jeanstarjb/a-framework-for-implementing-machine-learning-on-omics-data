import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

class OmicsMLFramework:
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid()
        )
        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

    def train(self, X_train, y_train, epochs=100, batch_size=32):
        self.model.train()
        dataset = torch.utils.data.TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                                 torch.tensor(y_train, dtype=torch.float32))
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

        for epoch in range(epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in dataloader:
                self.optimizer.zero_grad()
                outputs = self.model(batch_X).squeeze()
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f}")

    def evaluate(self, X_test, y_test):
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(torch.tensor(X_test, dtype=torch.float32)).squeeze()
            predictions = (outputs >= 0.5).float()
            accuracy = (predictions == torch.tensor(y_test, dtype=torch.float32)).float().mean().item()
        return accuracy

if __name__ == '__main__':
    # Generate dummy omics data
    np.random.seed(42)
    num_samples = 1000
    num_features = 50

    X = np.random.rand(num_samples, num_features)
    y = (np.sum(X, axis=1) > 25).astype(int)  # Dummy binary target based on feature sum

    # Standardize the data
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize and train the framework
    input_dim = X_train.shape[1]
    hidden_dim = 32
    output_dim = 1

    framework = OmicsMLFramework(input_dim, hidden_dim, output_dim)
    framework.train(X_train, y_train, epochs=20, batch_size=64)

    # Evaluate the model
    accuracy = framework.evaluate(X_test, y_test)
    print(f"Test Accuracy: {accuracy:.4f}")