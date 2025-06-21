# Author Salman Nawaz Malik
# University ID U2458467
# University of Huddersfield 
# Master's Artificial Intelligence (AI)
# Supervisor Dr. Nina Pardal




# Import standard Python libraries for file operations, warnings, timing, etc.
import os  # For interacting with the file system
import cv2  # OpenCV for image processing
import pandas as pd  # For handling data in table format
import numpy as np  # For numerical operations
import torch  # PyTorch main package
import torch.nn as nn  # For building neural network layers
import torch.nn.functional as F  # For neural network functions like activation and loss
import torch.optim as optim  # For optimization algorithms (like Adam, SGD)
from torch.utils.data import Dataset, DataLoader  # For creating custom datasets and loading them in batches

# Import machine learning models from scikit-learn
from sklearn.ensemble import RandomForestClassifier  # Random Forest model
from sklearn.neural_network import MLPClassifier  # Multi-layer Perceptron (neural net)
from sklearn.svm import SVC  # Support Vector Classifier
from sklearn.neighbors import KNeighborsClassifier  # K-Nearest Neighbors Classifier
from sklearn.linear_model import LogisticRegression  # Logistic Regression model

# Metrics for evaluating model performance
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix, precision_recall_curve

# For scaling features to similar ranges
from sklearn.preprocessing import StandardScaler

# Visualization libraries
import matplotlib.pyplot as plt  # For plotting charts
import seaborn as sns  # For pretty statistical plots

# Logging for debugging and tracking progress
import logging

# For generating unique IDs (useful for naming files or experiments)
import uuid

# Typing hints for better code clarity and auto-completion
from typing import List, Dict, Tuple

# To suppress unnecessary warnings
import warnings

# To print error tracebacks
import traceback

# For measuring execution time
import time

# Ignore all warnings to keep the output clean
warnings.filterwarnings('ignore')

# Configure how logging will work (to both file and console)
logging.basicConfig(
    level=logging.INFO,  # Set logging level to INFO
    format='%(asctime)s - %(levelname)s - %(message)s',  # Format for log messages
    handlers=[
        logging.FileHandler('federated_learning.log'),  # Save logs to this file
        logging.StreamHandler()  # Also show logs in the console
    ]
)

# Create a logger object for use in this script
logger = logging.getLogger(__name__)

# ----------------- Constants and Paths -----------------

# Set the root dataset path
DATASET_PATH = r"C:\Users\Salman\Desktop\Individual project\Combined Dataset"

# Define train and test directory paths
TRAIN_DIR = os.path.join(DATASET_PATH, "train")
TEST_DIR = os.path.join(DATASET_PATH, "test")

# Define the target image size (128x128 pixels)
IMG_SIZE = (128, 128)

# Set the number of images per batch for training/testing
BATCH_SIZE = 32

# Number of training epochs
EPOCHS = 10

# Number of federated learning nodes/clients
NUM_NODES = 3

# Learning rate for model training
LEARNING_RATE = 0.001

# Binary classification (0 or 1)
NUM_CLASSES = 2

# Temperature for knowledge distillation (softening logits)
DISTILLATION_TEMPERATURE = 2.0

# Weighting factor between student and teacher losses
ALPHA = 0.5

# Print message when the script starts running
print("Script started: alzheimer_federated_learning_with_distillation.py")
# Log the start of the script for records
logger.info("Script started: alzheimer_federated_learning_with_distillation.py")

# ----------------- Custom Dataset Class -----------------

# Create a custom PyTorch dataset for loading MRI images
# Create a custom PyTorch dataset for loading MRI images
class MRIDataset(Dataset):
    # Constructor function called when the dataset object is created
    def __init__(self, data_dir: str, transform=None):
        self.data_dir = data_dir  # Path to the dataset folder
        self.transform = transform  # Optional image transformation pipeline
        self.images: List[str] = []  # List to store image file paths
        self.labels: List[int] = []  # List to store image labels (0 or 1)

        # Print and log dataset loading progress
        print(f"Loading dataset from {data_dir}")
        logger.info(f"Loading dataset from {data_dir}")

        # Check if dataset directory exists
        if not os.path.exists(data_dir):
            error_msg = f"Dataset directory {data_dir} does not exist."
            print(error_msg)  # Print error
            logger.error(error_msg)  # Log error
            raise FileNotFoundError(error_msg)  # Stop execution if folder not found

        # Dictionary to convert folder names to numeric labels
        class_mapping = {
            'No Impairment': 0,  # Label 0 for healthy brains
            'Very Mild Impairment': 1,  # Label 1 for early signs of Alzheimer’s
            'Mild Impairment': 1,
            'Moderate Impairment': 1
        }

        # Loop through each label folder and collect image paths
        for label_name, label_val in class_mapping.items():
            label_dir = os.path.join(data_dir, label_name)  # Get folder path for this class
            if not os.path.exists(label_dir):  # If folder doesn't exist, skip it
                logger.warning(f"Directory {label_dir} does not exist.")
                continue
            for img_name in os.listdir(label_dir):  # Loop through image files
                img_path = os.path.join(label_dir, img_name)  # Full path to image
                # Only consider valid image files
                if os.path.isfile(img_path) and img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.images.append(img_path)  # Add image path
                    self.labels.append(label_val)  # Add corresponding label

        # If no images were found, raise an error
        if not self.images:
            error_msg = f"No images found in {data_dir}. Check directory structure."
            print(error_msg)  # Print error
            logger.error(error_msg)  # Log error
            raise ValueError(error_msg)  # Stop execution due to missing data

        # Print and log the number of images loaded
        print(f"Loaded {len(self.images)} images from {data_dir}")
        logger.info(f"Loaded {len(self.images)} images from {data_dir}")

    # Return the total number of samples in the dataset
    def __len__(self) -> int:
        return len(self.images)  # Just return number of images

    # Retrieve a single item from the dataset by index
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        # Get the image path for the given index from the images list
        img_path = self.images[idx]
        # Get the corresponding label for the given index from the labels list
        label = self.labels[idx]

        # Read the image from the file path in grayscale mode using OpenCV
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        # Check if the image was successfully loaded
        if img is None:
            # Create an error message if the image failed to load
            error_msg = f"Failed to load image: {img_path}"
            # Print the error message to the console
            print(error_msg)
            # Log the error message using the logger
            logger.error(error_msg)
            # Raise a ValueError with the error message
            raise ValueError(error_msg)

        # Resize the image to a predefined size (IMG_SIZE)
        img = cv2.resize(img, IMG_SIZE)
        # Apply Otsu's thresholding to binarize the image
        _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Apply the threshold mask to the image (element-wise multiplication)
        img = img * (thresh / 255.0)
        # Normalize the image pixel values to the range [0, 1]
        img = img / 255.0
        # Convert the image to a PyTorch tensor and add a channel dimension
        img_tensor = torch.tensor(img, dtype=torch.float32).unsqueeze(0)

        # Apply any specified transformations to the image tensor if transform is defined
        if self.transform:
            # Apply the transformation to the image tensor
            img_tensor = self.transform(img_tensor)

        # Return the processed image tensor and its corresponding label
        return img_tensor, label

# Define a function to load training and test datasets
def load_datasets() -> Tuple[DataLoader, DataLoader]:
    # Print a message indicating that datasets are being loaded
    print("Loading train and test datasets")
    # Log the dataset loading message
    logger.info("Loading train and test datasets")
    # Use a try-except block to handle potential errors during dataset loading
    try:
        # Create an instance of MRIDataset for the training data
        train_dataset = MRIDataset(TRAIN_DIR)
        # Create an instance of MRIDataset for the test data
        test_dataset = MRIDataset(TEST_DIR)
        # Create a DataLoader for the training dataset with specified batch size and shuffling
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        # Create a DataLoader for the test dataset with specified batch size and no shuffling
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
        # Print the number of samples in the train and test datasets
        print(f"Train loader: {len(train_dataset)} samples, Test loader: {len(test_dataset)} samples")
        # Log the number of samples in the train and test datasets
        logger.info(f"Train loader: {len(train_dataset)} samples, Test loader: {len(test_dataset)} samples")
        # Return the train and test DataLoaders
        return train_loader, test_loader
    # Handle any exceptions that occur during dataset loading
    except Exception as e:
        # Create an error message with the exception details
        error_msg = f"Error loading datasets: {e}"
        # Print the error message to the console
        print(error_msg)
        # Log the error message with exception details
        logger.error(error_msg, exc_info=True)
        # Raise the exception to halt execution
        raise

# Define a function to partition data for federated learning across multiple nodes
def partition_data(train_loader: DataLoader, num_nodes: int) -> List[DataLoader]:
    # Print a message indicating that data is being partitioned
    print(f"Partitioning data across {num_nodes} nodes")
    # Log the data partitioning message
    logger.info(f"Partitioning data across {num_nodes} nodes")

    # Get the dataset from the train_loader
    dataset = train_loader.dataset
    # Get the total number of samples in the dataset
    total_samples = len(dataset)
    # Create a list of indices for all samples
    indices = list(range(total_samples))
    # Set a random seed for reproducibility
    np.random.seed(42)
    # Shuffle the indices randomly
    np.random.shuffle(indices)

    # Calculate the number of samples per node
    samples_per_node = total_samples // num_nodes
    # Initialize an empty list to store DataLoaders for each node
    node_loaders: List[DataLoader] = []
    # Initialize an empty list to store label counts for each node
    node_label_counts = []

    # Loop through each node to partition the data
    for i in range(num_nodes):
        # Calculate the start index for the current node
        start = i * samples_per_node
        # Calculate the end index for the current node
        end = start + samples_per_node if i < num_nodes - 1 else total_samples
        # Get the indices for the current node
        node_indices = indices[start:end]
        # Create a subset of the dataset for the current node
        node_dataset = torch.utils.data.Subset(dataset, node_indices)
        # Create a DataLoader for the current node's dataset
        node_loader = DataLoader(node_dataset, batch_size=BATCH_SIZE, shuffle=True)
        # Append the DataLoader to the list of node loaders
        node_loaders.append(node_loader)
        
        # Collect labels for the current node's indices
        labels = [dataset.labels[idx] for idx in node_indices]
        # Count the occurrences of each label
        label_counts = np.bincount(labels, minlength=NUM_CLASSES)
        # Append the label counts to the list
        node_label_counts.append(label_counts)
        # Print the number of samples assigned to the current node
        print(f"Node {i+1}: Assigned {len(node_dataset)} samples")
        # Log the number of samples assigned to the current node
        logger.info(f"Node {i+1}: Assigned {len(node_dataset)} samples")

    # Create a new figure for plotting data distribution
    plt.figure(figsize=(10, 6))
    # Create an array of node indices for plotting
    x = np.arange(num_nodes)
    # Set the width of the bars in the bar plot
    width = 0.35
    # Plot a bar chart for samples with 'No Impairment' label
    plt.bar(x - width/2, [counts[0] for counts in node_label_counts], width, label='No Impairment')
    # Plot a bar chart for samples with 'Impairment' label
    plt.bar(x + width/2, [counts[1] for counts in node_label_counts], width, label='Impairment')
    # Set the x-axis label
    plt.xlabel('Node')
    # Set the y-axis label
    plt.ylabel('Number of Samples')
    # Set the plot title
    plt.title('Data Distribution Across Nodes')
    # Set the x-axis ticks to node numbers
    plt.xticks(x, [f'Node {i+1}' for i in range(num_nodes)])
    # Add a legend to the plot
    plt.legend()
    # Save the plot to a file
    plt.savefig('Federative/node_data_distribution.png')
    # Close the plot to free memory
    plt.close()
    # Print a message indicating that the plot was saved
    print("Saved node data distribution plot to Federative/node_data_distribution.png")
    # Log the message indicating that the plot was saved
    logger.info("Saved node data distribution plot to Federative/node_data_distribution.png")

    # Return the list of DataLoaders for each node
    return node_loaders

# Define a class for local machine learning models
class LocalModel:
    # Initialize the local model with a specified model type
    def __init__(self, model_type: str):
        # Store the model type
        self.model_type = model_type
        # Initialize a RandomForestClassifier if model_type is 'rf'
        if model_type == 'rf':
            self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        # Initialize an MLPClassifier if model_type is 'mlp'
        elif model_type == 'mlp':
            self.model = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
        # Initialize a LinearSVC if model_type is 'svm'
        elif model_type == 'svm':
            from sklearn.svm import LinearSVC
            self.model = LinearSVC(max_iter=5000, dual=False, random_state=42)
        # Initialize a KNeighborsClassifier if model_type is 'knn'
        elif model_type == 'knn':
            self.model = KNeighborsClassifier(n_neighbors=5)
        # Initialize a LogisticRegression if model_type is 'lr'
        elif model_type == 'lr':
            self.model = LogisticRegression(max_iter=500, random_state=42)
        # Raise an error for unsupported model types
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
        # Initialize a StandardScaler for data preprocessing
        self.scaler = StandardScaler()
        # Print a message indicating model initialization
        print(f"Initialized {model_type} model")
        # Log the model initialization message
        logger.info(f"Initialized {model_type} model")

    # Define a method to train the local model using a DataLoader
    def train(self, data_loader: DataLoader):
        # Initialize empty lists to store features and labels
        X, y = [], []
        # Record the start time for training
        start_time = time.time()
        # Iterate through the DataLoader to collect features and labels
        for images, labels in data_loader:
            # Flatten the images and convert to numpy arrays
            X.append(images.view(images.size(0), -1).numpy())
            # Convert labels to numpy arrays
            y.append(labels.numpy())
        
        # Concatenate all features into a single numpy array
        X = np.concatenate(X, axis=0)
        # Concatenate all labels into a single numpy array
        y = np.concatenate(y, axis=0)
        # Standardize the features using the scaler
        X = self.scaler.fit_transform(X)
        
        # Print a message indicating training start
        print(f"Training {self.model_type} model with {len(y)} samples")
        # Log the training start message
        logger.info(f"Training {self.model_type} model with {len(y)} samples")
        # Train the model on the data
        self.model.fit(X, y)
        # Calculate the training time
        training_time = time.time() - start_time
        # Print a message indicating training completion
        print(f"Completed training {self.model_type} model in {training_time:.2f} seconds")
        # Log the training completion message
        logger.info(f"Completed training {self.model_type} model in {training_time:.2f} seconds")
        # Return the training time
        return training_time

    # Define a method to get model parameters
    def get_parameters(self) -> Dict:
        # Return feature importances for RandomForestClassifier
        if self.model_type == 'rf':
            return {'feature_importances': self.model.feature_importances_}
        # Return coefficients and intercepts for MLPClassifier
        elif self.model_type == 'mlp':
            return {'coefs': self.model.coefs_, 'intercepts': self.model.intercepts_}
        # Return support vectors or coefficients for SVM
        elif self.model_type == 'svm':
            if hasattr(self.model, 'support_vectors_'):
                return {'support_vectors': self.model.support_vectors_}
            else:
                return {'coef': self.model.coef_, 'intercept': self.model.intercept_}
        # Return training data for KNeighborsClassifier
        elif self.model_type == 'knn':
            return {'X_train': self.model._fit_X}
        # Return coefficients and intercept for LogisticRegression
        elif self.model_type == 'lr':
            return {'coef': self.model.coef_, 'intercept': self.model.intercept_}
        # Return an empty dictionary if no parameters are applicable
        return {}

    # Define a method to predict probabilities for input data
    def predict_proba(self, data_loader: DataLoader) -> np.ndarray:
        # Initialize an empty list to store features
        X = []
        # Iterate through the DataLoader to collect features
        for images, _ in data_loader:
            # Flatten the images and convert to numpy arrays
            X.append(images.view(images.size(0), -1).numpy())
        # Concatenate all features into a single numpy array
        X = np.concatenate(X, axis=0)
        # Standardize the features using the scaler
        X = self.scaler.transform(X)
        # Check if the model has a predict_proba method
        if hasattr(self.model, "predict_proba"):
            # Return predicted probabilities
            return self.model.predict_proba(X)
        else:
            # For LinearSVC, compute decision scores
            scores = self.model.decision_function(X)
            # Normalize scores to [0, 1]
            scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
            # Convert scores to probability-like values
            probs = np.vstack([1 - scores, scores]).T
            # Return the probability-like values
            return probs

# Define a neural network class with plasticity for integrating local model outputs
class IntegrativeNet(nn.Module):
    # Initialize the IntegrativeNet with input and hidden dimensions
    def __init__(self, input_dim: int, hidden_dims: List[int]):
        # Call the parent class (nn.Module) initializer
        super(IntegrativeNet, self).__init__()
        # Initialize an empty list to store network layers
        layers = []
        # Set the previous dimension to the input dimension
        prev_dim = input_dim
        # Iterate through the hidden dimensions to build the network
        for dim in hidden_dims:
            # Add a linear layer
            layers.append(nn.Linear(prev_dim, dim))
            # Add a ReLU activation function
            layers.append(nn.ReLU())
            # Add a dropout layer for regularization
            layers.append(nn.Dropout(0.3))
            # Update the previous dimension
            prev_dim = dim
        # Add the final linear layer to output NUM_CLASSES
        layers.append(nn.Linear(prev_dim, NUM_CLASSES))
        # Create a sequential network from the layers
        self.network = nn.Sequential(*layers)
        # Initialize plasticity weights as a learnable parameter
        self.plasticity_weights = nn.Parameter(torch.ones(len(hidden_dims)))
        # Print a message indicating network initialization
        print(f"Initialized IntegrativeNet with input_dim={input_dim}, hidden_dims={hidden_dims}")
        # Log the network initialization message
        logger.info(f"Initialized IntegrativeNet with input_dim={input_dim}, hidden_dims={hidden_dims}")

    # Define the forward pass of the network
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pass the input through the network
        x = self.network(x)
        # Return the output
        return x

    # Define a method to adapt plasticity weights based on local model parameters
    def adapt_plasticity(self, local_params: List[Dict]):
        # Initialize an empty list to store importance scores
        importance_scores = []
        # Iterate through the local model parameters
        for params in local_params:
            # Calculate importance score for RandomForest feature importances
            if 'feature_importances' in params:
                score = np.mean(params['feature_importances'])
            # Calculate importance score for MLP coefficients
            elif 'coefs' in params:
                score = np.mean([np.abs(coef).mean() for coef in params['coefs']])
            # Default to a score of 1.0 for other models
            else:
                score = 1.0
            # Append the score to the list
            importance_scores.append(score)
        # Convert importance scores to a PyTorch tensor
        importance_scores = torch.tensor(importance_scores, dtype=torch.float32)
        # Update plasticity weights without tracking gradients
        with torch.no_grad():
            # Normalize and update plasticity weights
            self.plasticity_weights.data *= importance_scores / importance_scores.sum()
        # Print a message indicating plasticity adaptation
        print("Adapted plasticity weights")
        # Log the plasticity adaptation message
        logger.info("Adapted plasticity weights")

# Define a convolutional neural network (CNN) for Alzheimer's classification
class AlzheimerCNN(nn.Module):
    # Initialize the AlzheimerCNN with input dimensions
    def __init__(self, input_dim: int):
        # Call the parent class (nn.Module) initializer
        super(AlzheimerCNN, self).__init__()
        # Define the feature extractor with convolutional layers
        self.feature_extractor = nn.Sequential(
            # First convolutional layer: 1 input channel, 16 output channels
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            # ReLU activation function
            nn.ReLU(),
            # Max pooling layer with 2x2 kernel
            nn.MaxPool2d(2),
            # Second convolutional layer: 16 input channels, 32 output channels
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            # ReLU activation function
            nn.ReLU(),
            # Max pooling layer with 2x2 kernel
            nn.MaxPool2d(2)
        )
        # Calculate the flattened dimension after convolutions and pooling
        flattened_dim = 32 * (IMG_SIZE[0] // 4) * (IMG_SIZE[1] // 4)
        # Define the classifier with fully connected layers
        self.classifier = nn.Sequential(
            # Flatten the feature maps
            nn.Flatten(),
            # Linear layer to 128 units
            nn.Linear(flattened_dim, 128),
            # ReLU activation function
            nn.ReLU(),
            # Dropout layer for regularization
            nn.Dropout(0.3),
            # Final linear layer to output NUM_CLASSES
            nn.Linear(128, NUM_CLASSES)
        )

    # Define the forward pass of the CNN
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pass the input through the feature extractor
        x = self.feature_extractor(x)
        # Pass the features through the classifier
        x = self.classifier(x)
        # Return the output
        return x

# Define a class for the central aggregator that combines local models and CNN
class CentralAggregator:
    # Initialize the CentralAggregator with input and hidden dimensions
    def __init__(self, input_dim: int, hidden_dims: List[int]):
        # Initialize the IntegrativeNet
        self.integrative_net = IntegrativeNet(input_dim, hidden_dims)
        # Initialize the AlzheimerCNN
        self.cnn = AlzheimerCNN(input_dim)
        # Initialize the Adam optimizer for both networks
        self.optimizer = optim.Adam(
            list(self.integrative_net.parameters()) + list(self.cnn.parameters()),
            lr=LEARNING_RATE
        )
        # Define the cross-entropy loss function
        self.criterion = nn.CrossEntropyLoss()
        # Select the device (GPU if available, else CPU)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Move the IntegrativeNet to the selected device
        self.integrative_net.to(self.device)
        # Move the CNN to the selected device
        self.cnn.to(self.device)
        # Initialize a list to store integrative network losses
        self.integrative_losses = []
        # Initialize a list to store CNN losses
        self.cnn_losses = []
        # Initialize a list to store gradient norms
        self.grad_norms = []
        # Print a message indicating aggregator initialization
        print(f"Initialized CentralAggregator on device: {self.device}")
        # Log the aggregator initialization message
        logger.info(f"Initialized CentralAggregator on device: {self.device}")

    # Define a method to aggregate parameters from local models
    def aggregate_parameters(self, local_params: List[Dict]):
        # Adapt the plasticity weights of the IntegrativeNet
        self.integrative_net.adapt_plasticity(local_params)
        # Print a message indicating parameter aggregation
        print("Aggregated local model parameters")
        # Log the parameter aggregation message
        logger.info("Aggregated local model parameters")

    # Define a method to train the IntegrativeNet
    def train_integrative_net(self, embeddings: torch.Tensor, labels: torch.Tensor):
        # Set the IntegrativeNet to training mode
        self.integrative_net.train()
        # Move embeddings to the selected device
        embeddings = embeddings.to(self.device)
        # Move labels to the selected device
        labels = labels.to(self.device)
        # Clear the gradients
        self.optimizer.zero_grad()
        # Forward pass through the IntegrativeNet
        outputs = self.integrative_net(embeddings)
        # Calculate the cross-entropy loss
        loss = self.criterion(outputs, labels)
        # Backward pass to compute gradients
        loss.backward()
        # Update the model parameters
        self.optimizer.step()
        # Append the loss to the integrative losses list
        self.integrative_losses.append(loss.item())
        # Return the loss value
        return loss.item()

    # Define a method to train the CNN with knowledge distillation
    def train_cnn_with_distillation(self, data_loader: DataLoader, teacher_model: nn.Module):
        # Set the CNN to training mode
        self.cnn.train()
        # Set the teacher model to evaluation mode
        teacher_model.eval()
        # Initialize the total loss
        total_loss = 0
        # Iterate through the DataLoader
        for images, labels in data_loader:
            # Move images and labels to the selected device
            images, labels = images.to(self.device), labels.to(self.device)
            # Clear the gradients
            self.optimizer.zero_grad()
            
            # Get teacher outputs without computing gradients
            with torch.no_grad():
                # Flatten the images for the teacher model
                flattened_images = images.view(images.size(0), -1)
                # Get teacher outputs
                teacher_outputs = teacher_model(flattened_images)
                # Apply softmax with temperature to get soft targets
                teacher_probs = F.softmax(teacher_outputs / DISTILLATION_TEMPERATURE, dim=1)
            
            # Get student (CNN) outputs
            student_outputs = self.cnn(images)
            # Apply log-softmax with temperature to student outputs
            student_probs = F.log_softmax(student_outputs / DISTILLATION_TEMPERATURE, dim=1)
            
            # Calculate the KL divergence loss for distillation
            distillation_loss = F.kl_div(student_probs, teacher_probs, reduction='batchmean') * (DISTILLATION_TEMPERATURE ** 2)
            
            # Calculate the cross-entropy loss with hard labels
            hard_loss = self.criterion(student_outputs, labels)
            
            # Combine distillation and hard label losses
            loss = ALPHA * distillation_loss + (1 - ALPHA) * hard_loss
            
            # Backward pass to compute gradients
            loss.backward()
            # Calculate the gradient norm
            grad_norm = 0
            # Sum the squared norms of gradients for all parameters
            for p in self.cnn.parameters():
                if p.grad is not None:
                    grad_norm += p.grad.data.norm(2).item() ** 2
            # Take the square root to get the total gradient norm
            grad_norm = grad_norm ** 0.5
            # Append the gradient norm to the list
            self.grad_norms.append(grad_norm)
            
            # Update the model parameters
            self.optimizer.step()
            # Add the batch loss to the total
            total_loss += loss.item()
        
        # Calculate the average loss
        avg_loss = total_loss / len(data_loader)
        # Append the average loss to the CNN losses list
        self.cnn_losses.append(avg_loss)
        # Print the average distillation loss
        print(f"CNN Distillation Loss: {avg_loss:.4f}")
        # Log the average distillation loss
        logger.info(f"CNN Distillation Loss: {avg_loss:.4f}")
        # Return the average loss
        return avg_loss

    # Define a method to evaluate the CNN on a dataset
    def evaluate(self, data_loader: DataLoader, output_dir: str = 'Federative') -> Dict[str, float]:
        # Set the CNN to evaluation mode
        self.cnn.eval()
        # Initialize lists to store true labels, predictions, and scores
        y_true, y_pred, y_scores = [], [], []
        
        # Disable gradient computation for evaluation
        with torch.no_grad():
            # Iterate through the DataLoader
            for images, labels in data_loader:
                # Move images and labels to the selected device
                images, labels = images.to(self.device), labels.to(self.device)
                # Forward pass through the CNN
                outputs = self.cnn(images)
                # Get predicted classes
                _, preds = torch.max(outputs, 1)
                # Get probability scores for the positive class
                scores = torch.softmax(outputs, dim=1)[:, 1]
                
                # Extend the lists with true labels, predictions, and scores
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())
                y_scores.extend(scores.cpu().numpy())
        
        # Calculate evaluation metrics
        metrics = {
            # Calculate accuracy
            'accuracy': accuracy_score(y_true, y_pred),
            # Calculate precision
            'precision': precision_score(y_true, y_pred, average='binary'),
            # Calculate recall
            'recall': recall_score(y_true, y_pred, average='binary'),
            # Calculate F1 score
            'f1_score': f1_score(y_true, y_pred, average='binary'),
            # Calculate AUC-ROC score
            'auc_roc': roc_auc_score(y_true, y_scores)
        }
        
        # Create the output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Calculate the confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        # Create a new figure for the confusion matrix
        plt.figure(figsize=(6, 5))
        # Plot the confusion matrix as a heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        # Set the plot title
        plt.title('Confusion Matrix - AlzheimerCNN')
        # Set the x-axis label
        plt.xlabel('Predicted')
        # Set the y-axis label
        plt.ylabel('True')
        # Save the confusion matrix plot to a file
        plt.savefig(os.path.join(output_dir, 'confusion_matrix_cnn.png'))
        # Close the plot to free memory
        plt.close()
        
        # Return the evaluation metrics
        return metrics
        
        # Calculate precision and recall for the Precision-Recall curve using true labels and predicted scores
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        # Create a new figure for plotting with specified size
        plt.figure(figsize=(8, 6))
        # Plot the Precision-Recall curve
        plt.plot(recall, precision, label='Precision-Recall Curve')
        # Set the x-axis label to 'Recall'
        plt.xlabel('Recall')
        # Set the y-axis label to 'Precision'
        plt.ylabel('Precision')
        # Set the title of the plot
        plt.title('Precision-Recall Curve - AlzheimerCNN')
        # Add a legend to the plot
        plt.legend()
        # Save the Precision-Recall curve plot to a file
        plt.savefig(os.path.join(output_dir, 'precision_recall_curve.png'))
        # Close the plot to free memory
        plt.close()
        # Print a message indicating the plot was saved
        print("Saved precision-recall curve to Federative/precision_recall_curve.png")
        # Log the message indicating the plot was saved
        logger.info("Saved precision-recall curve to Federative/precision_recall_curve.png")
        
        # Print the evaluation metrics
        print(f"Evaluation Metrics: {metrics}")
        # Log the evaluation metrics
        logger.info(f"Evaluation Metrics: {metrics}")
        # Return the evaluation metrics dictionary
        return metrics

    # Define a method to plot the ROC curve for the CNN model
    def plot_roc_curve(self, data_loader: DataLoader, filename: str = 'Federative/roc_curve.png'):
        # Create the 'Federative' directory if it doesn't exist
        os.makedirs('Federative', exist_ok=True)
        # Set the CNN to evaluation mode
        self.cnn.eval()
        # Initialize empty lists to store true labels and predicted scores
        y_true, y_scores = [], []
        
        # Disable gradient computation for evaluation
        with torch.no_grad():
            # Iterate through the DataLoader
            for images, labels in data_loader:
                # Move images and labels to the selected device (CPU/GPU)
                images, labels = images.to(self.device), labels.to(self.device)
                # Forward pass through the CNN
                outputs = self.cnn(images)
                # Get probability scores for the positive class
                scores = torch.softmax(outputs, dim=1)[:, 1]
                
                # Extend the true labels list with CPU-converted labels
                y_true.extend(labels.cpu().numpy())
                # Extend the scores list with CPU-converted scores
                y_scores.extend(scores.cpu().numpy())
        
        # Calculate false positive rate and true positive rate for the ROC curve
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        # Calculate the AUC-ROC score
        auc = roc_auc_score(y_true, y_scores)
        
        # Create a new figure for plotting with specified size
        plt.figure(figsize=(8, 6))
        # Plot the ROC curve with AUC in the label
        plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.2f})')
        # Plot a diagonal dashed line representing random guessing
        plt.plot([0, 1], [0, 1], 'k--')
        # Set the x-axis label to 'False Positive Rate'
        plt.xlabel('False Positive Rate')
        # Set the y-axis label to 'True Positive Rate'
        plt.ylabel('True Positive Rate')
        # Set the title of the plot
        plt.title('Receiver Operating Characteristic')
        # Place the legend in the lower right corner
        plt.legend(loc='lower right')
        # Save the ROC curve plot to the specified filename
        plt.savefig(filename)
        # Close the plot to free memory
        plt.close()
        # Print a message indicating the plot was saved
        print(f"Saved ROC curve to {filename}")
        # Log the message indicating the plot was saved
        logger.info(f"Saved ROC curve to {filename}")

    # Define a method to plot training curves for the IntegrativeNet and CNN
    def plot_training_curves(self):
        # Create the 'Federative' directory if it doesn't exist
        os.makedirs('Federative', exist_ok=True)
        # Create a new figure for plotting IntegrativeNet loss
        plt.figure(figsize=(8, 6))
        # Plot the loss values for IntegrativeNet
        plt.plot(self.integrative_losses, label='IntegrativeNet Loss')
        # Set the x-axis label to 'Epoch'
        plt.xlabel('Epoch')
        # Set the y-axis label to 'Loss'
        plt.ylabel('Loss')
        # Set the title of the plot
        plt.title('IntegrativeNet Training Loss')
        # Add a legend to the plot
        plt.legend()
        # Save the IntegrativeNet loss plot to a file
        plt.savefig('Federative/integrative_net_loss.png')
        # Close the plot to free memory
        plt.close()
        # Print a message indicating the plot was saved
        print("Saved IntegrativeNet loss curve to Federative/integrative_net_loss.png")
        # Log the message indicating the plot was saved
        logger.info("Saved IntegrativeNet loss curve to Federative/integrative_net_loss.png")
        
        # Create a new figure for plotting CNN loss
        plt.figure(figsize=(8, 6))
        # Plot the loss values for CNN with distillation
        plt.plot(self.cnn_losses, label='CNN Distillation Loss')
        # Set the x-axis label to 'Epoch'
        plt.xlabel('Epoch')
        # Set the y-axis label to 'Loss'
        plt.ylabel('Loss')
        # Set the title of the plot
        plt.title('CNN Training Loss with Distillation')
        # Add a legend to the plot
        plt.legend()
        # Save the CNN loss plot to a file
        plt.savefig('Federative/cnn_loss.png')
        # Close the plot to free memory
        plt.close()
        # Print a message indicating the plot was saved
        print("Saved CNN loss curve to Federative/cnn_loss.png")
        # Log the message indicating the plot was saved
        logger.info("Saved CNN loss curve to Federative/cnn_loss.png")
        
        # Create a new figure for plotting gradient norms
        plt.figure(figsize=(8, 6))
        # Plot the gradient norms during CNN training
        plt.plot(self.grad_norms, label='Gradient Norm')
        # Set the x-axis label to 'Batch'
        plt.xlabel('Batch')
        # Set the y-axis label to 'Gradient Norm'
        plt.ylabel('Gradient Norm')
        # Set the title of the plot
        plt.title('Gradient Norm During CNN Training')
        # Add a legend to the plot
        plt.legend()
        # Save the gradient norms plot to a file
        plt.savefig('Federative/gradient_norms.png')
        # Close the plot to free memory
        plt.close()
        # Print a message indicating the plot was saved
        print("Saved gradient norms plot to Federative/gradient_norms.png")
        # Log the message indicating the plot was saved
        logger.info("Saved gradient norms plot to Federative/gradient_norms.png")

# Define the main function for the federated learning pipeline
def main():
    # Print a message indicating the start of the pipeline
    print("Starting Federated Learning Pipeline with Knowledge Distillation")
    # Log the message indicating the start of the pipeline
    logger.info("Starting Federated Learning Pipeline with Knowledge Distillation")
    
    # Use a try-except block to handle potential errors
    try:
        # Load the training and test datasets
        train_loader, test_loader = load_datasets()
        # Partition the training data across multiple nodes
        node_loaders = partition_data(train_loader, NUM_NODES)
        
        # Define a list of model types for local models
        model_types = ['rf', 'mlp', 'svm', 'knn', 'lr']
        # Initialize an empty list to store local models
        local_models = []
        # Initialize an empty list to store training times
        training_times = []
        # Iterate through the node loaders to create and train local models
        for i, node_loader in enumerate(node_loaders):  # Fix: Use node_loader from node_loaders
            # Select a model type cyclically from the model_types list
            model_type = model_types[i % len(model_types)]
            # Create a local model instance
            model = LocalModel(model_type)
            # Append the model to the list of local models
            local_models.append(model)
            # Train the model and append the training time
            training_times.append(model.train(node_loader))
        
        # Create a new figure for plotting training times
        plt.figure(figsize=(6, 4))
        # Plot a bar chart of training times for each model type
        sns.barplot(x=[m.model_type.upper() for m in local_models], y=training_times)
        # Set the title of the plot
        plt.title('Training Time by Local Model')
        # Set the y-axis label to 'Time (seconds)'
        plt.ylabel('Time (seconds)')
        # Add text labels above each bar with the training time
        for idx, val in enumerate(training_times):
            plt.text(idx, val + 0.1, f'{val:.2f}', ha='center')
        # Adjust the layout to prevent clipping
        plt.tight_layout()
        # Save the training times plot to a file
        plt.savefig('Federative/training_times.png')
        # Close the plot to free memory
        plt.close()
        # Print a message indicating the plot was saved
        print("Saved training times plot to Federative/training_times.png")
        # Log the message indicating the plot was saved
        logger.info("Saved training times plot to Federative/training_times.png")
        
        # Initialize an empty list to store local model parameters
        local_params = []
        # Iterate through local models and node loaders
        for i, (model, node_loader) in enumerate(zip(local_models, node_loaders)):
            # Print a message indicating training of a local model
            print(f"Training local model {i+1} ({model.model_type})")
            # Log the message indicating training of a local model
            logger.info(f"Training local model {i+1} ({model.model_type})")
            # Get the parameters of the local model
            params = model.get_parameters()
            # Append the parameters to the list
            local_params.append(params)
            
            # If the model is a RandomForest, plot feature importance
            if model.model_type == 'rf':
                # Create a new figure for plotting feature importance
                plt.figure(figsize=(10, 6))
                # Get the feature importance values
                feature_importance = params['feature_importances']
                # Get indices of the top 20 features
                indices = np.argsort(feature_importance)[-20:]  # Top 20 features
                # Plot a bar chart of the top 20 feature importances
                plt.bar(range(len(indices)), feature_importance[indices])
                # Set the title of the plot
                plt.title(f'RandomForest Feature Importance - Node {i+1}')
                # Set the x-axis label to 'Feature Index'
                plt.xlabel('Feature Index')
                # Set the y-axis label to 'Importance'
                plt.ylabel('Importance')
                # Save the feature importance plot to a file
                plt.savefig(f'Federative/rf_feature_importance_node_{i+1}.png')
                # Close the plot to free memory
                plt.close()
                # Print a message indicating the plot was saved
                print(f"Saved feature importance plot to Federative/rf_feature_importance_node_{i+1}.png")
                # Log the message indicating the plot was saved
                logger.info(f"Saved feature importance plot to Federative/rf_feature_importance_node_{i+1}.png")

        # Define a helper function to evaluate a local model
        def eval_local_model(local_model, data_loader):
            # Initialize empty lists for features and true labels
            X, y_true = [], []
            # Iterate through the DataLoader
            for imgs, lbls in data_loader:
                # Flatten images and convert to numpy arrays
                X.append(imgs.view(imgs.size(0), -1).numpy())
                # Convert labels to numpy arrays
                y_true.append(lbls.numpy())
            # Concatenate all features into a single array
            X = np.concatenate(X, axis=0)
            # Concatenate all true labels into a single array
            y_true = np.concatenate(y_true, axis=0)
            # Standardize the features using the model's scaler
            X = local_model.scaler.transform(X)

            # Check if the model has a predict_proba method
            if hasattr(local_model.model, "predict_proba"):
                # Get predicted probabilities for the positive class
                y_score = local_model.model.predict_proba(X)[:, 1]
            else:
                # For models without predict_proba, use decision function
                y_score = local_model.model.decision_function(X)
                # Normalize scores to [0, 1]
                y_score = (y_score - y_score.min()) / (y_score.max() - y_score.min() + 1e-9)

            # Convert scores to binary predictions using a threshold of 0.5
            y_pred = (y_score >= 0.5).astype(int)
            # Return true labels, predicted labels, and scores
            return y_true, y_pred, y_score

        # Initialize a dictionary to store metrics for all models
        metrics_store = {'model': [], 'accuracy': [], 'roc_auc': [], 'precision': [], 'f1_score': []}
        # Iterate through local models to evaluate them
        for i, lm in enumerate(local_models):
            # Evaluate the local model on the test loader
            y_t, y_p, y_s = eval_local_model(lm, test_loader)
            # Append the model type to the metrics store
            metrics_store['model'].append(lm.model_type.upper())
            # Calculate and store accuracy
            metrics_store['accuracy'].append(accuracy_score(y_t, y_p))
            # Calculate and store AUC-ROC score
            metrics_store['roc_auc'].append(roc_auc_score(y_t, y_s))
            # Calculate and store precision
            metrics_store['precision'].append(precision_score(y_t, y_p))
            # Calculate and store F1 score
            metrics_store['f1_score'].append(f1_score(y_t, y_p))
            
            # Calculate the confusion matrix for the local model
            cm = confusion_matrix(y_t, y_p)
            # Create a new figure for the confusion matrix
            plt.figure(figsize=(6, 5))
            # Plot the confusion matrix as a heatmap
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            # Set the title of the plot
            plt.title(f'Confusion Matrix - {lm.model_type.upper()}')
            # Set the x-axis label to 'Predicted'
            plt.xlabel('Predicted')
            # Set the y-axis label to 'True'
            plt.ylabel('True')
            # Save the confusion matrix plot to a file
            plt.savefig(f'Federative/confusion_matrix_{lm.model_type}.png')
            # Close the plot to free memory
            plt.close()
            # Print a message indicating the plot was saved
            print(f"Saved confusion matrix to Federative/confusion_matrix_{lm.model_type}.png")
            # Log the message indicating the plot was saved
            logger.info(f"Saved confusion matrix to Federative/confusion_matrix_{lm.model_type}.png")
            
            # Calculate precision and recall for the Precision-Recall curve
            precision, recall, _ = precision_recall_curve(y_t, y_s)
            # Create a new figure for the Precision-Recall curve
            plt.figure(figsize=(8, 6))
            # Plot the Precision-Recall curve
            plt.plot(recall, precision, label=f'Precision-Recall Curve ({lm.model_type.upper()})')
            # Set the x-axis label to 'Recall'
            plt.xlabel('Recall')
            # Set the y-axis label to 'Precision'
            plt.ylabel('Precision')
            # Set the title of the plot
            plt.title(f'Precision-Recall Curve - {lm.model_type.upper()}')
            # Add a legend to the plot
            plt.legend()
            # Save the Precision-Recall curve plot to a file
            plt.savefig(f'Federative/precision_recall_{lm.model_type}.png')
            # Close the plot to free memory
            plt.close()
            # Print a message indicating the plot was saved
            print(f"Saved precision-recall curve to Federative/precision_recall_{lm.model_type}.png")
            # Log the message indicating the plot was saved
            logger.info(f"Saved precision-recall curve to Federative/precision_recall_{lm.model_type}.png")

        # Create the 'Federative' directory if it doesn't exist
        os.makedirs('Federative', exist_ok=True)
        # Set the seaborn style for better visualization
        sns.set_style("whitegrid")

        # Iterate through each metric to create a bar plot
        for metric in ['accuracy', 'roc_auc', 'precision', 'f1_score']:
            # Create a new figure for the metric plot
            plt.figure(figsize=(6, 4))
            # Plot a bar chart for the metric across models
            sns.barplot(x=metrics_store['model'], y=metrics_store[metric])
            # Set the title of the plot
            plt.title(f'{metric.upper()} by Classical Model')
            # Set the y-axis limits to [0, 1]
            plt.ylim(0, 1)
            # Set the y-axis label to the metric name
            plt.ylabel(metric.upper())
            # Add text labels above each bar with the metric value
            for idx, val in enumerate(metrics_store[metric]):
                plt.text(idx, val + 0.02, f'{val:.3f}', ha='center')
            # Adjust the layout to prevent clipping
            plt.tight_layout()
            # Define the output file path for the plot
            outfile = os.path.join('Federative', f'{metric}.png')
            # Save the plot to a file
            plt.savefig(outfile)
            # Close the plot to free memory
            plt.close()
            # Print a message indicating the plot was saved
            print(f'Saved {outfile}')
            # Log the message indicating the plot was saved
            logger.info(f'Saved {outfile}')

        # Calculate the input dimension for the IntegrativeNet
        input_dim = IMG_SIZE[0] * IMG_SIZE[1]
        # Define the hidden dimensions for the IntegrativeNet
        hidden_dims = [512, 256, 128]
        # Initialize the CentralAggregator with input and hidden dimensions
        aggregator = CentralAggregator(input_dim, hidden_dims)
        
        # Aggregate parameters from local models
        aggregator.aggregate_parameters(local_params)
        
        # Initialize empty lists for embeddings and labels
        embeddings, labels = [], []
        # Iterate through node loaders to collect embeddings and labels
        for node_loader in node_loaders:
            # Iterate through batches in the node loader
            for images, lbls in node_loader:
                # Flatten images to create embeddings
                embedding = images.view(images.size(0), -1)
                # Append embeddings to the list
                embeddings.append(embedding)
                # Append labels to the list
                labels.append(lbls)
        
        # Concatenate all embeddings into a single tensor
        embeddings = torch.cat(embeddings, dim=0)
        # Concatenate all labels into a single tensor
        labels = torch.cat(labels, dim=0)
        
        # Print a message indicating the start of IntegrativeNet training
        print("Training Integrative Network")
        # Log the message indicating the start of IntegrativeNet training
        logger.info("Training Integrative Network")
        # Train the IntegrativeNet for the specified number of epochs
        for epoch in range(EPOCHS):
            # Train the IntegrativeNet for one epoch
            loss = aggregator.train_integrative_net(embeddings, labels)
            # Print the epoch number and loss
            print(f"Epoch {epoch+1}/{EPOCHS}, Integrative Net Loss: {loss:.4f}")
            # Log the epoch number and loss
            logger.info(f"Epoch {epoch+1}/{EPOCHS}, Integrative Net Loss: {loss:.4f}")
        
        # Print a message indicating the start of CNN training with distillation
        print("Training CNN with Knowledge Distillation")
        # Log the message indicating the start of CNN training with distillation
        logger.info("Training CNN with Knowledge Distillation")
        # Train the CNN with distillation for the specified number of epochs
        for epoch in range(EPOCHS):
            # Train the CNN for one epoch using the IntegrativeNet as the teacher
            loss = aggregator.train_cnn_with_distillation(train_loader, aggregator.integrative_net)
            # Print the epoch number and loss
            print(f"Epoch {epoch+1}/{EPOCHS}, CNN Distillation Loss: {loss:.4f}")
            # Log the epoch number and loss
            logger.info(f"Epoch {epoch+1}/{EPOCHS}, CNN Distillation Loss: {loss:.4f}")
        
        # Plot the training curves for IntegrativeNet and CNN
        aggregator.plot_training_curves()
        
        # Print a message indicating the start of model evaluation
        print("Evaluating Model")
        # Log the message indicating the start of model evaluation
        logger.info("Evaluating Model")
        # Evaluate the CNN on the test loader
        metrics = aggregator.evaluate(test_loader, output_dir='Federative')
        # Print a header for the final evaluation metrics
        print("Final Evaluation Metrics:")
        # Log a header for the final evaluation metrics
        logger.info("Final Evaluation Metrics:")
        # Iterate through the metrics and print each one
        for metric, value in metrics.items():
            # Print the metric name and value
            print(f"{metric.capitalize()}: {value:.4f}")
            # Log the metric name and value
            logger.info(f"{metric.capitalize()}: {value:.4f}")
        
        # Create a DataFrame from the CNN metrics
        metrics_df = pd.DataFrame([metrics])
        # Create a new figure for the metrics table
        plt.figure(figsize=(10, 4))
        # Turn off the axis for a clean table display
        plt.axis('off')
        # Create a table from the metrics DataFrame
        plt.table(cellText=metrics_df.values, colLabels=metrics_df.columns, cellLoc='center', loc='center')
        # Set the title of the table
        plt.title('Model Performance Metrics')
        # Save the metrics table to a file
        plt.savefig('Federative/metrics_table.png')
        # Close the plot to free memory
        plt.close()
        
        # Create a new figure for a bar plot of metrics
        plt.figure(figsize=(8, 6))
        # Plot a bar chart of the metrics
        plt.bar(metrics.keys(), metrics.values(), color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
        # Set the title of the plot
        plt.title('Evaluation Metrics Comparison')
        # Set the y-axis label to 'Score'
        plt.ylabel('Score')
        # Set the y-axis limits to [0, 1]
        plt.ylim(0, 1)
        # Add text labels above each bar with the metric value
        for i, v in enumerate(metrics.values()):
            plt.text(i, v + 0.01, f'{v:.4f}', ha='center')
        # Save the metrics bar plot to a file
        plt.savefig('Federative/metrics_bar_plot.png')
        # Close the plot to free memory
        plt.close()
        
        # Plot the ROC curve for the CNN
        aggregator.plot_roc_curve(test_loader, filename='Federative/roc_curve.png')
        
        # Create a DataFrame from all models' metrics
        all_metrics_df = pd.DataFrame(metrics_store)
        # Append the CNN metrics to the DataFrame
        all_metrics_df = all_metrics_df._append(metrics, ignore_index=True)
        # Set the model name for the CNN metrics
        all_metrics_df.loc[len(all_metrics_df)-1, 'model'] = 'CNN'
        # Create a new figure for the metrics table
        plt.figure(figsize=(12, 6))
        # Turn off the axis for a clean table display
        plt.axis('off')
        # Create a table from the all models metrics DataFrame
        plt.table(cellText=all_metrics_df.values, colLabels=all_metrics_df.columns, cellLoc='center', loc='center')
        # Set the title of the table
        plt.title('Performance Metrics Comparison Across Models')
        # Save the metrics table to a file
        plt.savefig('Federative/all_models_metrics_table.png')
        # Close the plot to free memory
        plt.close()
        # Print a message indicating the table was saved
        print("Saved all models metrics table to Federative/all_models_metrics_table.png")
        # Log the message indicating the table was saved
        logger.info("Saved all models metrics table to Federative/all_models_metrics_table.png")
        
        # Print a message indicating pipeline completion
        print("Federated Learning Pipeline with Knowledge Distillation Completed")
        # Log the message indicating pipeline completion
        logger.info("Federated Learning Pipeline with Knowledge Distillation Completed")
    
    # Handle any exceptions that occur during the pipeline
    except Exception as e:
        # Create an error message with the exception details
        error_msg = f"An error occurred: {str(e)}\n{traceback.format_exc()}"
        # Print the error message
        print(error_msg)
        # Log the error message
        logger.error(error_msg)
        # Raise the exception to halt execution
        raise

# Check if the script is being run directly
if __name__ == "__main__":
    # Print a message indicating the main function is being executed
    print("Executing main function")
    # Log the message indicating the main function is being executed
    logger.info("Executing main function")
    # Call the main function to start the pipeline
    main()






































































































































































































































