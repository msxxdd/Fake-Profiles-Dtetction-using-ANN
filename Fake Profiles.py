import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.datasets import make_classification
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

def create_sample_dataset():
    """
    Create a sample dataset for fake profile detection
    """
    print("Creating sample dataset...")
    
    # Generate synthetic data
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=8,
        n_redundant=2,
        n_clusters_per_class=1,
        random_state=42
    )
    
    # Create feature names
    feature_names = [
        'follower_count', 'following_count', 'posts_count', 
        'profile_pic_presence', 'bio_length', 'account_age_days',
        'verified_status', 'avg_likes_per_post', 'avg_comments_per_post',
        'posting_frequency'
    ]
    
    # Create DataFrame
    df = pd.DataFrame(X, columns=feature_names)
    df['label'] = y  # 1 for fake, 0 for real
    
    # Make data more realistic (scale to meaningful ranges)
    df['follower_count'] = np.abs(df['follower_count'] * 1000).astype(int)
    df['following_count'] = np.abs(df['following_count'] * 500).astype(int)
    df['posts_count'] = np.abs(df['posts_count'] * 100).astype(int)
    df['profile_pic_presence'] = (df['profile_pic_presence'] > 0).astype(int)
    df['bio_length'] = np.abs(df['bio_length'] * 50).astype(int)
    df['account_age_days'] = np.abs(df['account_age_days'] * 365).astype(int)
    df['verified_status'] = (df['verified_status'] > 1).astype(int)
    df['avg_likes_per_post'] = np.abs(df['avg_likes_per_post'] * 20)
    df['avg_comments_per_post'] = np.abs(df['avg_comments_per_post'] * 5)
    df['posting_frequency'] = np.abs(df['posting_frequency'])
    
    # Save to CSV
    df.to_csv('fake_profile_dataset.csv', index=False)
    print("Sample dataset created and saved as 'fake_profile_dataset.csv'")
    
    return df

def load_or_create_dataset():
    """Load existing dataset or create a new one"""
    try:
        data = pd.read_csv('fake_profile_dataset.csv')
        print("Loaded existing dataset")
    except FileNotFoundError:
        data = create_sample_dataset()
    
    return data

def preprocess_data(data):
    """Preprocess the data"""
    print("\nPreprocessing data...")
    
    # Features and labels
    X = data.drop('label', axis=1)
    y = data['label']
    
    print(f"Dataset shape: {data.shape}")
    print(f"Features: {list(X.columns)}")
    print(f"Class distribution:")
    print(f"Real profiles (0): {sum(y == 0)}")
    print(f"Fake profiles (1): {sum(y == 1)}")
    
    return X, y

def build_neural_network():
    """Build neural network model using scikit-learn"""
    print("\nBuilding Neural Network model...")
    
    # MLPClassifier (Multi-layer Perceptron) - Neural Network
    model = MLPClassifier(
        hidden_layer_sizes=(32, 16, 8),  # 3 hidden layers
        activation='relu',               # ReLU activation
        solver='adam',                   # Adam optimizer
        max_iter=500,                   # Maximum iterations
        random_state=42,                # For reproducibility
        early_stopping=True,            # Stop early if no improvement
        validation_fraction=0.1,        # 10% for validation
        n_iter_no_change=20            # Stop if no improvement for 20 iterations
    )
    
    print("Neural Network Architecture:")
    print("- Input layer: Based on number of features")
    print("- Hidden layer 1: 32 neurons (ReLU)")
    print("- Hidden layer 2: 16 neurons (ReLU)")
    print("- Hidden layer 3: 8 neurons (ReLU)")
    print("- Output layer: 2 neurons (for binary classification)")
    
    return model

def train_model(model, X_train, y_train):
    """Train the neural network model"""
    print("\nTraining neural network...")
    
    # Train the model
    model.fit(X_train, y_train)
    
    print(f"Training completed!")
    print(f"Number of iterations: {model.n_iter_}")
    print(f"Training score: {model.score(X_train, y_train):.4f}")
    
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluate the model and display results"""
    print("\nEvaluating model...")
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\nModel Performance:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred, 
                              target_names=['Real Profile', 'Fake Profile']))
    
    return y_pred, y_pred_proba

def plot_results(model, X_test, y_test, y_pred):
    """Plot confusion matrix and feature importance"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Real', 'Fake'], 
                yticklabels=['Real', 'Fake'], ax=axes[0])
    axes[0].set_title('Confusion Matrix')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')
    
    # Class distribution
    class_counts = pd.Series(y_test).value_counts()
    axes[1].bar(['Real Profiles', 'Fake Profiles'], class_counts.values, 
                color=['lightblue', 'lightcoral'])
    axes[1].set_title('Test Set Class Distribution')
    axes[1].set_ylabel('Count')
    
    # Loss curve (if available)
    if hasattr(model, 'loss_curve_'):
        axes[2].plot(model.loss_curve_)
        axes[2].set_title('Training Loss Curve')
        axes[2].set_xlabel('Iterations')
        axes[2].set_ylabel('Loss')
        axes[2].grid(True)
    else:
        axes[2].text(0.5, 0.5, 'Loss curve not available', 
                    ha='center', va='center', transform=axes[2].transAxes)
        axes[2].set_title('Training Progress')
    
    plt.tight_layout()
    plt.savefig('neural_network_results.png', dpi=300, bbox_inches='tight')
    plt.show()

def predict_new_profile(model, scaler, feature_values, feature_names):
    """Predict if a new profile is fake or real"""
    if len(feature_values) == len(feature_names):
        # Scale the features
        feature_values_scaled = scaler.transform([feature_values])
        
        # Make prediction
        prediction = model.predict(feature_values_scaled)[0]
        prediction_proba = model.predict_proba(feature_values_scaled)[0]
        
        print(f"\nPrediction for new profile:")
        print("-" * 30)
        for i, (name, value) in enumerate(zip(feature_names, feature_values)):
            print(f"{name}: {value}")
        
        print(f"\nPrediction: {'Fake' if prediction == 1 else 'Real'} Profile")
        print(f"Confidence - Real: {prediction_proba[0]:.4f}, Fake: {prediction_proba[1]:.4f}")
        
        return prediction, prediction_proba
    else:
        print(f"Error: Please provide exactly {len(feature_names)} feature values")
        return None, None

def main():
    """Main function to run the complete pipeline"""
    print("=== Fake Profile Detection using Neural Network ===\n")
    
    # Load or create dataset
    data = load_or_create_dataset()
    
    # Preprocess data
    X, y = preprocess_data(data)
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Training set size: {X_train_scaled.shape[0]}")
    print(f"Test set size: {X_test_scaled.shape[0]}")
    
    # Build and train model
    model = build_neural_network()
    trained_model = train_model(model, X_train_scaled, y_train)
    
    # Evaluate model
    y_pred, y_pred_proba = evaluate_model(trained_model, X_test_scaled, y_test)
    
    # Plot results
    plot_results(trained_model, X_test_scaled, y_test, y_pred)
    
    # Save the model and scaler
    joblib.dump(trained_model, 'fake_profile_neural_network.pkl')
    joblib.dump(scaler, 'feature_scaler.pkl')
    print("\nModel saved as 'fake_profile_neural_network.pkl'")
    print("Scaler saved as 'feature_scaler.pkl'")
    
    # Example prediction
    print("\n" + "="*60)
    print("Example: Predicting a new profile")
    print("="*60)
    
    # Example feature values
    example_profile = [
        50,     # follower_count
        200,    # following_count
        10,     # posts_count
        0,      # profile_pic_presence (0=no, 1=yes)
        5,      # bio_length
        30,     # account_age_days
        0,      # verified_status (0=not verified, 1=verified)
        2.5,    # avg_likes_per_post
        0.5,    # avg_comments_per_post
        0.1     # posting_frequency
    ]
    
    predict_new_profile(trained_model, scaler, example_profile, X.columns.tolist())
    
    return trained_model, scaler

if __name__ == "__main__":
    # Run the complete pipeline
    trained_model, fitted_scaler = main()
    
    print("\n" + "="*60)
    print("Training completed successfully!")
    print("Files created:")
    print("- fake_profile_dataset.csv (dataset)")
    print("- fake_profile_neural_network.pkl (trained model)")
    print("- feature_scaler.pkl (scaler)")
    print("- neural_network_results.png (visualization)")
    print("="*60)
    
    # Optional: Load and use saved model
    print("\nTo load the saved model later, use:")
    print("model = joblib.load('fake_profile_neural_network.pkl')")
    print("scaler = joblib.load('feature_scaler.pkl')")