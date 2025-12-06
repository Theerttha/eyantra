from ultralytics import YOLO
import torch
import numpy as np

def train_weed_detection_model():
    # Load a pretrained YOLO model (YOLOv8n is lightweight, use yolov8m or yolov8l for better accuracy)
    model = YOLO('yolov8n.pt')  
    
    # Train the model
    results = model.train(
        data='data.yaml',
        epochs=10,
        imgsz=640,
        batch=16,
        name='weed_detection',
        patience=50,  # early stopping patience
        save=True,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        plots=True
    )
    
    return model, results
#train model by uncommenting this line
#model, results = train_weed_detection_model()



def evaluate_model(model_path, data_yaml):
    """Evaluate model on test set with accuracy, precision, recall, and mAP"""
    # Load trained model
    model = YOLO(model_path)
    
    # Validate on test set
    print("Evaluating model on test set...")
    metrics = model.val(data=data_yaml, split='test')
    
    # Print overall metrics
    print("\n" + "="*50)
    print("OVERALL MODEL PERFORMANCE")
    print("="*50)
    print(f"mAP@50:     {metrics.box.map50:.4f}")
    print(f"mAP@50-95:  {metrics.box.map:.4f}")
    
    # Handle precision and recall (can be array or float)
    try:
        # If it's an array, get the mean
        if isinstance(metrics.box.p, np.ndarray):
            mean_precision = metrics.box.p.mean()
            mean_recall = metrics.box.r.mean()
        else:
            mean_precision = metrics.box.p
            mean_recall = metrics.box.r
        
        print(f"Precision:  {mean_precision:.4f}")
        print(f"Recall:     {mean_recall:.4f}")
        
        # Calculate Accuracy
        # Accuracy = (TP) / (TP + FP + FN)
        # Where: TP = Recall * Total_Positives, FP = (1-Precision) * Predictions, FN = (1-Recall) * Total_Positives
        # Simplified: Accuracy ≈ (Precision * Recall) / (Precision + Recall - Precision * Recall)
        
        # Method 1: Using Precision and Recall
        if mean_precision > 0 or mean_recall > 0:
            accuracy = (mean_precision * mean_recall) / (mean_precision + mean_recall - mean_precision * mean_recall + 1e-10)
            print(f"Accuracy:   {accuracy:.4f}")
        
        # Calculate F1 Score
        if mean_precision + mean_recall > 0:
            f1_score = 2 * (mean_precision * mean_recall) / (mean_precision + mean_recall)
            print(f"F1 Score:   {f1_score:.4f}")
            
    except Exception as e:
        print(f"Error calculating metrics: {e}")
    
    # Show per-class metrics if multiple classes
    try:
        if isinstance(metrics.box.p, np.ndarray) and len(metrics.box.p) > 1:
            print("\n" + "="*50)
            print("PER-CLASS METRICS")
            print("="*50)
            class_names = model.names
            print(f"{'Class':<15} | {'Precision':<10} | {'Recall':<10} | {'Accuracy':<10}")
            print("-" * 50)
            for i in range(len(metrics.box.p)):
                class_name = class_names.get(i, f"Class_{i}")
                p = metrics.box.p[i]
                r = metrics.box.r[i]
                acc = (p * r) / (p + r - p * r + 1e-10) if (p > 0 or r > 0) else 0
                print(f"{class_name:<15} | {p:<10.4f} | {r:<10.4f} | {acc:<10.4f}")
    except Exception as e:
        print(f"Could not display per-class metrics: {e}")
    
    print("="*50 + "\n")
    
    return metrics

# Evaluate by uncommenting this line, change model path accordingly if needed
metrics = evaluate_model('runs/detect/weed_detection6/weights/best.pt', 'data.yaml')