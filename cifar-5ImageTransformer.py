import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import DetrFeatureExtractor, DetrForObjectDetection, DetrConfig
from PIL import Image
from tqdm import tqdm
import os
import numpy as np
import pandas as pd
import cv2
import json
from sklearn.model_selection import train_test_split

# ==========================
# CONFIG
# ==========================
DATA_DIR = "./CIFAR-5 classwise Images"  # Root folder containing 5 class subfolders
OUTPUT_CSV = "detr_roar_results_cifar5.csv"
MASKED_TRAIN_DIR = "./masked_train_images"
MODEL_ORIGINAL_PATH = "./model_original"
MODEL_ROAR_PATH = "./model_roar"
MASKED_VAL_DIR = "./masked_val_images"

BATCH_SIZE = 2
EPOCHS = 2
LR = 1e-5
CONF_THRESH = 0.3
TRAIN_SPLIT = 0.8
TOP_HEATMAP_PERCENT = 0.2

os.makedirs(MASKED_TRAIN_DIR, exist_ok=True)
os.makedirs(MODEL_ORIGINAL_PATH, exist_ok=True)
os.makedirs(MODEL_ROAR_PATH, exist_ok=True)
os.makedirs(MASKED_VAL_DIR, exist_ok=True)

# ==========================
# LOAD DATASET FROM FOLDERS
# ==========================
def load_cifar5_dataset(data_dir):
    """Load images and labels from class folders"""
    image_data = []
    class_names = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}
    
    print(f"\n📂 Found classes: {class_names}")
    
    for class_name in class_names:
        class_path = os.path.join(data_dir, class_name)
        for img_name in os.listdir(class_path):
            if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_data.append({
                    'path': os.path.join(class_path, img_name),
                    'label': class_to_idx[class_name],
                    'class_name': class_name,
                    'filename': img_name
                })
    
    return image_data, class_names, class_to_idx

print("\n📦 Loading CIFAR-5 dataset...")
all_image_data, class_names, class_to_idx = load_cifar5_dataset(DATA_DIR)
num_classes = len(class_names)
idx_to_class = {v: k for k, v in class_to_idx.items()}

print(f"📊 Total images: {len(all_image_data)}")
print(f"📊 Number of classes: {num_classes}")

# Split into train and validation
labels_for_split = [item['label'] for item in all_image_data]
train_data, val_data = train_test_split(
    all_image_data, 
    train_size=TRAIN_SPLIT, 
    stratify=labels_for_split, 
    random_state=42
)

# Limit to 100 images each for training and validation
train_data = train_data[:10]
val_data = val_data[:10]

print(f"📊 Training images: {len(train_data)}")
print(f"📊 Validation images: {len(val_data)}")

# ==========================
# LOAD MODEL + FEATURE EXTRACTOR
# ==========================
model_name = "facebook/detr-resnet-50"
feature_extractor = DetrFeatureExtractor.from_pretrained(model_name)
config = DetrConfig.from_pretrained(model_name)

# Update config for CIFAR-5 classes
config.num_labels = num_classes
id2label = {i: class_names[i] for i in range(num_classes)}
config.id2label = id2label

# ==========================
# TRAINING DATASET CLASS
# ==========================
class CIFAR5Dataset(torch.utils.data.Dataset):
    def __init__(self, image_data, feature_extractor, use_masked=False, masked_dir=None):
        self.image_data = image_data
        self.feature_extractor = feature_extractor
        self.use_masked = use_masked
        self.masked_dir = masked_dir

    def __len__(self):
        return len(self.image_data)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        
        img_path = os.path.join(
            self.masked_dir if self.use_masked and self.masked_dir else self.img_dir,
            f"masked_{img_info['file_name']}" if self.use_masked else img_info["file_name"]
        )
        if not os.path.exists(img_path):
            return None
        
        image = Image.open(img_path).convert("RGB")

        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns = self.coco.loadAnns(ann_ids)

        boxes, labels = [], []
        for ann in anns:
            bbox = ann["bbox"]
            boxes.append([bbox[0], bbox[1], bbox[0] + bbox[2], bbox[1] + bbox[3]])
            labels.append(ann["category_id"])

        if not boxes:
            return None

        encoding = self.feature_extractor(images=image, annotations={"boxes": boxes, "labels": labels}, return_tensors="pt")
        pixel_values = encoding["pixel_values"].squeeze()
        labels = encoding["labels"][0]
        return pixel_values, labels

def collate_fn(batch):
    batch = [x for x in batch if x is not None]
    if not batch:
        return [], []
    return tuple(zip(*batch))

# ==========================
# GRAD-CAM for DETR (WORKING VERSION)
# ==========================
class DETRGradCAM:
    def __init__(self, model):
        self.model = model
        self.gradients = None
        self.activations = None
        
        # Hook to the last ResNet layer in DETR backbone
        target_layer = self.model.model.backbone.conv_encoder.model.layer4[-1]
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)
    
    def save_activation(self, module, input, output):
        self.activations = output.detach()
    
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, class_idx, inputs):
        self.model.zero_grad()
        outputs = self.model(**inputs)
        
        logits = outputs.logits[0]
        target_scores = logits[:, class_idx].sum()
        
        target_scores.backward(retain_graph=True)
        
        gradients = self.gradients[0]
        activations = self.activations[0]
        weights = gradients.mean(dim=(1, 2), keepdim=True)
        cam = (weights * activations).sum(dim=0)
        cam = F.relu(cam)
        cam = cam.detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-10)
        return cam

# ==========================
# UTILITY FUNCTIONS
# ==========================
def mask_top_heatmap_pixels(image, heatmap, top_percent=0.2):
    heatmap_resized = cv2.resize(heatmap, (image.width, image.height))
    img_np = np.array(image).astype(np.float32) / 255.0
    thresh = np.percentile(heatmap_resized.flatten(), 100 * (1 - top_percent))
    mask = heatmap_resized >= thresh
    img_np[mask] = 0.5
    return Image.fromarray((img_np * 255).astype(np.uint8))

def get_predictions(model, inputs, conf_thresh=0.7):
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits[0]
    probs = logits.softmax(-1)
    scores, pred_labels = probs.max(-1)
    keep = scores > conf_thresh
    pred_labels_filtered = pred_labels[keep]
    return [
        id2label[int(l.item())]
        for l in pred_labels_filtered
        if int(l.item()) < num_classes
    ]

def fine_tune_model(train_loader, model_save_path, model_name_str):
    print(f"\n🚀 Fine-tuning {model_name_str}...")
    model = DetrForObjectDetection.from_pretrained(model_name)
    # Update model config for CIFAR-5
    model.config.num_labels = num_classes
    model.class_labels_classifier = torch.nn.Linear(model.class_labels_classifier.in_features, num_classes + 1)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    model.train()

    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        batch_count = 0
        for pixel_values, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            if not pixel_values:
                continue
            pixel_values = torch.stack(pixel_values)
            labels = [{k: v for k, v in t.items()} for t in labels]
            outputs = model(pixel_values=pixel_values, labels=labels)
            loss = outputs.loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            batch_count += 1
        print(f"✅ Epoch {epoch+1} | Avg Loss: {epoch_loss / max(batch_count,1):.4f}")

    print(f"💾 Saving model to {model_save_path}...")
    model.save_pretrained(model_save_path)
    feature_extractor.save_pretrained(model_save_path)
    return model

def evaluate_model(model, val_data, model_name_str, use_masked=False, masked_dir=None):
    print(f"\n🔹 Evaluating {model_name_str}...")
    model.eval()
    correct = 0
    total = 0
    results = []
    
    for item in tqdm(val_data, desc=f"Evaluating {model_name_str}"):
        img_path = item['path']
        true_label = item['label']
        true_class = item['class_name']
        img_name = item['filename']
        
        # Handle masked images
        if use_masked and masked_dir:
            masked_path = os.path.join(masked_dir, f"masked_{img_name}")
            if os.path.exists(masked_path):
                img_path = masked_path
        
        if not os.path.exists(img_path):
            continue
            
        image = Image.open(img_path).convert("RGB")
        inputs = feature_extractor(images=image, return_tensors="pt")
        pred_class_names = get_predictions(model, inputs, CONF_THRESH)
        
        # Get most confident prediction
        pred_class = pred_class_names[0] if pred_class_names else "no_detection"
        is_correct = (pred_class == true_class)
        
        if is_correct:
            correct += 1
        total += 1
        
        results.append({
            "image_name": img_name,
            "predicted_class": pred_class,
            "ground_truth_class": true_class,
            "correct": is_correct
        })
    
    accuracy = (correct / total * 100) if total > 0 else 0
    print(f"✅ {model_name_str} Accuracy: {accuracy:.2f}%")
    return accuracy, results

# ==========================
# STEP 1: GENERATE MASKED TRAINING SET
# ==========================
print("\n" + "="*60)
print("STEP 1: Generating Grad-CAM and masking training images")
print("="*60)

gradcam_model = DetrForObjectDetection.from_pretrained(model_name)
gradcam_model.config.num_labels = num_classes
gradcam_model.class_labels_classifier = torch.nn.Linear(
    gradcam_model.class_labels_classifier.in_features, 
    num_classes + 1
)
gradcam_model.eval()
gradcam = DETRGradCAM(gradcam_model)

masked_count = 0
no_predictions = 0
cam_generation_errors = 0

for item in tqdm(train_data, desc="Generating masked images"):
    img_path = item['path']
    img_name = item['filename']
    label = item['label']
    
    if not os.path.exists(img_path):
        continue
    
    image = Image.open(img_path).convert("RGB")
    inputs = feature_extractor(images=image, return_tensors="pt")
    
    # Get predictions
    pred_class_names = get_predictions(gradcam_model, inputs, CONF_THRESH)
    
    # If no predictions, save original image
    if not pred_class_names:
        image.save(os.path.join(MASKED_TRAIN_DIR, f"masked_{img_name}"))
        no_predictions += 1
        continue
    
    # Generate combined heatmap
    try:
        # CRITICAL FIX: Run forward pass first to populate activations
        with torch.no_grad():
            _ = gradcam_model(**inputs)
        
        # Check if activations were captured
        if gradcam.activations is None:
            print(f"\n⚠️ No activations for {img_name}")
            image.save(os.path.join(MASKED_TRAIN_DIR, f"masked_{img_name}"))
            cam_generation_errors += 1
            continue
        
        combined_heatmap = np.zeros(gradcam.activations.shape[-2:])
        
        for cls_name in pred_class_names:
            cls_idx = [k for k, v in id2label.items() if v == cls_name]
            if cls_idx:
                cam = gradcam.generate_cam(cls_idx[0], inputs)
                combined_heatmap += cam
        
        combined_heatmap /= max(len(pred_class_names), 1)
        
        # Create masked image
        masked_image = mask_top_heatmap_pixels(image, combined_heatmap, TOP_HEATMAP_PERCENT)
        masked_image.save(os.path.join(MASKED_TRAIN_DIR, f"masked_{img_name}"))
        masked_count += 1
        
    except Exception as e:
        if cam_generation_errors == 0:  # Print first error only
            print(f"\n❌ Error processing {img_name}: {e}")
        cam_generation_errors += 1
        # Save original as fallback
        image.save(os.path.join(MASKED_TRAIN_DIR, f"masked_{img_name}"))

print(f"\n✅ Successfully generated {masked_count} masked training images")
print(f"📊 Images with no predictions: {no_predictions}")
print(f"⚠️ CAM generation errors: {cam_generation_errors}")

del gradcam_model, gradcam
torch.cuda.empty_cache()

# ==========================
# STEP 1B: GENERATE MASKED VALIDATION SET
# ==========================
print("\n" + "="*60)
print("STEP 1B: Generating Grad-CAM and masking validation images")
print("="*60)

gradcam_model_val = DetrForObjectDetection.from_pretrained(model_name)
gradcam_model_val.config.num_labels = num_classes
gradcam_model_val.class_labels_classifier = torch.nn.Linear(
    gradcam_model_val.class_labels_classifier.in_features, 
    num_classes + 1
)
gradcam_model_val.eval()
gradcam_val = DETRGradCAM(gradcam_model_val)

masked_val_count = 0
no_pred_val = 0
cam_val_errors = 0

for item in tqdm(val_data, desc="Generating masked validation images"):
    img_path = item['path']
    img_name = item['filename']

    if not os.path.exists(img_path):
        continue

    image = Image.open(img_path).convert("RGB")
    inputs = feature_extractor(images=image, return_tensors="pt")

    # Get predictions
    pred_class_names = get_predictions(gradcam_model_val, inputs, CONF_THRESH)

    # If no predictions, save original image
    if not pred_class_names:
        image.save(os.path.join(MASKED_VAL_DIR, f"masked_{img_name}"))
        no_pred_val += 1
        continue

    try:
        with torch.no_grad():
            _ = gradcam_model_val(**inputs)

        if gradcam_val.activations is None:
            print(f"\n⚠️ No activations for {img_name}")
            image.save(os.path.join(MASKED_VAL_DIR, f"masked_{img_name}"))
            cam_val_errors += 1
            continue

        combined_heatmap = np.zeros(gradcam_val.activations.shape[-2:])
        for cls_name in pred_class_names:
            cls_idx = [k for k, v in id2label.items() if v == cls_name]
            if cls_idx:
                cam = gradcam_val.generate_cam(cls_idx[0], inputs)
                combined_heatmap += cam

        combined_heatmap /= max(len(pred_class_names), 1)
        masked_image = mask_top_heatmap_pixels(image, combined_heatmap, TOP_HEATMAP_PERCENT)
        masked_image.save(os.path.join(MASKED_VAL_DIR, f"masked_{img_name}"))
        masked_val_count += 1

    except Exception as e:
        if cam_val_errors == 0:
            print(f"\n❌ Error processing {img_name}: {e}")
        cam_val_errors += 1
        image.save(os.path.join(MASKED_VAL_DIR, f"masked_{img_name}"))

print(f"\n✅ Successfully generated {masked_val_count} masked validation images")
print(f"📊 Images with no predictions: {no_pred_val}")
print(f"⚠️ CAM generation errors: {cam_val_errors}")

del gradcam_model_val, gradcam_val
torch.cuda.empty_cache()

# ==========================
# STEP 2: FINE-TUNE ON ORIGINAL AND MASKED DATA
# ==========================
train_dataset_original = CIFAR5Dataset(train_data, feature_extractor)
train_loader_original = DataLoader(train_dataset_original, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
model_original = fine_tune_model(train_loader_original, MODEL_ORIGINAL_PATH, "Original Model")

train_dataset_roar = CIFAR5Dataset(train_data, feature_extractor, use_masked=True, masked_dir=MASKED_TRAIN_DIR)
train_loader_roar = DataLoader(train_dataset_roar, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
model_roar = fine_tune_model(train_loader_roar, MODEL_ROAR_PATH, "ROAR Model")

# ==========================
# STEP 3: EVALUATE
# ==========================
acc_original, results_original = evaluate_model(model_original, val_data, "Original Model")
acc_roar, results_roar = evaluate_model(
    model_roar, val_data, "ROAR Model (Masked Val)", use_masked=True, masked_dir=MASKED_VAL_DIR
)

roar_degradation = acc_original - acc_roar
roar_percent = (roar_degradation / acc_original * 100) if acc_original > 0 else 0

print("\n" + "="*60)
print("📊 FINAL ROAR COMPARISON RESULTS")
print("="*60)
print(f"✅ Original Model Accuracy: {acc_original:.2f}%")
print(f"✅ ROAR Model Accuracy: {acc_roar:.2f}%")
print(f"🎯 ROAR Degradation: {roar_degradation:.2f}% ({roar_percent:.2f}%)")
print(f"💡 Interpretation: Higher degradation → better explanation quality")

# ==========================
# STEP 4: Combine Results and Compute Faithfulness
# ==========================
print("\n" + "="*60)
print("STEP 4: Combining results and computing faithfulness scores")
print("="*60)

combined_results = []
for res_orig, res_roar in zip(results_original, results_roar):
    faithfulness_score = 0.0
    if res_orig["correct"]:
        faithfulness_score = 1.0 if not res_roar["correct"] else 0.0

    combined_results.append({
        "image_name": res_orig["image_name"],
        "ground_truth_class": res_orig["ground_truth_class"],
        "original_model_prediction": res_orig["predicted_class"],
        "roar_model_prediction": res_roar["predicted_class"],
        "original_model_correct": res_orig["correct"],
        "roar_model_correct": res_roar["correct"],
        "faithfulness_score": round(faithfulness_score, 4)
    })

df_combined = pd.DataFrame(combined_results)
df_combined.to_csv(OUTPUT_CSV, index=False)

mean_faithfulness = df_combined["faithfulness_score"].mean()
print(f"\n✅ Combined results saved to {OUTPUT_CSV}")
print(f"📊 Mean Faithfulness Score: {mean_faithfulness:.4f}")
