import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPTokenizer, CLIPProcessor
from pycocotools.coco import COCO
from PIL import Image
import os
from tqdm import tqdm
import numpy as np
import pandas as pd
import shap
import json
import gc

# ==========================
# CONFIG
# ==========================
DATA_DIR = "./data/coco"
TRAIN_IMG_DIR = os.path.join(DATA_DIR, "train2017")
VAL_IMG_DIR = os.path.join(DATA_DIR, "val2017")
TRAIN_CAP_ANNOT_PATH = os.path.join(DATA_DIR, "annotations/captions_train2017.json")
VAL_CAP_ANNOT_PATH = os.path.join(DATA_DIR, "annotations/captions_val2017.json")
OBJ_ANNOT_PATH = os.path.join(DATA_DIR, "annotations/instances_val2017.json")
TRAIN_OBJ_ANNOT_PATH = os.path.join(DATA_DIR, "annotations/instances_train2017.json")

OUTPUT_CSV = "clip_shap_roar_comparison_results.csv"
MASKED_CAPTIONS_PATH = "./masked_captions_train.json"
MODEL_ORIGINAL_PATH = "./clip_model_original"
MODEL_ROAR_PATH = "./clip_model_roar"
MASKED_VAL_CAPTIONS_PATH = "./masked_captions_val.json"

BATCH_SIZE = 8
EPOCHS = 2
LR = 5e-6
SIMILARITY_THRESH = 0.30
USE_TOP_K = True
TOP_K = 5
TRAIN_SUBSET = 100  # Reduce this for faster testing (e.g., 20)
MAX_VAL_IMAGES = 100  # Reduce this for faster testing (e.g., 20)
TOP_WORDS_PERCENT = 0.3  # Mask top 30% most important words

os.makedirs(MODEL_ORIGINAL_PATH, exist_ok=True)
os.makedirs(MODEL_ROAR_PATH, exist_ok=True)

# ==========================
# LOAD MODEL & TOKENIZER
# ==========================
model_name = "openai/clip-vit-base-patch32"
tokenizer = CLIPTokenizer.from_pretrained(model_name)
processor = CLIPProcessor.from_pretrained(model_name)

# ==========================
# LOAD COCO DATASETS (EARLY)
# ==========================
print("\n📦 Loading COCO datasets...")
coco_caps_train = COCO(TRAIN_CAP_ANNOT_PATH)
coco_objs_train = COCO(TRAIN_OBJ_ANNOT_PATH)
coco_caps_val = COCO(VAL_CAP_ANNOT_PATH)
coco_objs_val = COCO(OBJ_ANNOT_PATH)

# Get COCO object categories
coco_categories = coco_objs_train.loadCats(coco_objs_train.getCatIds())
object_labels = [cat['name'] for cat in coco_categories]
print(f"Number of classes in COCO: {len(object_labels)}")

# Precompute class prompts
class_prompts = [f"a photo of a {label}" for label in object_labels]

train_img_ids = coco_caps_train.getImgIds()[:TRAIN_SUBSET]
val_img_ids = coco_caps_val.getImgIds()[:MAX_VAL_IMAGES]

print(f"📊 Training images: {len(train_img_ids)}")
print(f"📊 Validation images: {len(val_img_ids)}")

# ==========================
# TRAINING DATASET CLASS
# ==========================
class COCOCaptionDataset(Dataset):
    def __init__(self, caption_dict, tokenizer):
        """caption_dict: {img_id: list_of_captions}"""
        self.data = []
        for img_id, captions in caption_dict.items():
            # Add each caption as a separate training sample
            for caption in captions:
                self.data.append((img_id, caption))
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_id, caption = self.data[idx]
        
        inputs = self.tokenizer(caption, padding='max_length', max_length=77, 
                                truncation=True, return_tensors="pt")
        
        return {
            'input_ids': inputs['input_ids'].squeeze(0),
            'attention_mask': inputs['attention_mask'].squeeze(0),
            'img_id': img_id
        }

def collate_fn(batch):
    batch = [x for x in batch if x is not None]
    if len(batch) == 0:
        return None
    
    input_ids = torch.stack([x['input_ids'] for x in batch])
    attention_mask = torch.stack([x['attention_mask'] for x in batch])
    img_ids = [x['img_id'] for x in batch]
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'img_ids': img_ids
    }

# ==========================
# SHAP FOR TEXT INTERPRETATION
# ==========================
def get_clip_prediction_function(model, class_embeddings, object_labels):
    """Create prediction function for SHAP"""
    def predict_fn(texts):
        with torch.no_grad():
            inputs = tokenizer(list(texts), padding=True, truncation=True, return_tensors="pt")
            text_embeddings = model.get_text_features(**inputs)
            text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
            similarities = torch.matmul(text_embeddings, class_embeddings.T)
            return similarities.cpu().numpy()
    return predict_fn

def mask_top_words_shap(caption, shap_values, top_percent=0.3):
    """Mask top_percent most important words based on SHAP values"""
    words = caption.split()
    if len(words) == 0:
        return caption
    
    word_importance = np.abs(shap_values)
    n_mask = max(1, int(len(words) * top_percent))
    top_indices = np.argsort(word_importance)[-n_mask:]
    
    masked_words = []
    for i, word in enumerate(words):
        if i in top_indices:
            masked_words.append("[MASK]")
        else:
            masked_words.append(word)
    
    return " ".join(masked_words)

# ==========================
# UTILITY FUNCTIONS
# ==========================
def get_predictions_clip(model, captions, class_embeddings, object_labels):
    """Get predicted class names from multiple captions using CLIP
    
    Args:
        model: CLIP model
        captions: list of caption strings
        class_embeddings: precomputed class embeddings
        object_labels: list of class names
        
    Returns:
        list of predicted class names (strings)
    """
    with torch.no_grad():
        caption_inputs = tokenizer(captions, padding=True, return_tensors="pt", truncation=True)
        caption_embeddings = model.get_text_features(**caption_inputs)
        caption_embeddings = caption_embeddings / caption_embeddings.norm(dim=-1, keepdim=True)
        # Average embeddings from all captions
        caption_embedding = caption_embeddings.mean(dim=0, keepdim=True)

    similarities = torch.matmul(caption_embedding, class_embeddings.T)
    similarities = similarities.squeeze(0).cpu().numpy()

    if USE_TOP_K:
        top_k_indices = np.argsort(similarities)[-TOP_K:][::-1]
        pred_class_names = [object_labels[i] for i in top_k_indices if similarities[i] > 0.15]
    else:
        pred_indices = np.where(similarities > SIMILARITY_THRESH)[0]
        pred_class_names = [object_labels[i] for i in pred_indices]
    
    return pred_class_names

def fine_tune_clip_text_only(train_loader, model_save_path, model_name_str):
    """Fine-tune CLIP text encoder only"""
    print(f"\n🚀 Fine-tuning {model_name_str} (text encoder only)...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    
    # Freeze vision encoder
    for param in model.vision_model.parameters():
        param.requires_grad = False
    
    optimizer = torch.optim.AdamW(model.text_model.parameters(), lr=LR)
    model.train()

    # Precompute class embeddings
    with torch.no_grad():
        class_inputs = tokenizer(class_prompts, padding=True, return_tensors="pt")
        class_text_features = model.get_text_features(**class_inputs)
        class_text_features = class_text_features / class_text_features.norm(dim=-1, keepdim=True)

    for epoch in range(EPOCHS):
        epoch_loss = 0.0
        batch_count = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            if batch is None:
                continue
            
            input_ids = batch['input_ids']
            attention_mask = batch['attention_mask']

            text_features = model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            logits = torch.matmul(text_features, class_text_features.T) * model.logit_scale.exp()
            
            with torch.no_grad():
                _, top_indices = logits.topk(k=3, dim=1)
            
            loss = F.cross_entropy(logits, top_indices[:, 0])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batch_count += 1

        avg_loss = epoch_loss / batch_count if batch_count > 0 else 0
        print(f"✅ Epoch {epoch+1} | Avg Loss: {avg_loss:.4f}")

    print(f"💾 Saving model to {model_save_path}...")
    model.save_pretrained(model_save_path)
    tokenizer.save_pretrained(model_save_path)
    
    return model

def evaluate_clip_model(model, coco_caps, coco_objs, val_img_ids, caption_dict, model_name_str):
    """Evaluate CLIP model on validation set using provided captions
    
    Args:
        caption_dict: {img_id: list_of_captions} - must match val_img_ids
    """
    print(f"\n🔹 Evaluating {model_name_str}...")
    model.eval()
    
    # Compute class embeddings
    with torch.no_grad():
        class_inputs = tokenizer(class_prompts, padding=True, return_tensors="pt")
        class_embeddings = model.get_text_features(**class_inputs)
        class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
    
    all_ious = []
    results = []
    
    for img_id in tqdm(val_img_ids, desc=f"Evaluating {model_name_str}"):
        # Use provided captions (list)
        if img_id not in caption_dict:
            continue
        captions = caption_dict[img_id]
        
        if not captions or len(captions) == 0:
            continue
        
        # Get predictions using all captions
        pred_class_names = get_predictions_clip(model, captions, class_embeddings, object_labels)

        # Ground truth
        ann_ids = coco_objs.getAnnIds(imgIds=img_id)
        anns = coco_objs.loadAnns(ann_ids)
        gt_class_names = [coco_objs.loadCats(ann['category_id'])[0]['name'] for ann in anns]
        
        if len(gt_class_names) == 0:
            continue
        
        # Calculate IoU
        gt_unique = set(gt_class_names)
        pred_unique = set(pred_class_names)
        
        if len(pred_class_names) > 0:
            iou = len(gt_unique.intersection(pred_unique)) / len(gt_unique.union(pred_unique))
            all_ious.append(iou)
            matches = len(gt_unique.intersection(pred_unique))
        else:
            iou = 0
            matches = 0
        
        img_info = coco_objs.loadImgs(img_id)[0]
        
        # Store concatenated captions for CSV output
        concat_captions = " | ".join(captions)
        
        results.append({
            "img_id": img_id,
            "image_name": img_info['file_name'],
            "captions": concat_captions,
            "predicted_classes": ",".join(sorted(pred_unique)),
            "ground_truth_classes": ",".join(sorted(gt_unique)),
            "num_correct_classes": matches,
            "num_unique_gt_classes": len(gt_unique),
            "iou": iou
        })
    
    mean_iou = np.mean(all_ious) if all_ious else 0
    print(f"✅ {model_name_str} Mean IoU: {mean_iou*100:.2f}%")
    
    return mean_iou, results

# ==========================
# PREPARE CAPTION DATASETS (ALL 5 CAPTIONS)
# ==========================
print("\n📝 Preparing caption datasets (using all 5 captions)...")
original_captions = {}
validation_captions = {}

# Training captions - get ALL captions (typically 5 per image)
for img_id in train_img_ids:
    cap_anns = coco_caps_train.loadAnns(coco_caps_train.getAnnIds(imgIds=img_id))
    if len(cap_anns) > 0:
        original_captions[img_id] = [ann['caption'] for ann in cap_anns]

# Validation captions - get ALL captions (typically 5 per image)
for img_id in val_img_ids:
    cap_anns = coco_caps_val.loadAnns(coco_caps_val.getAnnIds(imgIds=img_id))
    if len(cap_anns) > 0:
        validation_captions[img_id] = [ann['caption'] for ann in cap_anns]

total_train_captions = sum(len(caps) for caps in original_captions.values())
total_val_captions = sum(len(caps) for caps in validation_captions.values())

print(f"✅ Prepared {len(original_captions)} training images with {total_train_captions} total captions")
print(f"✅ Prepared {len(validation_captions)} validation images with {total_val_captions} total captions")

# ==========================
# STEP 1A: GENERATE MASKED TRAIN CAPTIONS
# ==========================
print("\n" + "="*60)
print("STEP 1A: Masking train captions with SHAP")
print("="*60)

# Check if already exists
if os.path.exists(MASKED_CAPTIONS_PATH):
    print(f"📂 Loading existing masked captions from {MASKED_CAPTIONS_PATH}")
    with open(MASKED_CAPTIONS_PATH, 'r') as f:
        masked_captions_raw = json.load(f)
        # Convert to format: {img_id: [list of captions]}
        masked_captions = {}
        for k, v in masked_captions_raw.items():
            img_id = int(k)
            if isinstance(v, list):
                masked_captions[img_id] = v
            else:
                masked_captions[img_id] = [v]  # Handle old format
else:
    print("🔹 Computing SHAP values for all train captions (this will take a while)...")
    shap_model = CLIPModel.from_pretrained(model_name)
    shap_model.eval()

    with torch.no_grad():
        class_inputs = tokenizer(class_prompts, padding=True, return_tensors="pt")
        class_embeddings_shap = shap_model.get_text_features(**class_inputs)
        class_embeddings_shap = class_embeddings_shap / class_embeddings_shap.norm(dim=-1, keepdim=True)

    predict_fn = get_clip_prediction_function(shap_model, class_embeddings_shap, object_labels)
    masker = shap.maskers.Text(tokenizer)
    explainer = shap.Explainer(predict_fn, masker)

    masked_captions = {}
    for img_id, captions in tqdm(original_captions.items(), desc="Masking train captions"):
        masked_captions[img_id] = []
        for caption in captions:
            try:
                shap_values = explainer([caption])
                shap_vals = shap_values.values[0]
                word_importance = np.max(np.abs(shap_vals), axis=1)
                masked_caption = mask_top_words_shap(caption, word_importance, TOP_WORDS_PERCENT)
                masked_captions[img_id].append(masked_caption)
            except Exception as e:
                print(f"⚠️ Error on img_id {img_id}, caption '{caption[:50]}...': {e}")
                masked_captions[img_id].append(caption)

    with open(MASKED_CAPTIONS_PATH, 'w') as f:
        json.dump({str(k): v for k, v in masked_captions.items()}, f, indent=2)
    print(f"💾 Saved to {MASKED_CAPTIONS_PATH}")

    del shap_model, explainer, class_embeddings_shap
    gc.collect()

total_masked_train = sum(len(caps) for caps in masked_captions.values())
print(f"✅ Generated {total_masked_train} masked train captions for {len(masked_captions)} images")

# ==========================
# STEP 1B: GENERATE MASKED VALIDATION CAPTIONS
# ==========================
print("\n" + "="*60)
print("STEP 1B: Masking validation captions with SHAP")
print("="*60)

if os.path.exists(MASKED_VAL_CAPTIONS_PATH):
    print(f"📂 Loading existing masked val captions from {MASKED_VAL_CAPTIONS_PATH}")
    with open(MASKED_VAL_CAPTIONS_PATH, 'r') as f:
        masked_val_captions_raw = json.load(f)
        # Convert to format: {img_id: [list of captions]}
        masked_val_captions = {}
        for k, v in masked_val_captions_raw.items():
            img_id = int(k)
            if isinstance(v, list):
                masked_val_captions[img_id] = v
            else:
                masked_val_captions[img_id] = [v]  # Handle old format
else:
    print("🔹 Computing SHAP values for all validation captions (this will take a while)...")
    val_shap_model = CLIPModel.from_pretrained(model_name)
    val_shap_model.eval()

    with torch.no_grad():
        class_inputs_val = tokenizer(class_prompts, padding=True, return_tensors="pt")
        class_embeddings_val = val_shap_model.get_text_features(**class_inputs_val)
        class_embeddings_val = class_embeddings_val / class_embeddings_val.norm(dim=-1, keepdim=True)

    predict_fn_val = get_clip_prediction_function(val_shap_model, class_embeddings_val, object_labels)
    masker_val = shap.maskers.Text(tokenizer)
    explainer_val = shap.Explainer(predict_fn_val, masker_val)

    masked_val_captions = {}
    for img_id, captions in tqdm(validation_captions.items(), desc="Masking val captions"):
        masked_val_captions[img_id] = []
        for caption in captions:
            try:
                shap_values_val = explainer_val([caption])
                shap_vals_val = shap_values_val.values[0]
                word_importance_val = np.max(np.abs(shap_vals_val), axis=1)
                masked_caption_val = mask_top_words_shap(caption, word_importance_val, TOP_WORDS_PERCENT)
                masked_val_captions[img_id].append(masked_caption_val)
            except Exception as e:
                print(f"⚠️ Error on img_id {img_id}, caption '{caption[:50]}...': {e}")
                masked_val_captions[img_id].append(caption)

    with open(MASKED_VAL_CAPTIONS_PATH, 'w') as f:
        json.dump({str(k): v for k, v in masked_val_captions.items()}, f, indent=2)
    print(f"💾 Saved to {MASKED_VAL_CAPTIONS_PATH}")

    del val_shap_model, explainer_val, class_embeddings_val
    gc.collect()

total_masked_val = sum(len(caps) for caps in masked_val_captions.values())
print(f"✅ Generated {total_masked_val} masked val captions for {len(masked_val_captions)} images")

# ==========================
# STEP 2: FINE-TUNE ON ORIGINAL CAPTIONS
# ==========================
print("\n" + "="*60)
print("STEP 2: Fine-tuning on ORIGINAL captions")
print("="*60)

train_dataset_original = COCOCaptionDataset(original_captions, tokenizer)
train_loader_original = DataLoader(train_dataset_original, batch_size=BATCH_SIZE, 
                                   shuffle=True, collate_fn=collate_fn)

print(f"📊 Training with {len(train_dataset_original)} caption samples")

model_original = fine_tune_clip_text_only(train_loader_original, MODEL_ORIGINAL_PATH, 
                                          "Original CLIP Model")

# ==========================
# STEP 3: FINE-TUNE ON MASKED CAPTIONS
# ==========================
print("\n" + "="*60)
print("STEP 3: Fine-tuning on MASKED captions (ROAR)")
print("="*60)

train_dataset_roar = COCOCaptionDataset(masked_captions, tokenizer)
train_loader_roar = DataLoader(train_dataset_roar, batch_size=BATCH_SIZE, 
                               shuffle=True, collate_fn=collate_fn)

print(f"📊 Training with {len(train_dataset_roar)} masked caption samples")

model_roar = fine_tune_clip_text_only(train_loader_roar, MODEL_ROAR_PATH, 
                                      "ROAR CLIP Model")

# ==========================
# STEP 4: EVALUATE BOTH MODELS
# ==========================
print("\n" + "="*60)
print("STEP 4: Evaluating both models")
print("="*60)

# Evaluate on ORIGINAL captions
mean_iou_original, results_original = evaluate_clip_model(
    model_original, coco_caps_val, coco_objs_val, val_img_ids, 
    validation_captions, "Original Model (Original Captions)"
)

# Evaluate on MASKED captions
mean_iou_roar, results_roar = evaluate_clip_model(
    model_roar, coco_caps_val, coco_objs_val, val_img_ids, 
    masked_val_captions, "ROAR Model (Masked Captions)"
)

# ==========================
# STEP 5: COMPARE RESULTS
# ==========================
print("\n" + "="*60)
print("📊 FINAL SHAP-ROAR COMPARISON")
print("="*60)

roar_degradation = mean_iou_original - mean_iou_roar
roar_degradation_percent = (roar_degradation / mean_iou_original * 100) if mean_iou_original > 0 else 0

print(f"\n✅ Original Model Mean IoU: {mean_iou_original*100:.2f}%")
print(f"✅ ROAR Model Mean IoU: {mean_iou_roar*100:.2f}%")
print(f"\n🎯 ROAR Degradation: {roar_degradation*100:.2f}%")
print(f"🎯 ROAR Degradation (relative): {roar_degradation_percent:.2f}%")
print(f"\n📊 Interpretation:")
print(f"   - Higher degradation = Better explanation quality")
print(f"   - SHAP {'accurately' if roar_degradation_percent > 20 else 'somewhat'} identifies important words")
print(f"   - Masking top {TOP_WORDS_PERCENT*100:.0f}% words causes {roar_degradation_percent:.1f}% drop")

# ==========================
# SAVE DETAILED RESULTS
# ==========================
# Create lookup for results by img_id
results_orig_dict = {r['img_id']: r for r in results_original}
results_roar_dict = {r['img_id']: r for r in results_roar}

combined_results = []
for img_id in val_img_ids:
    if img_id not in results_orig_dict or img_id not in results_roar_dict:
        continue
        
    res_orig = results_orig_dict[img_id]
    res_roar = results_roar_dict[img_id]
    
    faithfulness_score = 0.0
    if res_orig["iou"] > 0:
        faithfulness_score = (res_orig["iou"] - res_roar["iou"]) / res_orig["iou"]

    # Get original and masked captions
    orig_caps = " | ".join(validation_captions.get(img_id, []))
    masked_caps = " | ".join(masked_val_captions.get(img_id, []))

    combined_results.append({
        "img_id": img_id,
        "image_name": res_orig["image_name"],
        "original_captions": orig_caps,
        "masked_captions": masked_caps,
        "ground_truth_classes": res_orig["ground_truth_classes"],
        "original_model_predictions": res_orig["predicted_classes"],
        "roar_model_predictions": res_roar["predicted_classes"],
        "original_model_iou": res_orig["iou"],
        "roar_model_iou": res_roar["iou"],
        "faithfulness_score": faithfulness_score
    })

df = pd.DataFrame(combined_results)
df.to_csv(OUTPUT_CSV, index=False)

avg_faithfulness = np.mean([r['faithfulness_score'] for r in combined_results]) if combined_results else 0
print(f"\n📈 Average Faithfulness Score: {avg_faithfulness:.3f}")
print(f"\n📁 Results saved to {OUTPUT_CSV}")
print(f"📁 Models saved to {MODEL_ORIGINAL_PATH}/ and {MODEL_ROAR_PATH}/")