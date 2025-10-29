import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPTokenizer, CLIPProcessor
from PIL import Image
import os
from tqdm import tqdm
import numpy as np
import pandas as pd
import shap

# ==========================
# CONFIG
# ==========================
DATA_DIR = "."
DESCRIPTIONS_CSV = os.path.join(DATA_DIR, "descriptions.csv")

OUTPUT_CSV = "clip_shap_roar_comparison_results_cifar5.csv"
MASKED_CAPTIONS_PATH = "./masked_captions_train_cifar5.json"
MODEL_ORIGINAL_PATH = "./clip_model_original_cifar5"
MODEL_ROAR_PATH = "./clip_model_roar_cifar5"
MASKED_VAL_CAPTIONS_PATH = "./masked_captions_val_cifar5.json"

BATCH_SIZE = 8
EPOCHS = 2
LR = 5e-6
SIMILARITY_THRESH = 0.30
USE_TOP_K = True
TOP_K = 5
TRAIN_SAMPLES = 100  # Number of training samples
VAL_SAMPLES = 100    # Number of validation samples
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
# LOAD CIFAR-5 DATASET
# ==========================
print("\n📦 Loading CIFAR-5 dataset...")
# Load CSV without headers: [image_name, description, class, random_number]
df = pd.read_csv(DESCRIPTIONS_CSV, header=None, names=['image_name', 'description', 'class', 'random_number'])

# Keep only description and class columns
df = df[['image_name', 'description', 'class']]
print(f"✅ Loaded {len(df)} samples from CIFAR-5")
print(f"📊 Classes: {df['class'].unique().tolist()}")
print(f"📊 Number of classes: {df['class'].nunique()}")

# Get unique class labels
class_labels = sorted(df['class'].unique().tolist())
object_labels = class_labels
print(f"Number of classes in CIFAR-5: {len(object_labels)}")

# Precompute class embeddings
print("🔹 Computing text embeddings for all CIFAR-5 classes...")
class_prompts = [f"a photo of a {label}" for label in object_labels]

# Split dataset into train and validation
# First shuffle the data
df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Take first TRAIN_SAMPLES for training and next VAL_SAMPLES for validation
train_df = df_shuffled[:TRAIN_SAMPLES].reset_index(drop=True)
val_df = df_shuffled[TRAIN_SAMPLES:TRAIN_SAMPLES+VAL_SAMPLES].reset_index(drop=True)

print(f"📊 Training samples: {len(train_df)}")
print(f"📊 Validation samples: {len(val_df)}")

# ==========================
# TRAINING DATASET CLASS
# ==========================
class CIFAR5CaptionDataset(Dataset):
    def __init__(self, dataframe, tokenizer, use_masked=False):
        """
        dataframe: pandas DataFrame with columns [image_name, description, class]
        """
        self.df = dataframe
        self.tokenizer = tokenizer
        self.use_masked = use_masked

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        caption = row['description']
        
        # Tokenize caption
        inputs = self.tokenizer(caption, padding='max_length', max_length=77, truncation=True, return_tensors="pt")
        
        return {
            'input_ids': inputs['input_ids'].squeeze(0),
            'attention_mask': inputs['attention_mask'].squeeze(0),
            'idx': idx
        }

def collate_fn(batch):
    batch = [x for x in batch if x is not None]
    if len(batch) == 0:
        return None
    
    input_ids = torch.stack([x['input_ids'] for x in batch])
    attention_mask = torch.stack([x['attention_mask'] for x in batch])
    indices = [x['idx'] for x in batch]
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'indices': indices
    }

# ==========================
# SHAP FOR TEXT INTERPRETATION
# ==========================
def get_clip_prediction_function(model, class_embeddings, object_labels):
    """Create prediction function for SHAP"""
    def predict_fn(texts):
        """
        texts: list of strings
        returns: array of shape (n_samples, n_classes) with similarity scores
        """
        with torch.no_grad():
            inputs = tokenizer(list(texts), padding=True, truncation=True, return_tensors="pt")
            inputs = {k: v for k, v in inputs.items()}
            text_embeddings = model.get_text_features(**inputs)
            text_embeddings = text_embeddings / text_embeddings.norm(dim=-1, keepdim=True)
            
            # Compute similarities with all classes
            similarities = torch.matmul(text_embeddings, class_embeddings.T)
            return similarities.cpu().numpy()
    
    return predict_fn

def mask_top_words_shap(caption, shap_values, top_percent=0.3):
    """
    Mask top_percent most important words based on SHAP values
    Replace important words with [MASK] token
    """
    words = caption.split()
    if len(words) == 0:
        return caption
    
    # Get absolute SHAP values (importance regardless of direction)
    word_importance = np.abs(shap_values)
    
    # Determine how many words to mask
    n_mask = max(1, int(len(words) * top_percent))
    
    # Get indices of top important words
    top_indices = np.argsort(word_importance)[-n_mask:]
    
    # Mask those words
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
    """Get predicted class names from captions using CLIP"""
    with torch.no_grad():
        caption_inputs = tokenizer(captions, padding=True, return_tensors="pt", truncation=True)
        caption_inputs = {k: v for k, v in caption_inputs.items()}
        caption_embeddings = model.get_text_features(**caption_inputs)
        caption_embeddings = caption_embeddings / caption_embeddings.norm(dim=-1, keepdim=True)
        caption_embedding = caption_embeddings.mean(dim=0, keepdim=True)

    similarities = torch.matmul(caption_embedding, class_embeddings.T)
    similarities = similarities.squeeze(0).cpu().numpy()

    # Get top prediction
    top_idx = np.argmax(similarities)
    pred_class_name = object_labels[top_idx]
    
    return pred_class_name

def fine_tune_clip_text_only(train_loader, model_save_path, model_name_str):
    """Fine-tune CLIP text encoder only"""
    print(f"\n🚀 Fine-tuning {model_name_str} (text encoder only)...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    
    # Freeze vision encoder
    for param in model.vision_model.parameters():
        param.requires_grad = False
    
    optimizer = torch.optim.AdamW(model.text_model.parameters(), lr=LR)
    model.train()

    # Precompute class embeddings for contrastive loss
    with torch.no_grad():
        class_inputs = tokenizer(class_prompts, padding=True, return_tensors="pt")
        class_inputs = {k: v for k, v in class_inputs.items()}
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

            # Get text embeddings
            text_features = model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            
            # Contrastive loss: maximize similarity with class embeddings
            logits = torch.matmul(text_features, class_text_features.T) * model.logit_scale.exp()
            
            # Create pseudo labels (top-k classes as positive)
            with torch.no_grad():
                _, top_indices = logits.topk(k=min(3, len(object_labels)), dim=1)
            
            # Simple cross-entropy with top predictions as targets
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

def evaluate_clip_model(model, dataframe, model_name_str, masked_caption_dict=None):
    """Evaluate CLIP model on validation set using accuracy.
       If masked_caption_dict is provided (keys = index), use those captions instead.
    """
    print(f"\n🔹 Evaluating {model_name_str}...")
    model.eval()
    
    # Compute class embeddings with current model
    with torch.no_grad():
        class_inputs = tokenizer(class_prompts, padding=True, return_tensors="pt")
        class_embeddings = model.get_text_features(**class_inputs)
        class_embeddings = class_embeddings / class_embeddings.norm(dim=-1, keepdim=True)
    
    correct = 0
    total = 0
    results = []
    
    for idx, row in tqdm(dataframe.iterrows(), total=len(dataframe), desc=f"Evaluating {model_name_str}"):
        # Choose caption: masked if provided, else original description
        if masked_caption_dict is not None and idx in masked_caption_dict:
            caption = masked_caption_dict[idx]
        else:
            caption = row['description']
        
        gt_class = row['class']
        
        # Get prediction (pass a list with single caption)
        pred_class = get_predictions_clip(model, [caption], class_embeddings, object_labels)
        
        # Calculate accuracy
        is_correct = (pred_class == gt_class)
        if is_correct:
            correct += 1
        total += 1
        
        results.append({
            "image_name": row['image_name'],
            "description": caption,
            "predicted_class": pred_class,
            "ground_truth_class": gt_class,
            "correct": int(is_correct)
        })
    
    accuracy = correct / total if total > 0 else 0
    print(f"✅ {model_name_str} Accuracy: {accuracy*100:.2f}%")
    
    return accuracy, results

# ==========================
# PREPARE CAPTION DICTIONARIES
# ==========================
print("\n📝 Preparing caption datasets...")
original_captions = {}
for idx, row in train_df.iterrows():
    original_captions[idx] = row['description']

validation_captions = {}
for idx, row in val_df.iterrows():
    validation_captions[idx] = row['description']

print(f"✅ Prepared {len(original_captions)} captions for training")
print(f"✅ Prepared {len(validation_captions)} captions for validation")

# ==========================
# STEP 1A: GENERATE MASKED TRAIN CAPTIONS USING SHAP
# ==========================
print("\n" + "="*60)
print("STEP 1A: Generating SHAP values and masking train captions")
print("="*60)

shap_model = CLIPModel.from_pretrained(model_name)
shap_model.eval()

# Precompute class embeddings
with torch.no_grad():
    class_inputs = tokenizer(class_prompts, padding=True, return_tensors="pt")
    class_inputs = {k: v for k, v in class_inputs.items()}
    class_embeddings_shap = shap_model.get_text_features(**class_inputs)
    class_embeddings_shap = class_embeddings_shap / class_embeddings_shap.norm(dim=-1, keepdim=True)

# Prediction function
predict_fn = get_clip_prediction_function(shap_model, class_embeddings_shap, object_labels)

# Proper masker
masker = shap.maskers.Text(tokenizer)
explainer = shap.Explainer(predict_fn, masker)

masked_captions = {}
masked_count = 0
print("🔹 Computing SHAP values and masking train captions...")

for idx, caption in tqdm(original_captions.items(), desc="Masking train captions"):
    try:
        shap_values = explainer([caption])
        shap_vals = shap_values.values[0]
        word_importance = np.max(np.abs(shap_vals), axis=1)
        masked_caption = mask_top_words_shap(caption, word_importance, TOP_WORDS_PERCENT)
        masked_captions[idx] = masked_caption
        masked_count += 1
    except Exception as e:
        print(f"⚠️ Error processing caption for idx {idx}: {e}")
        masked_captions[idx] = caption

print(f"✅ Generated {masked_count} masked train captions")

# Save masked captions
import json
with open(MASKED_CAPTIONS_PATH, 'w') as f:
    json.dump({str(k): v for k, v in masked_captions.items()}, f, indent=2)
print(f"💾 Saved masked train captions to {MASKED_CAPTIONS_PATH}")

# ==========================
# STEP 1B: GENERATE MASKED VALIDATION CAPTIONS USING SHAP
# ==========================
print("\n" + "="*60)
print("STEP 1B: Generating SHAP values and masking validation captions")
print("="*60)

val_shap_model = CLIPModel.from_pretrained(model_name)
val_shap_model.eval()

# Precompute class embeddings
with torch.no_grad():
    class_inputs_val = tokenizer(class_prompts, padding=True, return_tensors="pt")
    class_inputs_val = {k: v for k, v in class_inputs_val.items()}
    class_embeddings_val = val_shap_model.get_text_features(**class_inputs_val)
    class_embeddings_val = class_embeddings_val / class_embeddings_val.norm(dim=-1, keepdim=True)

# Prediction function
predict_fn_val = get_clip_prediction_function(val_shap_model, class_embeddings_val, object_labels)

# Proper masker
masker_val = shap.maskers.Text(tokenizer)
explainer_val = shap.Explainer(predict_fn_val, masker_val)

masked_val_captions = {}
val_masked_count = 0
print("🔹 Computing SHAP values and masking validation captions...")

for idx, caption in tqdm(validation_captions.items(), desc="Masking validation captions"):
    try:
        shap_values_val = explainer_val([caption])
        shap_vals_val = shap_values_val.values[0]
        word_importance_val = np.max(np.abs(shap_vals_val), axis=1)
        masked_caption_val = mask_top_words_shap(caption, word_importance_val, TOP_WORDS_PERCENT)
        masked_val_captions[idx] = masked_caption_val
        val_masked_count += 1
    except Exception as e:
        print(f"⚠️ Error processing validation caption for idx {idx}: {e}")
        masked_val_captions[idx] = caption

print(f"✅ Generated {val_masked_count} masked validation captions")

# Save masked captions
with open(MASKED_VAL_CAPTIONS_PATH, 'w') as f:
    json.dump({str(k): v for k, v in masked_val_captions.items()}, f, indent=2)
print(f"💾 Saved masked validation captions to {MASKED_VAL_CAPTIONS_PATH}")

# Clean up SHAP model
del shap_model, explainer, class_embeddings_shap, val_shap_model, explainer_val, class_embeddings_val
torch.cuda.empty_cache()

# ==========================
# STEP 2: FINE-TUNE ON ORIGINAL CAPTIONS
# ==========================
print("\n" + "="*60)
print("STEP 2: Fine-tuning on ORIGINAL captions")
print("="*60)

train_dataset_original = CIFAR5CaptionDataset(train_df, tokenizer, use_masked=False)
train_loader_original = DataLoader(train_dataset_original, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

model_original = fine_tune_clip_text_only(train_loader_original, MODEL_ORIGINAL_PATH, "Original CLIP Model")

# ==========================
# STEP 3: CREATE MASKED TRAIN DATAFRAME AND FINE-TUNE
# ==========================
print("\n" + "="*60)
print("STEP 3: Fine-tuning on MASKED captions (ROAR)")
print("="*60)

# Create a new dataframe with masked descriptions
train_df_masked = train_df.copy()
train_df_masked['description'] = train_df_masked.index.map(masked_captions)

train_dataset_roar = CIFAR5CaptionDataset(train_df_masked, tokenizer, use_masked=True)
train_loader_roar = DataLoader(train_dataset_roar, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

model_roar = fine_tune_clip_text_only(train_loader_roar, MODEL_ROAR_PATH, "ROAR CLIP Model")

# ==========================
# STEP 4: EVALUATE BOTH MODELS
# ==========================
print("\n" + "="*60)
print("STEP 4: Evaluating both models on validation set")
print("="*60)

# Evaluate original model on original validation captions (baseline)
accuracy_original, results_original = evaluate_clip_model(
    model_original, val_df, "Original CLIP Model"
)

# Evaluate ROAR model on masked validation captions (true ROAR evaluation)
accuracy_roar, results_roar = evaluate_clip_model(
    model_roar, val_df, "ROAR CLIP Model (Masked Val)", masked_caption_dict=masked_val_captions
)

# ==========================
# STEP 5: COMPARE RESULTS
# ==========================
print("\n" + "="*60)
print("📊 FINAL SHAP-ROAR COMPARISON RESULTS")
print("="*60)

roar_degradation = accuracy_original - accuracy_roar
roar_degradation_percent = (roar_degradation / accuracy_original * 100) if accuracy_original > 0 else 0

print(f"\n✅ Original CLIP Model Accuracy: {accuracy_original*100:.2f}%")
print(f"✅ ROAR CLIP Model Accuracy: {accuracy_roar*100:.2f}%")
print(f"\n🎯 ROAR Degradation: {roar_degradation*100:.2f}%")
print(f"🎯 ROAR Degradation (relative): {roar_degradation_percent:.2f}%")
print(f"\n📊 Interpretation:")
print(f"   - Higher degradation = Better explanation quality")
print(f"   - SHAP {'accurately' if roar_degradation_percent > 20 else 'somewhat'} identifies important words")
print(f"   - Masking top {TOP_WORDS_PERCENT*100:.0f}% important words causes {roar_degradation_percent:.1f}% performance drop")

# ==========================
# SAVE DETAILED RESULTS
# ==========================
combined_results = []
for res_orig, res_roar in zip(results_original, results_roar):
    # Compute faithfulness score
    faithfulness_score = 0.0
    if res_orig["correct"] == 1:
        faithfulness_score = float(res_orig["correct"] - res_roar["correct"])
    
    # Get index from val_df
    img_name = res_orig["image_name"]
    idx = val_df[val_df['image_name'] == img_name].index[0]
    masked_caption = masked_val_captions.get(idx, "")
    
    combined_results.append({
        "image_name": img_name,
        "original_description": res_orig["description"],
        "masked_description": masked_caption,
        "ground_truth_class": res_orig["ground_truth_class"],
        "original_model_prediction": res_orig["predicted_class"],
        "roar_model_prediction": res_roar["predicted_class"],
        "original_model_correct": res_orig["correct"],
        "roar_model_correct": res_roar["correct"],
        "faithfulness_score": faithfulness_score
    })

df_results = pd.DataFrame(combined_results)
df_results.to_csv(OUTPUT_CSV, index=False)
print(f"\n📈 Average Faithfulness Score: {np.mean([r['faithfulness_score'] for r in combined_results]):.3f}")
print(f"\n📁 Saved detailed comparison to {OUTPUT_CSV}")
print(f"📁 Masked captions saved to {MASKED_CAPTIONS_PATH}")
print(f"📁 Original model saved to {MODEL_ORIGINAL_PATH}/")
print(f"📁 ROAR model saved to {MODEL_ROAR_PATH}/")