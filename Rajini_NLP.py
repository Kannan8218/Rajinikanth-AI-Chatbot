# ---------------------- Install NLTK Requirements ----------------------
import nltk
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('omw-1.4')

# ---------------------- Imports ----------------------
import json, os, re, pickle
import numpy as np
from collections import Counter
from nltk.tokenize.toktok import ToktokTokenizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, r2_score
from scipy.sparse import hstack
from keras.models import Sequential
from keras.layers import Dense, Dropout, BatchNormalization
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

# ---------------------- Google Drive Mount ----------------------
#from google.colab import drive
#drive.mount('/content/drive')

# ---------------------- Paths ----------------------
base_path = ""
os.makedirs(base_path, exist_ok=True)
json_path = base_path + "rajini_data.json"

# ---------------------- Load Data ----------------------
with open(json_path, encoding="utf-8") as f:
    data = json.load(f)

tokenizer = ToktokTokenizer()
corpus = []
labels = []

for intent in data["intents"]:
    tag = intent["tag"]
    for pattern in intent.get("patterns", []):
        s = pattern.strip().lower()
        s = re.sub(r'(.)\1{2,}', r'\1\1', s)  # normalize repeated letters
        s = re.sub(r'\s+', ' ', s)
        corpus.append(s)
        labels.append(tag)

# ---------------------- Encode Labels ----------------------
le = LabelEncoder()
y_int = le.fit_transform(labels)
num_classes = len(le.classes_)
print(f"Num intents: {num_classes}")

# ---------------------- Duplicate low-count classes ----------------------
counts = Counter(y_int)
for label_id, count in counts.items():
    if count < 2:
        idx = np.where(y_int == label_id)[0][0]
        corpus.append(corpus[idx])
        y_int = np.append(y_int, label_id)

# ---------------------- TF-IDF (Word + Char) ----------------------
word_vect = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), analyzer='word')
char_vect = TfidfVectorizer(max_features=2000, ngram_range=(3, 5), analyzer='char_wb')

X_word = word_vect.fit_transform(corpus)
X_char = char_vect.fit_transform(corpus)
X = hstack([X_word, X_char])

# Save vectorizers and encoder
pickle.dump(word_vect, open(base_path + "vectorizer_word.pkl", "wb"))
pickle.dump(char_vect, open(base_path + "vectorizer_char.pkl", "wb"))
pickle.dump(le, open(base_path + "label_encoder.pkl", "wb"))

# ---------------------- Train-Test Split ----------------------
X_train, X_val, y_train_int, y_val_int = train_test_split(
    X, y_int, test_size=0.2, random_state=42, stratify=y_int
)

# ---------------------- Class Weights ----------------------
classes = np.unique(y_train_int)
cw = compute_class_weight('balanced', classes=classes, y=y_train_int)
class_weight = {int(c): float(w) for c, w in zip(classes, cw)}
print("Class weight sample:", list(class_weight.items())[:6])

# Convert to dense
X_train_dense = X_train.toarray()
X_val_dense = X_val.toarray()

# ---------------------- Build Model ----------------------
model = Sequential([
    Dense(512, input_shape=(X_train_dense.shape[1],), activation='relu', kernel_regularizer='l2'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(256, activation='relu', kernel_regularizer='l2'),
    Dropout(0.4),
    Dense(num_classes, activation='softmax')
])

model.compile(loss='sparse_categorical_crossentropy',
              optimizer=Adam(learning_rate=5e-4),
              metrics=['accuracy'])

# ---------------------- Callbacks ----------------------
callbacks = [
    EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, verbose=1),
    ModelCheckpoint(base_path + "rajini_chatbot_best.h5", monitor='val_accuracy', save_best_only=True, verbose=1)
]

# ---------------------- Train Model ----------------------
history = model.fit(
    X_train_dense, y_train_int,
    validation_data=(X_val_dense, y_val_int),
    epochs=100,
    batch_size=16,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1
)

# ---------------------- Evaluate ----------------------
y_pred_prob = model.predict(X_val_dense)
y_pred = np.argmax(y_pred_prob, axis=1)

acc = accuracy_score(y_val_int, y_pred) * 100
prec = precision_score(y_val_int, y_pred, average='weighted') * 100
rec = recall_score(y_val_int, y_pred, average='weighted') * 100
f1 = f1_score(y_val_int, y_pred, average='weighted') * 100
r2 = r2_score(y_val_int, y_pred) * 100

print("\n📊 Metrics:")
print(f"Accuracy: {acc:.2f}%")
print(f"Precision (Weighted): {prec:.2f}%")
print(f"Recall (Weighted): {rec:.2f}%")
print(f"F1-Score (Weighted): {f1:.2f}%")
print(f"R² Score: {r2:.2f}%")

val_labels = np.unique(y_val_int)
print(classification_report(
    y_val_int,
    y_pred,
    labels=val_labels,
    target_names=le.classes_[val_labels],
    zero_division=0
))


cm = confusion_matrix(y_val_int, y_pred)
print("\n📉 Confusion Matrix Shape:", cm.shape)

# Save final model
model.save(base_path + "rajini_chatbot_model.h5")
print(f"\n✅ Model and vectorizers saved to {base_path}")
