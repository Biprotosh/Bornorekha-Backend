
import cloudpickle

model_path = "models/bengali_authorship_model.pkl"

print("Loading trained model...")

with open(model_path, "rb") as f:
    artifacts = cloudpickle.load(f)

print("\nModel loaded successfully!")

for key, value in artifacts.items():
    print(f"{key}: {type(value)}")

print("\n--- FEATURE INFORMATION ---")

print("Expected model features:", artifacts["model"].n_features_in_)

print("Numeric columns:", len(artifacts["numeric_cols"]))
print("Stylometric features:", len(artifacts["stylometric_features"]))
print("Scale features:", len(artifacts["scale_features"]))
print("POS columns:", len(artifacts["pos_columns"]))

print("\nNumeric columns:")
print(artifacts["numeric_cols"])

print("\nStylometric features:")
print(artifacts["stylometric_features"])
print("\n--- TF-IDF DIMENSION CHECK ---")

word_count = len(artifacts["word_vectorizer"].get_feature_names_out())
char_count = len(artifacts["char_vectorizer"].get_feature_names_out())

print("Word TF-IDF features:", word_count)
print("Character TF-IDF features:", char_count)

total = len(artifacts["numeric_cols"]) + word_count + char_count

print("Total features:", total)
print("Expected features:", artifacts["model"].n_features_in_)
print("Dimensions match:", total == artifacts["model"].n_features_in_)