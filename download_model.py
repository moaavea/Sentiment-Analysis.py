from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "distilbert-base-uncased-finetuned-sst-2-english"

print("Downloading model... (zyada time lag sakta hai)")

tokenizer = AutoTokenizer.from_pretrained(model_name, timeout=600)
model = AutoModelForSequenceClassification.from_pretrained(model_name, timeout=600)

model.save_pretrained("./model")
tokenizer.save_pretrained("./model")

print("Model saved in ./model folder ✅")
