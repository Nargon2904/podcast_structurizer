from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Загружаем маленькую модель для теста
model_name = "cointegrated/rubert-tiny2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=5)

# Текст для классификации
text = "В этом выпуске мы обсудим новые технологии и искусственный интеллект"

# Токенизация
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)

# Получение эмбеддингов
with torch.no_grad():
    outputs = model(**inputs)

print("!ruBERT загружен и работает!")
print(f"Форма выхода: {outputs.logits.shape}")