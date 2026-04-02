from typing import Dict

class TopicClassifier:
    """Классификатор тем на основе rule-based"""
    
    def __init__(self):
        # Расширенный словарь для подкаста про игры
        self.topics_map = {
            'вступление': [
                'здравствуйте', 'привет', 'добро пожаловать', 'сегодня', 'выпуск',
                'дорогие зрители', 'дорогие слушатели'
            ],
            'реклама_спонсоры': [
                'спонсор', 'патреон', 'бусти', 'поддерживает', 'благодарим',
                'ссылка', 'промокод', 'магазин', 'скидка', 'проценты', 'приобрести'
            ],
            'игры_обзоры': [
                'игра', 'игры', 'metal eden', 'chronos', 'elden ring', 'dark souls',
                'wolfenstein', 'little nightmares', 'геймплей', 'прохождение',
                'сюжет', 'механика', 'геймдизайн'
            ],
            'магазины_скидки': [
                'стим', 'steam', 'купить', 'рубли', 'скидка', 'процентов',
                'предзаказ', 'preorder', 'акция', 'бонус', 'оплачивать'
            ],
            'юмор_шутки': [
                'шутка', 'смешно', 'прикольно', 'юмор', 'стёб', 'фанфакт',
                'забавно', 'смеялся', 'улыбнуло'
            ],
            'заключение': [
                'спасибо', 'до свидания', 'на этом', 'заканчиваем', 'подписывайтесь',
                'всего хорошего', 'пока-пока'
            ]
        }
    
    def classify(self, text: str) -> Dict:
        """Классификация через rule-based"""
        text_lower = text.lower()
        
        # Считаем совпадения для каждой темы
        scores = {}
        for topic, keywords in self.topics_map.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    score += 1
            if score > 0:
                scores[topic] = score
        
        # Если есть совпадения — выбираем тему с максимальным счетом
        if scores:
            best_topic = max(scores, key=scores.get)
            confidence = min(0.5 + scores[best_topic] * 0.1, 0.95)
            return {
                'topic': best_topic,
                'confidence': confidence,
                'method': 'rule-based',
                'matched_keywords': scores[best_topic]
            }
        
        # Если нет совпадений — "другое"
        return {
            'topic': 'другое',
            'confidence': 0.3,
            'method': 'rule-based'
        }