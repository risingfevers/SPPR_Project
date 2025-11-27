import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import confusion_matrix, classification_report

# Загрузка данных
def load_data(filename):
    # Читаем CSV с заголовком
    df = pd.read_csv(filename)
    
    # Если столбцы называются иначе, переименуем их
    df.columns = ['timestamp', 'buy', 'sell']
    
    # Преобразуем timestamp, игнорируя ошибки
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    
    # Удаляем строки с некорректными датами
    df = df.dropna(subset=['timestamp'])
    
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df

# Создание фичей и целевых переменных
def create_features(df, window_size=10):
    features = []
    targets = []
    
    for i in range(window_size, len(df)):
        # Цены за окно
        buy_prices = df['buy'].iloc[i-window_size:i].values
        sell_prices = df['sell'].iloc[i-window_size:i].values
        
        # Вычисляем фичи
        current_buy = df['buy'].iloc[i]
        current_sell = df['sell'].iloc[i]
        
        # Процентные изменения
        buy_change = [(buy_prices[j] - buy_prices[j-1]) / buy_prices[j-1] for j in range(1, len(buy_prices))]
        sell_change = [(sell_prices[j] - sell_prices[j-1]) / sell_prices[j-1] for j in range(1, len(sell_prices))]
        
        # Спред (разница между покупкой и продажей)
        spread = current_buy - current_sell
        spread_ratio = spread / current_sell
        
        # Средние значения
        buy_mean = np.mean(buy_prices)
        sell_mean = np.mean(sell_prices)
        
        # Волатильность
        buy_volatility = np.std(buy_prices) / buy_mean
        sell_volatility = np.std(sell_prices) / sell_mean
        
        # Тренды
        buy_trend = (buy_prices[-1] - buy_prices[0]) / buy_prices[0]
        sell_trend = (sell_prices[-1] - sell_prices[0]) / sell_prices[0]
        
        # Собираем все фичи
        feature_vector = [
            current_buy, current_sell, spread, spread_ratio,
            buy_mean, sell_mean, buy_volatility, sell_volatility,
            buy_trend, sell_trend,
            *buy_change[-5:],  # последние 5 изменений покупки
            *sell_change[-5:]  # последние 5 изменений продажи
        ]
        
        # Заполняем NaN значения
        feature_vector = [0 if np.isnan(x) else x for x in feature_vector]
        
        # Определяем целевую переменную (действие)
        future_buy = df['buy'].iloc[i+1] if i < len(df)-1 else current_buy
        future_sell = df['sell'].iloc[i+1] if i < len(df)-1 else current_sell
        
        # Логика принятия решений
        action = determine_action(current_buy, current_sell, future_buy, future_sell)
        
        features.append(feature_vector)
        targets.append(action)
    
    return np.array(features), np.array(targets)

def determine_action(current_buy, current_sell, future_buy, future_sell):
    """
    Определяем действие на основе будущих цен
    0 - HOLD (держать)
    1 - BUY (покупать) 
    2 - SELL (продавать)
    """
    # Процент изменения цены покупки
    buy_change = (future_buy - current_buy) / current_buy
    sell_change = (future_sell - current_sell) / current_sell
    
    # Спред текущий и будущий
    current_spread = current_buy - current_sell
    future_spread = future_buy - future_sell
    
    # Если цена покупки сильно вырастет - продавать выгодно
    if buy_change > 0.02:  # если рост больше 2%
        return 2  # SELL
    
    # Если цена продажи упадет - покупать выгодно
    elif sell_change < -0.01:  # если падение больше 1%
        return 1  # BUY
    
    # Если спред уменьшается - может быть хорошая возможность
    elif future_spread < current_spread * 0.9:
        return 1  # BUY
    
    else:
        return 0  # HOLD

# Создание и обучение модели
def create_model(input_shape, num_classes=3):
    model = keras.Sequential([
        layers.Dense(64, activation='relu', input_shape=(input_shape,)),
        layers.Dropout(0.3),
        layers.Dense(32, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(16, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def predict_single_price(model, scaler, current_buy, current_sell, recent_prices):
    """
    Предсказание для одной новой точки данных
    current_buy: текущая цена покупки
    current_sell: текущая цена продажи  
    recent_prices: список последних цен [[buy1, sell1], [buy2, sell2], ...]
    """
    # Создаем фичи аналогично create_features
    buy_prices = [price[0] for price in recent_prices]
    sell_prices = [price[1] for price in recent_prices]
    
    # Вычисляем фичи (упрощенная версия)
    buy_change = [(buy_prices[j] - buy_prices[j-1]) / buy_prices[j-1] for j in range(1, len(buy_prices))]
    sell_change = [(sell_prices[j] - sell_prices[j-1]) / sell_prices[j-1] for j in range(1, len(sell_prices))]
    
    spread = current_buy - current_sell
    spread_ratio = spread / current_sell
    
    buy_mean = np.mean(buy_prices)
    sell_mean = np.mean(sell_prices)
    buy_volatility = np.std(buy_prices) / buy_mean
    sell_volatility = np.std(sell_prices) / sell_mean
    buy_trend = (buy_prices[-1] - buy_prices[0]) / buy_prices[0]
    sell_trend = (sell_prices[-1] - sell_prices[0]) / sell_prices[0]
    
    feature_vector = [
        current_buy, current_sell, spread, spread_ratio,
        buy_mean, sell_mean, buy_volatility, sell_volatility,
        buy_trend, sell_trend,
        *buy_change[-5:], *sell_change[-5:]
    ]
    
    # Заполняем NaN значения
    feature_vector = [0 if np.isnan(x) else x for x in feature_vector]
    
    # Масштабируем и предсказываем
    features_scaled = scaler.transform([feature_vector])
    prediction = model.predict(features_scaled, verbose=0)
    action = np.argmax(prediction[0])
    confidence = np.max(prediction[0])
    
    action_names = ['HOLD', 'BUY', 'SELL']
    return action_names[action], confidence

def interactive_prediction():
    """Интерактивный режим предсказаний"""
    try:
        # Загружаем модель и scaler
        model = keras.models.load_model('trading_model.h5')
        scaler = joblib.load('scaler.pkl')
        
        print("\n" + "="*50)
        print("🤖 ИНТЕРАКТИВНЫЙ РЕЖИМ ПРЕДСКАЗАНИЙ")
        print("="*50)
        
        while True:
            print("\n--- Введите данные для предсказания ---")
            try:
                current_buy = float(input("Текущая цена покупки: "))
                current_sell = float(input("Текущая цена продажи: "))
                
                print("\nВведите исторические данные (минимум 5 точек):")
                print("Формат: цена_покупки цена_продажи (через пробел)")
                print("Введите 'stop' чтобы закончить ввод")
                
                recent_data = []
                i = 1
                while len(recent_data) < 15:  # максимум 15 точек
                    user_input = input(f"Точка {i}: ")
                    if user_input.lower() == 'stop':
                        if len(recent_data) >= 5:  # минимум 5 точек
                            break
                        else:
                            print("Нужно минимум 5 точек данных!")
                            continue
                    
                    try:
                        buy, sell = map(float, user_input.split())
                        recent_data.append([buy, sell])
                        i += 1
                        print(f"✅ Добавлено: buy={buy:,} sell={sell:,}")
                    except:
                        print("❌ Ошибка формата! Используйте: 95000000 90000000")
                
                # Делаем предсказание
                action, confidence = predict_single_price(model, scaler, current_buy, current_sell, recent_data)
                
                print("\n" + "🎯" * 20)
                print(f"РЕЗУЛЬТАТ ПРЕДСКАЗАНИЯ:")
                print(f"📊 Действие: {action}")
                print(f"💪 Уверенность: {confidence:.1%}")
                
                if action == 'BUY':
                    if confidence > 0.7:
                        print("🚀 СИЛЬНЫЙ СИГНАЛ ПОКУПКИ!")
                    elif confidence > 0.5:
                        print("✅ УМЕРЕННЫЙ СИГНАЛ ПОКУПКИ")
                    else:
                        print("⚠️  СЛАБЫЙ СИГНАЛ ПОКУПКИ")
                elif action == 'SELL':
                    if confidence > 0.7:
                        print("🚀 СИЛЬНЫЙ СИГНАЛ ПРОДАЖИ!")
                    elif confidence > 0.5:
                        print("✅ УМЕРЕННЫЙ СИГНАЛ ПРОДАЖИ")
                    else:
                        print("⚠️  СЛАБЫЙ СИГНАЛ ПРОДАЖИ")
                else:
                    if confidence > 0.7:
                        print("💤 СИЛЬНЫЙ СИГНАЛ УДЕРЖАНИЯ")
                    else:
                        print("⚖️  РЫНОК НЕОПРЕДЕЛЕН")
                
                print("🎯" * 20)
                
                # Спрашиваем продолжить или выйти
                cont = input("\nПродолжить? (y/n): ").lower()
                if cont != 'y':
                    print("👋 Выход из режима предсказаний")
                    break
                    
            except ValueError:
                print("❌ Ошибка ввода! Используйте числа.")
            except Exception as e:
                print(f"❌ Ошибка: {e}")
                
    except FileNotFoundError:
        print("❌ Модель не найдена! Сначала обучите модель.")
    except Exception as e:
        print(f"❌ Ошибка загрузки модели: {e}")

# Основная функция
def main():
    # Загрузка данных
    df = load_data('hypixel_skyblock_data.csv')
    
    # Создание фичей
    print("Создание фичей...")
    features, targets = create_features(df, window_size=15)
    
    print(f"Размерность фичей: {features.shape}")
    print(f"Распределение целевых переменных: {np.unique(targets, return_counts=True)}")
    
    # Разделение на train/test
    X_train, X_test, y_train, y_test = train_test_split(
        features, targets, test_size=0.2, random_state=42, shuffle=False
    )
    
    # Масштабирование данных
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Создание модели
    model = create_model(X_train_scaled.shape[1])
    
    # Обучение
    print("Обучение модели...")
    history = model.fit(
        X_train_scaled, y_train,
        epochs=100,
        batch_size=32,
        validation_data=(X_test_scaled, y_test),
        verbose=1
    )
    
    # Оценка модели
    test_loss, test_accuracy = model.evaluate(X_test_scaled, y_test, verbose=0)
    print(f"\nТочность на тестовых данных: {test_accuracy:.4f}")
    
    # Визуализация обучения
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Точность модели')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Потери модели')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    # Предсказание на новых данных
    print("🔮 Делаю предсказания на тестовых данных...")
    predictions = model.predict(X_test_scaled, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    
    # 📊 Статистика предсказаний
    print("\n📊 СТАТИСТИКА ПРЕДСКАЗАНИЙ:")
    print("="*40)
    unique, counts = np.unique(predicted_classes, return_counts=True)
    action_names = ['HOLD', 'BUY', 'SELL']
    for action, count in zip(unique, counts):
        print(f"{action_names[action]}: {count} предсказаний ({count/len(predicted_classes)*100:.1f}%)")
    
    # Анализ результатов
    print("\n🔍 ПРИМЕРЫ ПРЕДСКАЗАНИЙ (первые 10):")
    for i in range(min(10, len(predicted_classes))):
        print(f"  {i+1}. Реальное: {action_names[y_test[i]]} → Предсказанное: {action_names[predicted_classes[i]]}")
    
    # Матрица ошибок
    print("\n📈 МАТРИЦА ОШИБОК:")
    cm = confusion_matrix(y_test, predicted_classes)
    print(cm)
    print("\n📊 ОТЧЕТ ПО КЛАССИФИКАЦИИ:")
    print(classification_report(y_test, predicted_classes, target_names=action_names))
    
    # Сохранение модели
    model.save('trading_model.h5')
    print("\n💾 Модель сохранена как 'trading_model.h5'")
    
    # Сохранение scaler для будущих предсказаний
    joblib.dump(scaler, 'scaler.pkl')
    print("💾 Scaler сохранен как 'scaler.pkl'")
    
    # Запускаем интерактивный режим
    interactive_prediction()


if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()
    # Если интерактивный режим не запустился, добавь эту строку:
    interactive_prediction()
