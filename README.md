# Telegram Bot Generator

Скрипт принимает текстовое описание Telegram-бота, анализирует его через LangChain-цепочку и генерирует готовый `.py` файл на **aiogram 3.x**.

Запросы к модели идут через официальную библиотеку **`openai`** на [ProxyAPI](https://proxyapi.ru).

## Цепочка

1. **analysis_chain** — выделяет команды, обработчики, формат ответа, нужность БД и зависимости.
2. **code_chain** — генерирует полный код бота.
3. **review_chain** — проверяет синтаксис, импорты и точку входа; при ошибках исправляет код.

Модель по умолчанию: `openai/gpt-5.6-sol`.

## Установка

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Настройка

```bash
cp .env.example .env
```

Заполните `.env`:

```env
OPENAI_API_KEY=ваш_ключ_proxyapi
OPENAI_BASE_URL=https://api.proxyapi.ru/v1
OPENAI_MODEL=openai/gpt-5.6-sol
BOT_TOKEN=токен_от_BotFather
```

| Переменная | Назначение |
|---|---|
| `OPENAI_API_KEY` | Ключ ProxyAPI (`PROXYAPI_API_KEY` тоже подойдёт) |
| `OPENAI_BASE_URL` | Базовый URL, по умолчанию `https://api.proxyapi.ru/v1` |
| `OPENAI_MODEL` | Модель, по умолчанию `openai/gpt-5.6-sol` |
| `BOT_TOKEN` | Токен Telegram-бота от [@BotFather](https://t.me/BotFather) |

`script.py` и сгенерированный бот читают `.env` автоматически.

## Запуск

```bash
python script.py "Бот, который отправляет случайные веселые истории"
```

По умолчанию результат пишется в `bot.py`. Путь можно указать вторым аргументом:

```bash
python script.py "Бот-калькулятор" my_bot.py
```

## Запуск сгенерированного бота

Убедитесь, что в `.env` задан `BOT_TOKEN`, затем:

```bash
python bot.py
```

Зависимости для конкретного бота скрипт печатает после генерации (как минимум `aiogram`).
