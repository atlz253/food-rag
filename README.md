# Консультант по питанию на основе LLM

## Начало работы

1. инициализируйте окружение `py -3.12 -m venv .venv`
2. активируйте окружение `.\.venv\Scripts\activate`
3. установите зависимости `pip install -r requirements.txt`
4. запустите приложение командой `streamlit run .\src\index.py`
5. по желанию в пользовательском интерфейсе можете загрузить демо-рецепты из директории `receipts`

## Настройка LM Studio API

1. Установите LM Studio если он у вас ещё не установлен
2. Скачайте модель openai/gpt-oss-20b в LM Studio → Discover → поиск → Download
3. Загрузите модель: My Models → выберите openai/gpt-oss-20b → Load
4. Включите API-сервер: Developer → Start Server (порт 1234)
