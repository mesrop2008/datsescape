# DatsEscape Bot

## Быстрый старт

1. Токен и настройки лежат в `datsescape/.env` (файл исключён из Git через `.gitignore`).
2. Запуск юнит-тестов:
   ```powershell
   .\datsescape\run_tests.ps1
   ```
3. Проверка расписания раундов на тестовом сервере:
   ```powershell
   .\datsescape\run_bot.ps1 --check-rounds
   ```
4. Запуск бота на тестовые раунды:
   ```powershell
   .\datsescape\run_bot.ps1 --env test
   ```
5. Запуск бота на **ФИНАЛ (прод)**:
   ```powershell
   .\datsescape\run_bot.ps1 --env prod
   ```
   *(Можно добавить `--http`, если сервер принимает HTTP для экономии времени на TLS.)*

## Просмотр реплеев
Откройте `datsescape/replay.html` в браузере и перетащите туда любой файл из `datsescape/logs/<roundId>.jsonl`.
