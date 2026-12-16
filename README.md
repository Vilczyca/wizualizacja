# Wizualizacja

Aby uruchomić lub skonfigurować konkretną część, przejdź do poszczególnych folderów i zapoznaj się z dedykowanymi instrukcjami:

* 🖥️ **[Dokumentacja Frontendu](./FE/README.md)**
* ⚙️ **[Dokumentacja Backendu](./BE/README.md)**

## Globalna konfiguracja (`.env`)

Projekt korzysta z jednego pliku `.env` w katalogu głównym (czytają go zarówno backend `BE`, jak i frontend `FE/vite`):

```bash
cp .env.example .env
```

## Wystawienie lokalnego API przez Cloudflare Tunnel

Backend uruchamiasz normalnie lokalnie na porcie `8000` (bez konteneryzacji), a tunel Cloudflare wystawiasz jedną komendą.

### 1. Konfiguracja w Cloudflare Zero Trust

1. Wejdź w **Cloudflare Zero Trust -> Networks -> Tunnels -> Create a tunnel -> Cloudflared**.
2. W zakładce **Public Hostname** dodaj swoją domenę (np. `api.twojadomena.pl`) i ustaw routing:
   * **Type**: `HTTP`
   * **URL**: `localhost:8000`
3. Skopiuj wygenerowaną komendę `docker run` z tokenem.

### 2. Uruchomienie backendu i tunelu

1. Uruchom backend lokalnie (z katalogu `BE/`):
   ```bash
   cd BE
   uv run uvicorn be.main:app --host 127.0.0.1 --port 8000 --proxy-headers --forwarded-allow-ips=*
   ```
2. W drugim terminalu odpal tunel skopiowaną komendą (z flagą `--network host`, żeby kontener widział `localhost:8000` z hosta):
   ```bash
   docker run --rm --network host cloudflare/cloudflared:latest tunnel --no-autoupdate run --token XXXXXXX
   ```


