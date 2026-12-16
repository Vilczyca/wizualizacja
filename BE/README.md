# Wizualizacja: Backend

Backend odpowiedzialny za ekstrakcję cech wizualnych z kadrów gier wideo przy użyciu modelu CLIP w wariancie `openai/clip-vit-base-patch32`, bezpośrednią redukcję wymiarowości do przestrzeni 3D algorytmem `PCA(n_components=3)` oraz udostępnianie danych i inferencji przez FastAPI w przepływie `cechy -> serwer -> plik`.

## Struktura katalogu `BE/`

```text
BE/
├── src/
│   ├── be/                           # Aplikacja webowa FastAPI
│   │   ├── api/routes.py             # Endpointy REST API (/api/*)
│   │   ├── domain/schemas.py         # Modele walidacji danych Pydantic v2
│   │   ├── infrastructure/           # SQLite (user_samples.db, metadata.db + FTS5), indeks plików
│   │   ├── services/                 # ClipFeatureExtractor, MLService (CLIP + PCA 3D), ImageStorageService
│   │   ├── config.py                 # Centralna konfiguracja (auto-ładowanie BE/.env i ścieżki wzgl. BE/)
│   │   └── main.py                   # Punkt wejścia aplikacji ASGI, GZip i CORS
│   ├── extract_features.py           # Etap 1: Ekstrakcja 512D embeddingów CLIP do plików Parquet
│   ├── merge_checkpoints.py          # Etap 1b: Scalanie checkpointów, deduplikacja i weryfikacja
│   ├── train_reducer.py              # Etap 2: Normalizacja + PCA 3D, KMeans, metadata.db, pca_meta.json i viz_data.arrow
│   └── generate_atlases.py           # Etap 3: Generowanie atlasów miniatur WebP
├── API.md                            # Pełna dokumentacja endpointów REST dla frontendu
├── DOKUMENTACJA.md                   # Szczegółowy opis architektury i procesu end-to-end
├── Dockerfile                        # Kontener serwera API (HEALTHCHECK -> /api/health)
├── .env.example                      # Szablon zmiennych środowiskowych
├── .gitignore                        # Wykluczenia artefaktów ML, cache oraz plików lokalnych
├── pyproject.toml                    # Zależności projektu i konfiguracja lintera Ruff
└── uv.lock                           # Zablokowane wersje pakietów
```

## Wymagania wstępne

* Python 3.13
* Menedżer pakietów `uv`: https://docs.astral.sh/uv/
* Opcjonalnie karta graficzna NVIDIA z obsługą CUDA 12.8 (lub Apple Silicon z MPS) do szybkiej ekstrakcji cech przez wspólny ekstraktor `ClipFeatureExtractor` (`be/services/feature_extractor.py`). Sam serwer API oraz projekcja wektorów przez PCA 3D działają sprawnie również na CPU.
* Opcjonalnie program 7-Zip, wymagany wyłącznie przy rozpakowywaniu pełnego, wieloczęściowego archiwum obrazów o rozmiarze około 62 GB w Etapie 1.

## 1. Instalacja środowiska

Należy przejść do katalogu backendu i zsynchronizować środowisko wirtualne:

```bash
cd BE
uv sync
```

## 2. Konfiguracja zmiennych środowiskowych

Wszystkie ustawienia zależne od maszyny, ścieżki dyskowe oraz parametry potoku są zarządzane centralnie przez moduł `be/config.py`. Konfiguracja odbywa się za pomocą pliku `.env` w katalogu `BE/`, utworzonego na podstawie szablonu `.env.example`. Plik `.env` jest ignorowany przez system kontroli wersji Git.

Moduł `config.py` automatycznie ładuje `BE/.env` oraz rozwiązuje ścieżki względne względem katalogu `BE/`, dzięki czemu serwer i skrypty działają poprawnie niezależnie od bieżącego katalogu roboczego (`cwd`).

W systemie Windows plik `.env` musi być zapisany w kodowaniu UTF-8 bez znacznika BOM. Obecność nagłówka BOM na początku pliku powoduje błąd parsowania po stronie `uv` i zignorowanie wszystkich zmiennych.

### Dostępne zmienne w pliku `.env`

* `VIZ_DATA_DIR`: katalog główny na surowe obrazy, pliki pośrednie Parquet, wytrenowany model PCA (`models/pca_reducer.pkl`), metryki (`models/pca_meta.json`) oraz wynikowy plik Arrow. Wartość domyślna to `./data`.
* `HF_HOME`: ścieżka pamięci podręcznej dla wag modelu CLIP oraz pobieranych archiwów z Hugging Face (obsługuje również pracę w trybie offline przy lokalnie pobranym cache'u). Wartość domyślna to `./data/huggingface_cache`.
* `HF_TOKEN`: opcjonalny token dostępu do Hugging Face z uprawnieniami do odczytu. Zapobiega limitom zapytań HTTP 429 podczas pobierania danych.
* `DRY_RUN`: przełącznik trybu pracy potoku ML. Ustawienie `true` przełącza wszystkie skrypty oraz serwer API na lekki podzbiór ewaluacyjny oraz pliki z dopiskiem `_dry_run`. Ustawienie `false` oznacza pracę na pełnym zbiorze około 185 tysięcy kadrów. Wartość domyślna to `false`.
* `DRY_RUN_LIMIT`: maksymalna liczba obrazów przetwarzanych w trybie testowym. Wartość domyślna to `2048`.
* `MOCK_ML`: flaga pomocnicza dla środowiska deweloperskiego. Ustawienie `true` pozwala uruchomić i testować API bez ładowania modelu CLIP (zwraca deterministyczne/testowe współrzędne zamiast uruchamiać inferencję sieci neuronowej). Wartość domyślna to `false`.
* `PCA_COMPONENTS`: liczba wymiarów docelowych redukcji PCA. Wartość domyślna to `3`.
* `EMBEDDING_NORM`: tryb normalizacji wektorów cech przed redukcją PCA, stosowany wyłącznie w `train_reducer.py` i zapisywany wewnątrz `sklearn.pipeline.Pipeline` w `pca_reducer.pkl`. Dozwolone wartości: `auto|none|l2|standard`. Wartość domyślna to `auto`.
* `BATCH_SIZE`: rozmiar paczki obrazów przetwarzanych jednocześnie przez model CLIP na GPU. Wartość domyślna to `512` (w `.env.example` `1024`). Na kartach graficznych z mniejszą ilością pamięci VRAM wartość tę należy zmniejszyć, na przykład do `128` lub `256`.
* `NUM_WORKERS`: liczba równoległych procesów CPU dekodujących obrazy podczas ekstrakcji cech. Wartość domyślna to `6`.
* `CORS_ORIGINS`: lista adresów frontendu uprawnionych do wykonywania zapytań do API, oddzielona przecinkami. Wartość domyślna to `http://localhost:5173,http://127.0.0.1:5173`.

### Przykładowy plik `.env`

```env
VIZ_DATA_DIR=./data
HF_HOME=./data/huggingface_cache
HF_TOKEN=
DRY_RUN=false
DRY_RUN_LIMIT=2048
MOCK_ML=false
PCA_COMPONENTS=3
EMBEDDING_NORM=auto
BATCH_SIZE=1024
NUM_WORKERS=6
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

Aby polecenia uruchamiane przez `uv run` wczytywały lokalną konfigurację także na poziomie środowiska procesu, można dodatkowo podawać flagę `--env-file .env`, natomiast `config.py` automatycznie wczyta `BE/.env` niezależnie od `cwd`.

## 3. Uruchomienie serwera API

Uruchomienie samego serwera API bez ponownego przeliczania całego zbioru danych wymaga wygenerowanych artefaktów wewnątrz katalogu wskazanego przez `VIZ_DATA_DIR`:

* `viz_data.arrow`: lekka mapa punktów 3D (`x`, `y`, `z`, `cluster`, `atlas_id`, `tile_index`, ok. 2,4 MB).
* `metadata.db`: baza SQLite + FTS5 z pełnymi metadanymi punktów (pobierane leniwie przez `/api/samples/{idx}` i `/api/search`).
* `clusters.json`: definicje klastrów KMeans (kolory i liczebności).
* `models/pca_reducer.pkl`: zapisany obiekt `sklearn.pipeline.Pipeline` (ewentualna normalizacja + `PCA(n_components=3)`) rzutujący nowe cechy 512D do przestrzeni 3D (wraz z metadanymi jakości w `models/pca_meta.json`). Serwer zachowuje również kompatybilność wsteczną, jeśli w katalogu istnieje starszy plik modelu redukcji (`models/umap_reducer.pkl`).
* `atlases/atlas_*.webp`: atlasy tekstur WebP z miniaturami 64×64.

> [!NOTE]
> * Moduł `config.py` automatycznie ładuje `BE/.env` i rozwiązuje ścieżki względem katalogu `BE/` niezależnie od katalogu roboczego (`cwd`).
> * Ustawienie `MOCK_ML=true` pozwala uruchomić i testować API bez ładowania modelu CLIP.
> * Endpoint `GET /api/image?path=...` posiada automatyczny fallback: gdy na maszynie brak 179 GB surowych klatek w `raw_data/train_images/`, serwer wycina odpowiedni kafelek bezpośrednio z `atlases/atlas_*.webp` na podstawie `atlas_id` i `tile_index` z `metadata.db`.

Start serwera lokalnego odbywa się poleceniem (z katalogu `BE/`):

```bash
uv run --env-file .env uvicorn be.main:app --host 127.0.0.1 --port 8000 --reload
```

Po uruchomieniu dostępne są następujące zasoby (szczegółowe przykłady żądań i odpowiedzi znajdują się w [API.md](./API.md)):

* `http://localhost:8000/docs`: interaktywna dokumentacja OpenAPI Swagger UI.
* `GET /api/health`: diagnostyka dostępności artefaktów (`viz_data.arrow`, `metadata.db`, `clusters.json`, `models/pca_reducer.pkl`, `atlases/`) oraz stanu ML.
* `GET /api/meta`: konfiguracja sceny, atlasów i zakresów współrzędnych 3D.
* `GET /api/viz-data`: lekki plik Apache Arrow z punktami 3D (`x`, `y`, `z`, `cluster`, `atlas_id`, `tile_index`).
* `GET /api/clusters`: lista klastrów z kolorami HEX i liczebnością.
* `GET /api/samples/{idx}`: pełne metadane pojedynczego punktu pobierane na żądanie.
* `GET /api/search?q=...`: wyszukiwanie pełnotekstowe FTS5 po opisach, kategoriach i nazwach plików.
* `GET /api/image?path=...`: podgląd pojedynczego kadru ze zbioru bazowego (WebP; z fallbackiem do kafelka z `atlases/atlas_*.webp`).
* `GET /api/atlases/{filename}`: statyczne atlasy miniatur WebP.
* `GET /api/user-samples` oraz `GET /api/uploads/{filename}`: próbki dodane przez użytkowników.
* `POST /api/features`: przyjęcie gotowych wektorów cech CLIP 512D, projekcja PCA 3D na serwerze (bez CLIP/GPU) oraz zapis do `user_samples.db` i `user_features.parquet`.
* `GET /api/features/export`: pobranie pliku Parquet `user_features.parquet`.
* `POST /api/infer`: upload obrazu (`multipart/form-data`), ekstrakcja cech CLIP 512D, projekcja PCA 3D oraz zapis podglądu WebP, rekordu w `user_samples.db` i wektora cech w `user_features.parquet`.

## 4. Odtworzenie potoku ML od zera

Pełny proces przygotowania danych składa się z czterech kolejnych skryptów.

### Wariant A: Test próbny na podzbiorze ewaluacyjnym

Pozwala zweryfikować poprawność konfiguracji oraz działanie ekstrakcji cech na zbiorze o rozmiarze około 670 MB. Wymaga ustawienia `DRY_RUN=true` w pliku `.env`, a następnie uruchomienia kolejno:

```bash
uv run --env-file .env python src/extract_features.py
uv run --env-file .env python src/merge_checkpoints.py
uv run --env-file .env python src/train_reducer.py
uv run --env-file .env python src/generate_atlases.py
```

### Wariant B: Pełny zbiór treningowy

Wymaga ustawienia `DRY_RUN=false` w pliku `.env`.

1. Ekstrakcja cech CLIP:
   ```bash
   uv run --env-file .env python src/extract_features.py
   ```
   Skrypt korzysta ze wspólnego modułu `be/services/feature_extractor.py` (`ClipFeatureExtractor`, obsługa CUDA, Apple MPS i CPU oraz trybu offline przez `HF_HOME`). Nie wykonuje nadmiarowej normalizacji L2 — surowa decyzja o normalizacji zapada dopiero na etapie `train_reducer.py`. Przy pierwszym uruchomieniu skrypt pobierze wieloczęściowe archiwum `images.z01` do `images.z05` wraz z `images.zip` o łącznym rozmiarze około 61,8 GB i wyświetli dokładną komendę dla programu 7-Zip do jego jednorazowego rozpakowania. Po wypakowaniu ponowne uruchomienie skryptu rozpocznie obliczenia. Skrypt automatycznie deduplikuje powtarzające się ścieżki obrazów i wspiera wznawianie pracy od ostatniego zapisanego pliku Parquet.

2. Scalenie checkpointów i weryfikacja spójności:
   ```bash
   uv run --env-file .env python src/merge_checkpoints.py
   ```
   Skrypt łączy pliki cząstkowe w jedną macierz `raw_embeddings.parquet`, weryfikuje brak wartości pustych oraz wykonuje test podobieństwa cosinusowego.

3. Redukcja wymiarowości PCA 3D i budowa baz:
   ```bash
   uv run --env-file .env python src/train_reducer.py
   ```
   Skrypt stosuje wybraną normalizację (`EMBEDDING_NORM=auto|none|l2|standard`), trenuje deterministyczny model `PCA(n_components=3)` (`PCA_COMPONENTS=3`) oraz klasteryzację `MiniBatchKMeans`. Zapisuje potok `sklearn.pipeline.Pipeline` do `models/pca_reducer.pkl`, metryki jakości (`explained_variance_ratio` oraz `silhouette_3d`) do `models/pca_meta.json`, a także generuje `clusters.json`, `metadata.db` i odchudzony plik `viz_data.arrow`. Przy ponownym przeliczeniu PCA 3D na istniejących danych `train_reducer.py` zachowuje dotychczasowe mapowania atlasów (`atlas_id`, `tile_index`).

4. Generowanie atlasów tekstur WebP:
   ```bash
   uv run --env-file .env python src/generate_atlases.py
   ```
   Skrypt pakuje miniatury 64×64 px do siatek 32×32 w plikach `atlases/atlas_*.webp` oraz aktualizuje kolumny `atlas_id` i `tile_index` w `viz_data.arrow` i `metadata.db`.

## 5. Kontrola jakości kodu

Przed wysłaniem zmian do repozytorium należy zweryfikować styl oraz formatowanie kodu za pomocą narzędzia Ruff:

```bash
uv run ruff check .
uv run ruff format --check .
```
