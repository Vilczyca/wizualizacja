# Dokumentacja procesu przetwarzania danych i API (VideoGameBunny BE)

Dokument opisuje kompletny proces **end-to-end** backendu projektu **Wizualizacja**: od pobrania surowego zbioru danych `VideoGameBunny/Dataset` z Hugging Face, przez ujednoliconą ekstrakcję wektorów cech CLIP (`ClipFeatureExtractor`), bezpośrednią redukcję wymiarowości `PCA(n_components=3)`, klasteryzację i generowanie atlasów tekstur WebP, aż po uruchomienie serwera REST API w FastAPI realizującego przepływ `cechy -> serwer -> plik`.

---

## 1. Przegląd przepływu danych (End-to-End)

```mermaid
flowchart TD
    HF["Hugging Face Hub<br/>VideoGameBunny/Dataset<br/>(~65 GB archiwów)"] --> E0["Etap 0: Pobranie i rozpakowanie<br/>data/raw_data/ (~179 GB)"]
    E0 --> E1["Etap 1: Ekstrakcja cech CLIP<br/>src/extract_features.py + ClipFeatureExtractor<br/>openai/clip-vit-base-patch32 (CUDA / MPS / CPU)"]
    E1 --> CKPT["Checkpointy Parquet<br/>data/checkpoints/ (~383 MB)"]
    CKPT --> E1B["Etap 1b: Scalanie i sanity-check<br/>src/merge_checkpoints.py"]
    E1B --> RAW["data/raw_embeddings.parquet<br/>185 259 × 512D (~380 MB)"]
    RAW --> E2["Etap 2: Normalizacja, PCA 3D i klasteryzacja<br/>src/train_reducer.py<br/>EMBEDDING_NORM + PCA(3) + MiniBatchKMeans(40)"]
    E2 --> PCA["data/models/pca_reducer.pkl<br/>Pipeline: normalizacja + PCA 3D<br/>+ data/models/pca_meta.json"]
    E2 --> CLUST["data/clusters.json<br/>40 klastrów + kolory HEX (~4 KB)"]
    E2 --> META["data/metadata.db<br/>SQLite + indeks FTS5 (~782 MB)"]
    E2 --> VIZ["data/viz_data.arrow<br/>Lekka chmura 3D (~2,4 MB)"]
    E0 --> E3["Etap 3: Generowanie atlasów<br/>src/generate_atlases.py"]
    VIZ --> E3
    META --> E3
    E3 --> ATL["data/atlases/atlas_0000..0180.webp<br/>181 atlasów 2048×2048 px (~142 MB)"]
    E3 -.->|"aktualizacja atlas_id, tile_index"| VIZ
    E3 -.->|"aktualizacja atlas_id, tile_index"| META
    PCA --> API["Etap 4: Serwer FastAPI<br/>src/be/main.py"]
    CLUST --> API
    META --> API
    VIZ --> API
    ATL --> API
    USERDB["data/user_samples.db<br/>+ data/user_features.parquet<br/>+ data/uploads/"] <--> API
```

---

## 2. Proces krok po kroku

Wszystkie etapy potoku korzystają z centralnej konfiguracji w `src/be/config.py`, która automatycznie ładuje plik `BE/.env` i rozwiązuje ścieżki względne względem katalogu `BE/` niezależnie od bieżącego katalogu roboczego (`cwd`). Projekt obsługuje dwa tryby:
* **Pełny zbiór (`DRY_RUN=false`)** — zbiór treningowy `conversations.json` + wieloczęściowe archiwum obrazów (~185 259 unikalnych kadrów).
* **Tryb testowy (`DRY_RUN=true`)** — lekki podzbiór ewaluacyjny `eval.jsonl` + `eval_images.zip` (domyślnie ograniczony do `DRY_RUN_LIMIT=2048` kadrów), zapisujący artefakty z dopiskiem `_dry_run`.

---

### Etap 0: Pobranie i rozpakowanie surowych danych

* **Źródło:** repozytorium `VideoGameBunny/Dataset` na Hugging Face Hub.
* **Skrypty:** `data/raw_data/pobierz.py` (pobranie całego snapshotu przez `snapshot_download`) lub automatyczne pobieranie brakujących plików w `src/extract_features.py` przez `hf_hub_download`.
* **Co się dzieje:**
  1. Do katalogu `data/raw_data/` trafiają metadane `conversations.json` (~3,4 GB JSON w formacie konwersacji LLaVA/VideoGameBunny) oraz wieloczęściowe archiwum obrazów `images.z01`–`images.z05` + `images.zip` (ok. 61,8 GB) lub pojedyncze `images_full.zip`.
  2. Archiwum obrazów jest jednorazowo rozpakowywane narzędziem `7z` (`7z x ... -o data/raw_data/train_images -y`) do katalogu `data/raw_data/train_images/`. W trybie `DRY_RUN=true` rozpakowywany jest plik `eval_images.zip` do `data/raw_data/eval_images/` za pomocą standardowego modułu `zipfile`.
* **Stan po etapie:** katalog `data/raw_data/` zajmuje łącznie ok. **179 GB** (archiwa + rozpakowane klatki JPG/PNG + pliki JSON/JSONL).

---

### Etap 1: Ekstrakcja cech wizualnych CLIP (`src/extract_features.py`)

Celem tego etapu jest zamiana każdego unikalnego kadru gry wideo w 512-wymiarowy wektor semantyczny CLIP za pomocą wspólnego modułu `be/services/feature_extractor.py` (`ClipFeatureExtractor`).

* **Wejście:** `data/raw_data/conversations.json` oraz obrazy w `data/raw_data/train_images/`.
* **Co po kolei się dzieje:**
  1. **Parsowanie i pre-deduplikacja metadanych:** skrypt wczytuje `conversations.json` (~3,4 GB) i usuwa duplikaty po względnej ścieżce obrazu (`record["image"]`), ponieważ jeden kadr może występować w wielu turach rozmów.
  2. **Ekstrakcja opisów (`extract_caption`):** dla każdego rekordu wybierany jest pierwszy dostępny opis w kolejności: `short_caption` → `text` → pierwsza wypowiedź roli `gpt`/`assistant` z listy `conversations` → pierwsza dowolna wypowiedź (z usunięciem tagu `<image>`).
  3. **Mechanizm wznawiania (`apply_resume_filter`):** skrypt skanuje `data/checkpoints/features_ckpt_*.parquet`, odczytuje już przetworzone `image_path` i pomija je, kontynuując numerację od kolejnego indeksu checkpointu. Uszkodzone pliki Parquet są bezpiecznie ignorowane.
  4. **Indeksowanie plików (`VideoGameBunnyDataset`):** budowany jest szybki indeks w pamięci (`suffix_index` dla pełnej ścieżki względnej i ostatnich 2 segmentów + `basename_index` dla samej nazwy pliku), aby niezawodnie dopasowywać ścieżki z JSON-a do fizycznych plików na dysku.
  5. **Równoległe wczytywanie i ekstrakcja przez `ClipFeatureExtractor`:** `DataLoader` dekoduje obrazy do RGB w procesach CPU, a wspólny `ClipFeatureExtractor` (`openai/clip-vit-base-patch32`) uruchamia ekstrakcję na dostępnym urządzeniu (**CUDA** w FP16, **Apple MPS** lub **CPU**) z obsługą trybu offline poprzez lokalny katalog `HF_HOME`.
  6. **Brak nadmiarowej normalizacji:** z `extract_features.py` usunięto wielokrotną normalizację L2 — zapisywane są surowe wektory cech 512D, a decyzja o normalizacji zapada wyłącznie w Etapie 2 (`train_reducer.py`).
  7. **Zapis checkpointów:** co `CHECKPOINT_FREQ = 10 240` obrazów (1 024 w trybie `DRY_RUN`) bufor zrzucany jest do pliku Parquet.
* **Wyjście:** **19 plików** `data/checkpoints/features_ckpt_0001.parquet` … `features_ckpt_0019.parquet` (łącznie ~**383 MB**).
* **Schemat każdego checkpointu:** `sample_idx`, `image_path`, `category`, `caption`, `embedding` (lista 512 liczb `float32`).

---

### Etap 1b: Scalanie checkpointów i weryfikacja (`src/merge_checkpoints.py`)

* **Wejście:** wszystkie pliki `data/checkpoints/features_ckpt_*.parquet`.
* **Co po kolei się dzieje:**
  1. Wczytanie i konkatenacja wszystkich plików Parquet w jedną ramkę `pandas.DataFrame`.
  2. Ostateczna deduplikacja po kolumnie `image_path` (`keep="first"`).
  3. Walidacja integralności: sprawdzenie, czy kolumna `embedding` nie zawiera żadnych wartości `NaN` oraz weryfikacja wymiaru wektora (512).
  4. **Sanity-check semantyczny (Cosine Similarity):** kontrolna projekcja cosinusowa potwierdzająca poprawność semantyczną przestrzeni cech (wypisanie 3 najbardziej podobnych i 3 najmniej podobnych kadrów względem `idx=0`).
* **Wyjście:** jeden scalony plik `data/raw_embeddings.parquet` (~**380 MB**, **185 259** unikalnych wierszy).

---

### Etap 2: Normalizacja, redukcja wymiarowości PCA 3D, klasteryzacja i bazy (`src/train_reducer.py`)

Ten etap upraszcza i przyspiesza wcześniejszy potok `PCA(50) → UMAP(3)` — zastępując go bezpośrednią, deterministyczną redukcją **`PCA(n_components=3)`** oraz skupiając całą logikę normalizacji w jednym miejscu.

* **Wejście:** `data/raw_embeddings.parquet`.
* **Co po kolei się dzieje:**
  1. **Wczytanie macierzy wektorów:** kolumna `embedding` z Arrow jest konwertowana bezpośrednio do ciągłej macierzy `np.float32` o kształcie `(185259, 512)`.
  2. **Uporządkowana normalizacja (`EMBEDDING_NORM`):**
     * Wyłącznie w `train_reducer.py` podejmowana jest decyzja o ewentualnej normalizacji na podstawie zmiennej `EMBEDDING_NORM=auto|none|l2|standard` (domyślnie `auto`).
     * Wybrany krok normalizacji zostaje zamknięty jako pierwszy etap obiektu `sklearn.pipeline.Pipeline`, dzięki czemu identyczne przekształcenie jest później automatycznie stosowane podczas inferencji i projekcji w API.
  3. **Bezpośrednia redukcja wymiarowości `PCA 3D`:**
     * Zamiast niedeterministycznego i ciężkiego UMAP stosowany jest bezpośredni **`PCA(n_components=PCA_COMPONENTS)`** (domyślnie `PCA_COMPONENTS=3`, `random_state=42`).
     * Cały potok (`normalizacja + PCA 3D`) jest zamykany w `sklearn.pipeline.Pipeline` i zapisywany atomowo do `data/models/pca_reducer.pkl`.
     * Obliczane i zapisywane do `data/models/pca_meta.json` są metryki jakości redukcji: `explained_variance_ratio` oraz `silhouette_3d`.
  4. **Klasteryzacja (`MiniBatchKMeans`):**
     * Uruchamiany jest `MiniBatchKMeans(n_clusters=40, batch_size=4096, n_init=3, random_state=42)`.
     * Dla każdego z 40 klastrów generowany jest kolor w przestrzeni HSV (`H = i/40, S = 0.75, V = 0.95` → HEX) i liczebność punktów.
     * Zapis atomowy do `data/clusters.json` (~**4 KB**).
  5. **Budowa bazy metadanych SQLite + FTS5 (`data/metadata.db`, ~782 MB) oraz pliku `data/viz_data.arrow` (~2,4 MB):**
     * Tabela `samples` zawiera: `idx`, `sample_idx`, `image_path`, `video_id`, `category`, `caption`, `x`, `y`, `z`, `cluster`, `atlas_id`, `tile_index`, a tabela wirtualna `samples_fts` (`FTS5`, tokenizer `unicode61`) umożliwia wyszukiwanie pełnotekstowe z rankingiem **BM25**.
     * Lekki plik `viz_data.arrow` zawiera wyłącznie 6 kolumn numerycznych: `x`, `y`, `z` (`float32`), `cluster` (`uint16`), `atlas_id` (`int32`), `tile_index` (`int32`).
     * **Zachowanie mapowań atlasów:** przy ponownym uruchomieniu `train_reducer.py` (np. po zmianie `EMBEDDING_NORM`) istniejące mapowania `atlas_id` i `tile_index` są zachowywane, jeśli atlasy zostały już wcześniej wygenerowane.

---

### Etap 3: Generowanie atlasów tekstur WebP (`src/generate_atlases.py`)

Aby frontend 3D (WebGL/Three.js) mógł wyświetlać miniatury dziesiątek tysięcy kadrów bez wykonywania setek tysięcy zapytań HTTP, klatki są pakowane w arkusze tekstur (texture atlases).

* **Wejście:** `data/viz_data.arrow`, `data/metadata.db` oraz rozpakowane obrazy w `data/raw_data/train_images/`.
* **Co po kolei się dzieje:**
  1. Wczytanie kolejności ścieżek `image_path` (z `metadata.db` posortowanych po `idx`) i zbudowanie szybkiego indeksu plików przez `os.scandir` (`src/be/infrastructure/image_index.py`).
  2. Usunięcie ewentualnych starych plików `atlas_*.webp`.
  3. **Wieloprocesowe renderowanie kafelków (`ProcessPoolExecutor`, `NUM_WORKERS=6`):** każdy obraz jest otwierany z podpowiedzią `img.draft("RGB", (128, 128))`, korygowany pod kątem EXIF (`exif_transpose`) i kadrowany metodą `ImageOps.fit(..., (64, 64), LANCZOS)` do kwadratu **64×64 px**.
  4. **Pakowanie na płótna 32×32:** co **1 024** miniatury (`32 × 32`) wypełniają jedno płótno **2048×2048 px**. Gotowe płótna zapisywane są asynchronicznie w tle atomowo jako `atlas_0000.webp` … `atlas_0180.webp` (`quality=80`, `method=4`).
  5. **Synchronizacja mapowań:** docelowe wartości `atlas_id` oraz `tile_index` (`0..1023`; `-1` gdy pliku nie udało się odczytać) są zapisywane w `data/viz_data.arrow` oraz `data/metadata.db`.
* **Wyjście:** **181 plików** w `data/atlases/` (łącznie ~**142 MB**) oraz zaktualizowane `viz_data.arrow` i `metadata.db`.

---

### Etap 4: Gotowy serwer API FastAPI (`src/be/`)

Architektura aplikacji webowej jest podzielona na cztery warstwy:
* `src/be/config.py` — automatycznie wczytuje `BE/.env` i rozwiązuje ścieżki względem katalogu `BE/` niezależnie od `cwd`; obsługuje m.in. `MOCK_ML`, `PCA_COMPONENTS=3` i `EMBEDDING_NORM=auto`.
* `src/be/main.py` — konfiguracja aplikacji ASGI, cykl życia (`lifespan`), middleware (`GZipMiddleware` od 1 KB, `CORSMiddleware`) oraz montowanie statycznych zasobów z długim cache (`CachedStaticFiles`: `Cache-Control: public, max-age=86400, immutable`).
* `src/be/api/routes.py` — definicje endpointów REST pod prefiksem `/api`, walidacja wejścia, delegowanie operacji blokujących (SQLite, Pillow, ML, Parquet) do puli wątków przez `run_in_threadpool`.
* `src/be/domain/schemas.py` — kontrakty żądań i odpowiedzi w Pydantic v2.
* `src/be/services/` & `src/be/infrastructure/` — serwisy i dostęp do danych:
  * `ClipFeatureExtractor` (`feature_extractor.py`): wspólny moduł ekstrakcji cech CLIP 512D (CUDA, Apple MPS, CPU, offline `HF_HOME`), współdzielony z `src/extract_features.py`.
  * `MLService` (`ml_service.py`): wczytuje `models/pca_reducer.pkl` (z zachowaniem kompatybilności wstecznej dla starszego pliku `models/umap_reducer.pkl`, jeśli istnieje) oraz opcjonalnie `ClipFeatureExtractor` dla obrazów; usunięto z niego zduplikowaną normalizację L2, ponieważ normalizacja jest częścią `Pipeline` w `pca_reducer.pkl`. Obsługuje projekcję zarówno z obrazu (`POST /api/infer`), jak i z gotowych wektorów 512D (`POST /api/features` bez ładowania CLIP/GPU), a przy `MOCK_ML=true` działa całkowicie bez ładowania modelu CLIP.
  * `ImageStorageService` (`storage_service.py`): dla obrazów wgrywanych przez `POST /api/infer` generuje UUID, poprawia orientację EXIF i zapisuje w `data/uploads/` podgląd WebP (max szerokość 1280 px, quality 85) i miniaturę WebP (128×128 px, quality 80).
  * `database.py` & magazyn Parquet: obsługa `data/user_samples.db` (SQLite w trybie `WAL`) oraz zapisywanie wektorów cech 512D do `data/user_features.parquet`.
  * `metadata_db.py`: obsługa `data/metadata.db` w trybie read-only (`?mode=ro`), zapytania po indeksie `idx`, agregacja zakresów 3D (`bounds`) oraz wyszukiwanie pełnotekstowe FTS5.
  * `image_index.py`: bezpieczne i szybkie mapowanie `image_path` na fizyczne pliki z ochroną przed path traversal (`candidate.is_relative_to(base_dir)`).

---

## 3. Zestawienie wszystkich endpointów API

Bazowy adres lokalny: `http://localhost:8000` (w kontenerze Docker port `8000`).

| Metoda | Endpoint | Za co odpowiada | Źródło danych / Działanie pod spodem |
|---|---|---|---|
| `GET` | `/api/health` | Diagnostyka gotowości serwera i artefaktów | Sprawdza dostępność `viz_data.arrow`, `metadata.db`, `clusters.json`, `models/pca_reducer.pkl`, `atlases/` oraz stan ML. Wykorzystywany przez `HEALTHCHECK` w `BE/Dockerfile`. |
| `GET` | `/api/meta` | Konfiguracja sceny 3D i kamery | Zwraca `total_points` (185 259), `atlas_grid_size` (32), `atlas_tile_size` (64), `atlas_count` (181), `clusters_count` (40) oraz `bounds` (`min`/`max` dla osi `x, y, z`) wyliczane z `metadata.db`. |
| `GET` | `/api/viz-data` | Pobranie całej chmury punktów 3D | Serwuje binarny plik `data/viz_data.arrow` (`~2,4 MB`, `Content-Type: application/vnd.apache.arrow.file`, cache 1 h) z kolumnami `x, y, z, cluster, atlas_id, tile_index`. Indeks wiersza `i` jest identyfikatorem `{idx}`. |
| `GET` | `/api/clusters` | Legenda i kolory klastrów KMeans | Wczytuje `data/clusters.json` i zwraca listę 40 obiektów `{id, color, count}` do kolorowania chmury i filtrowania. |
| `GET` | `/api/samples/{idx}` | Szczegóły pojedynczego punktu (lazy loading) | Pobiera z `metadata.db` pełny rekord dla klikniętego punktu `idx`: `sample_idx`, `image_path`, gotowy `image_url`, `video_id`, `category`, pełny `caption`, współrzędne `x, y, z`, `cluster`, `atlas_id`, `tile_index`. |
| `GET` | `/api/search` | Wyszukiwanie pełnotekstowe po zbiorze | Parametry: `q` (wymagany, 1–200 znaków), `limit` (1–200, dom. 50), `offset` (≥0), `cluster` (opcjonalny filtr klastra). Przeszukuje indeks SQLite **FTS5** (`caption`, `category`, `video_id`, `image_path`) z rankingiem **BM25**. |
| `GET` | `/api/image` | Podgląd pojedynczego kadru ze zbioru bazowego | Parametr `path` (względna ścieżka z `image_path`). Waliduje ścieżkę przeciwko path traversal; szuka pliku w `train_images/` i skaluje do max 800 px (WebP), a gdy brak surowych klatek na dysku — wycina kafelek z `atlases/atlas_*.webp` na podstawie `atlas_id` i `tile_index` z `metadata.db`. |
| `GET` | `/api/atlases/{filename}` | Statyczne arkusze tekstur z miniaturami | Serwuje pliki `data/atlases/atlas_XXXX.webp` (siatka 32×32 kafelki po 64×64 px) z nagłówkiem `Cache-Control: public, max-age=86400, immutable`. |
| `GET` | `/api/user-samples` | Lista próbek dodanych przez użytkowników | Pobiera wszystkie rekordy z `data/user_samples.db` posortowane od najnowszych (`ORDER BY created_at DESC`). |
| `POST` | `/api/features` | Przepływ `cechy -> serwer -> plik` (bez CLIP/GPU) | Przyjmuje JSON (`samples: [{sample_id?, embedding, category, caption}]`) z wektorami CLIP 512D, rzutuje je przez `PCA 3D` (`pca_reducer.pkl`) oraz zapisuje w `user_samples.db` i w `user_features.parquet`. |
| `GET` | `/api/features/export` | Eksport wektorów cech użytkowników | Zwraca plik Parquet `data/user_features.parquet` z cechami 512D i metadanymi próbek przesłanych przez użytkowników. |
| `POST` | `/api/infer` | Upload obrazu, ekstrakcja CLIP i projekcja PCA 3D | Przyjmuje `multipart/form-data` (`file` image/* ≤ 10 MB, opcjonalnie `caption`, `category`). Ekstrahuje wektor CLIP 512D (`ClipFeatureExtractor`), rzutuje przez `PCA 3D`, zapisuje podgląd i miniaturę WebP w `data/uploads/`, rekord w `user_samples.db` oraz wektor cech w `user_features.parquet`. |
| `GET` | `/api/uploads/{filename}` | Statyczne obrazy i miniatury użytkowników | Serwuje pliki `{id}.webp` (podgląd do 1280 px) oraz `{id}_thumb.webp` (miniatura 128×128 px) z `data/uploads/` z cache 24 h `immutable`. |
| `GET` | `/docs` | Interaktywna dokumentacja Swagger UI | Automatycznie generowana przez FastAPI na podstawie schematów Pydantic. |
| `GET` | `/openapi.json` | Specyfikacja OpenAPI 3.x | Schemat API generowany przez FastAPI. |

---

## 4. Podsumowanie artefaktów w katalogu `data/`

| Plik / Katalog | Etap powstania | Rozmiar (pełny zbiór) | Rola w systemie |
|---|---|---|---|
| `data/raw_data/` | Etap 0 | ~179 GB | Surowe archiwa, rozpakowane kadry (`train_images/`) i `conversations.json` (opcjonalne przy uruchomionym API dzięki fallbackowi `/api/image` do atlasów). |
| `data/huggingface_cache/` | Etap 0 / 1 | ~4,3 GB | Cache wag modelu CLIP (`openai/clip-vit-base-patch32`) oraz pobieranych zasobów HF (obsługuje tryb offline). |
| `data/checkpoints/` | Etap 1 | ~383 MB | 19 plików pośrednich `features_ckpt_0001..0019.parquet` umożliwiających wznawianie ekstrakcji. |
| `data/raw_embeddings.parquet` | Etap 1b | ~380 MB | Scalona i zweryfikowana macierz 185 259 wektorów 512D + metadane. |
| `data/models/pca_reducer.pkl` | Etap 2 | niewielki (KB) | Zserializowany `sklearn.pipeline.Pipeline` (`EMBEDDING_NORM` + `PCA(n_components=3)`) używany w `/api/infer` i `/api/features` (serwer obsługuje też wstecznie starszy plik `umap_reducer.pkl`). |
| `data/models/pca_meta.json` | Etap 2 | < 1 KB | Metadane jakości redukcji PCA 3D: `explained_variance_ratio` oraz `silhouette_3d`. |
| `data/metadata.db` | Etap 2 (+ akt. Etap 3) | ~782 MB | Baza SQLite + FTS5 dla `/api/meta`, `/api/samples/{idx}`, `/api/search` oraz fallbacku `/api/image`. |
| `data/clusters.json` | Etap 2 | ~4 KB | Definicje 40 klastrów KMeans (ID, kolor HEX, liczebność) dla `/api/clusters`. |
| `data/viz_data.arrow` | Etap 2 (+ akt. Etap 3) | ~2,4 MB | Lekka chmura punktów 3D (Apache Arrow) dla `/api/viz-data`. |
| `data/atlases/` | Etap 3 | ~142 MB | 181 atlasów tekstur `atlas_0000..0180.webp` dla `/api/atlases/{filename}` oraz fallbacku `/api/image`. |
| `data/user_samples.db` | Etap 4 (runtime) | ~16 KB (rośnie) | Baza SQLite (WAL) z punktami i metadanymi próbek dodanych przez `/api/infer` oraz `/api/features`. |
| `data/user_features.parquet` | Etap 4 (runtime) | zmienny | Plik Parquet z wyekstrahowanymi wektorami cech 512D użytkowników (pobierany przez `/api/features/export`). |
| `data/uploads/` | Etap 4 (runtime) | zmienny | Pliki podglądów i miniatur WebP przesłanych przez `POST /api/infer`. |

---

## 5. Kolejność uruchamiania od zera

```bash
# 1. Instalacja zależności
uv sync

# 2. Potok ML (kolejno)
uv run --env-file .env python src/extract_features.py   # Etap 1: pobranie + ekstrakcja CLIP
uv run --env-file .env python src/merge_checkpoints.py  # Etap 1b: scalenie + sanity-check
uv run --env-file .env python src/train_reducer.py      # Etap 2: normalizacja + PCA 3D, KMeans, metadata.db, viz_data.arrow
uv run --env-file .env python src/generate_atlases.py   # Etap 3: atlasy WebP + aktualizacja indeksów

# 3. Uruchomienie serwera API
uv run --env-file .env uvicorn be.main:app --host 127.0.0.1 --port 8000 --reload
```
