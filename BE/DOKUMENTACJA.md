# Dokumentacja procesu przetwarzania danych i API (VideoGameBunny BE)

Dokument opisuje kompletny proces **end-to-end** backendu projektu **Wizualizacja**: od pobrania surowego zbioru danych `VideoGameBunny/Dataset` z Hugging Face, przez ujednoliconą ekstrakcję wektorów cech **CLIP** (`ClipFeatureExtractor`), normalizację i deterministyczną redukcję wymiarowości **`PCA(n_components=3)`**, klasteryzację w 512D i generowanie atlasów tekstur WebP, aż po serwer REST API w FastAPI obsługujący zarówno inferencję z obrazu (`POST /api/infer`), jak i bezpośredni przepływ `cechy -> serwer -> plik` (`POST /api/features`).

---

## 1. Przegląd przepływu danych (End-to-End)

```mermaid
flowchart TD
    subgraph OFFLINE["Potok offline (Etapy 0–3)"]
        HF["Hugging Face Hub<br/>VideoGameBunny/Dataset<br/>(~65 GB archiwów)"] --> E0["Etap 0: Pobranie i rozpakowanie<br/>data/raw_data/ (~179 GB)"]
        E0 --> E1["Etap 1: Ekstrakcja cech CLIP<br/>be.pipeline.extract_features + ClipFeatureExtractor<br/>openai/clip-vit-base-patch32 (CUDA / MPS / CPU)"]
        E1 --> RAW["data/raw_embeddings.parquet<br/>185 259 × 512D (~380 MB)"]
        RAW --> E2["Etap 2: Normalizacja, PCA 3D i klasteryzacja 512D<br/>be.pipeline.train_reducer<br/>EMBEDDING_NORM + PCA(3) + MiniBatchKMeans(40)"]
        E2 --> PCA["data/models/pca_reducer.pkl (9,2 KB)<br/>Pipeline: normalizacja + PCA 3D<br/>+ data/models/pca_meta.json (383 B)"]
        E2 --> CLUST["data/clusters.json<br/>40 klastrów + kolory HEX (1,6 KB)"]
        E2 --> META["data/metadata.db<br/>SQLite + indeks FTS5 (~782 MB)"]
        E2 --> VIZ["data/viz_data.arrow<br/>Lekka chmura 3D (3,1 MB)"]
        E0 --> E3["Etap 3: Generowanie atlasów<br/>be.pipeline.generate_atlases<br/>sortowanie (cluster, video_id, path, x)"]
        VIZ --> E3
        META --> E3
        E3 --> ATL["data/atlases/atlas_0000..0180.webp<br/>181 atlasów 2048×2048 px (~142 MB)"]
        E3 -.->|"aktualizacja atlas_id, tile_index"| VIZ
        E3 -.->|"aktualizacja atlas_id, tile_index"| META
    end

    subgraph ONLINE["Serwer Runtime FastAPI (Etap 4: src/be/main.py)"]
        PCA --> API["FastAPI API (/api/*)"]
        CLUST --> API
        META --> API
        VIZ --> API
        ATL --> API
        IMG["POST /api/infer<br/>(obraz użytkownika)"] -->|"ClipFeatureExtractor (512D)<br/>+ pca_reducer.transform (3D)"| API
        VEC["POST /api/features<br/>(wektory 512D, bez CLIP/GPU)"] -->|"pca_reducer.transform (3D)"| API
        API <--> USERDB["data/user_samples.db (SQLite WAL)<br/>+ data/user_features.parquet<br/>+ data/uploads/"]
    end
```

---

## 2. Gdzie dzieje się „magia” CLIP i PCA (mapa kodu do obrony projektu)

Ta sekcja wskazuje dokładne miejsca w kodzie odpowiedzialne za ekstrakcję cech wizualnych **CLIP**, normalizację, redukcję wymiarowości **PCA 3D** oraz klasteryzację, wraz z rzeczywistymi metrykami z pełnego zbioru danych.

### 2.1. Magia CLIP — zamiana obrazu na wektor semantyczny 512D

Model `openai/clip-vit-base-patch32` (ViT-B/32) dzieli obraz `224×224` na siatkę `7×7` patchy `32×32 px` (49 tokenów + `[CLS]`), przepuszcza go przez enkoder wizyjny (768D) oraz warstwę `visual_projection` (768 → 512) i zwraca 512-wymiarowy wektor semantyczny. **Ten sam `ClipFeatureExtractor`** działa zarówno w potoku offline (Etap 1), jak i w API (`POST /api/infer`), co eliminuje rozjazd między treningiem a inferencją.

| Co się dzieje | Plik | Klasa / funkcja | Linie |
|---|---|---|---|
| Konfiguracja modelu (`openai/clip-vit-base-patch32`, `EMBEDDING_DIM=512`, `HF_HOME`) | `BE/src/be/config.py` | `Settings` | `L89`, `L98`, `L150`, `L155` |
| Automatyczny wybór urządzenia (`preferred` → `cuda` → `mps` → `cpu`) | `BE/src/be/services/feature_extractor.py` | `resolve_device()` | `L17–25` |
| Ładowanie wag modelu i procesora (najpierw offline `local_files_only=True`, fallback online; FP16 na CUDA, FP32 na MPS/CPU, `model.eval()`) | `BE/src/be/services/feature_extractor.py` | `ClipFeatureExtractor._load_pretrained()`, `load()` | `L78–127` |
| Preprocesing batchowy: szybkie dekodowanie `draft("RGB", (512, 512))` + `thumbnail((512, 512))` + `CLIPProcessor` (resize/crop 224×224, normalizacja kanałów) | `BE/src/be/pipeline/extract_features.py` | `VideoGameBunnyDataset.__getitem__()`, `ClipCollator.__call__()` | `L212–267` |
| **Forward pass CLIP** (`torch.no_grad()`, `torch.amp.autocast("cuda")`, `model.get_image_features(**device_inputs)`) — zwraca **surowe `np.float32 (B, 512)` bez L2** | `BE/src/be/services/feature_extractor.py` | `ClipFeatureExtractor.extract_inputs()` | `L129–152` |
| Ekstrakcja online dla pojedynczego obrazu PIL (używana w API) | `BE/src/be/services/feature_extractor.py` | `ClipFeatureExtractor.extract_pil()` | `L154–165` |

### 2.2. Magia normalizacji i PCA 3D — redukcja 512D → 3D

Zamiast ciężkiego i niedeterministycznego UMAP, redukcja wymiarowości jest realizowana przez deterministyczny `sklearn.pipeline.Pipeline` łączący opcjonalną normalizację z **`PCA(n_components=3, random_state=42)`**. Cały potok jest serializowany w jednym pliku `data/models/pca_reducer.pkl` (**9,2 KB** — dla porównania stary model UMAP zajmował **249 MB**), dzięki czemu API wykonuje dokładnie takie samo przekształcenie jak podczas treningu.

| Co się dzieje | Plik | Klasa / funkcja | Linie |
|---|---|---|---|
| Konfiguracja `PCA_COMPONENTS=3`, `EMBEDDING_NORM=auto`, `N_CLUSTERS=40` | `BE/src/be/config.py` | `_get_embedding_norm()`, `Settings` | `L63–73`, `L98–124` |
| Wczytanie macierzy embeddingów 512D jako ciągłej tablicy `np.float32` + mediana normy L2 | `BE/src/be/pipeline/train_reducer.py` | `_load_embeddings_float32()`, `main()` | `L32–42`, `L164–170` |
| **Strategia `EMBEDDING_NORM=auto`**: sprawdza medianę normy L2 wektorów wejściowych (`[0.95, 1.05]` → `l2`, `> 1.05` → `none`, `< 0.95` → `[WARN]` + `none`) | `BE/src/be/pipeline/train_reducer.py` | `_resolve_normalization()` | `L45–83` |
| **Budowa `Pipeline`** (`Normalizer(norm="l2")` lub `StandardScaler()` + `PCA(n_components=3, random_state=42)`) | `BE/src/be/pipeline/train_reducer.py` | `_build_reducer_pipeline()`, `main()` | `L86–92`, `L178–180` |
| **Trening i projekcja 512D → 3D** (`reducer.fit_transform(embeddings)`) + padding dla małych zbiorów | `BE/src/be/pipeline/train_reducer.py` | `main()`, `_pad_coords_3d()` | `L95–101`, `L188–189` |
| Obliczenie metryk jakości (`explained_variance_ratio_`, `silhouette_3d` na próbce ≤ 5000 pkt) | `BE/src/be/pipeline/train_reducer.py` | `main()`, `_compute_silhouette_3d()` | `L104–124`, `L192–199`, `L231–235` |
| **Klasteryzacja w 512D** (`MiniBatchKMeans` trenowany na wektorach 512D po kroku normalizacji, **nie** na 3D!) | `BE/src/be/pipeline/train_reducer.py` | `main()` | `L204–226` |
| Atomowy zapis `pca_reducer.pkl` (`joblib.dump`) i `pca_meta.json` | `BE/src/be/pipeline/train_reducer.py` | `main()` | `L237–255` |

> [!IMPORTANT]
> **Jak działa `EMBEDDING_NORM=auto` w praktyce?**
> `sklearn.decomposition.PCA` zawsze wewnętrznie centruje dane (odejmuje średnią `mean_`). Tryb `auto` dodatkowo sprawdza medianę normy L2 macierzy wejściowej:
> * Jeśli wektory w `raw_embeddings.parquet` są już znormalizowane jednostkowo (`0.95 <= median_norm <= 1.05`), `auto` wpina `Normalizer(norm="l2")` jako pierwszy krok `Pipeline`. Dzięki temu nowe, **surowe** wektory CLIP przesyłane przez API przechodzą najpierw przez L2, zanim trafią do PCA — zachowując pełną spójność przestrzeni!
> * Jeśli wektory są surowe (`median_norm > 1.05`), `auto` wybiera `effective_norm="none"` (samo PCA bez dodatkowego skalowania).

### 2.3. Rzeczywiste metryki modelu (z `data/models/pca_meta.json`) — liczby na obronę

| Metryka | Pełny zbiór (`pca_meta.json`) | Tryb testowy (`pca_meta_dry_run.json`) |
|---|---|---|
| Liczba próbek (`n_samples`) / klastrów (`n_clusters`) | **185 259** / **40** | **512** / **40** |
| Konfiguracja / efektywna normalizacja | `"auto"` → **`"l2"`** (`median_norm = 1.0`) | `"auto"` → **`"none"`** (`median_norm = 10.956`) |
| `explained_variance_ratio` (PC1, PC2, PC3) | **7,55%**, **7,29%**, **5,12%** | **9,81%**, **6,42%**, **5,89%** |
| Łączna wyjaśniona wariancja (`total_explained_variance`) | **19,97%** | **22,12%** |
| `silhouette_3d` (próbka ≤ 5000 pkt) | **`-0,0636`** | **`+0,2534`** |

**Dlaczego takie wyniki są naturalne (gotowa odpowiedź na pytania na obronie):**
1. **Dlaczego ~20% wariancji w 3D z 512D?** Embeddingi CLIP są gęstą reprezentacją wielomodalną, w której informacja semantyczna (gatunek, oświetlenie, HUD, postacie, sceneria) rozkłada się równomiernie po dziesiątkach wymiarów. Zachowanie ~20% wariancji w zaledwie 3 osiach liniowych jest typowe dla tej klasy modeli i wystarcza do uchwycenia globalnej struktury wizualnej przy zachowaniu pełnej deterministyczności oraz błyskawicznej projekcji nowych punktów w czasie rzeczywistym (`O(512 × 3)`).
2. **Dlaczego `silhouette_3d = -0,0636` jest ujemne na pełnym zbiorze?** 40 klastrów `MiniBatchKMeans` (liczebności od 1 041 do 6 920 próbek) jest trenowanych w **pełnej przestrzeni 512D**, aby grupowanie semantyczne było maksymalnie trafne. Metryka `silhouette_3d` ocenia natomiast separację tych 40 klastrów dopiero po rzucie liniowym na 3 osie PCA — w 3D tak wiele grup nieuchronnie na siebie nachodzi, mimo że w 512D są dobrze rozdzielone.

### 2.4. Magia CLIP + PCA w czasie rzeczywistym (Runtime API)

Przy starcie serwera (`BE/src/be/main.py`, `L33`) wywoływane jest `ml_service.initialize(load_clip=False)` — ładowany jest lekki `pca_reducer.pkl` (9,2 KB), natomiast model CLIP ładuje się **leniwie dopiero przy pierwszym żądaniu `POST /api/infer`**. Dzięki temu endpoint `POST /api/features` działa całkowicie bez CLIP i GPU.

* **Ścieżka 1 — `POST /api/infer` (obraz → CLIP 512D → PCA 3D → SQLite + Parquet):**
  1. `BE/src/be/api/routes.py` (`infer_new_sample`, `L280–367`): waliduje plik (typ `image/*`, ≤ 10 MB), zapisuje podgląd i miniaturę WebP (`_decode_and_store`, `L94–96` → `storage_service.py:L17–49`) i wywołuje `_infer_stored_preview_with_features()` (`L99–104`) w puli wątków (`run_in_threadpool`, `L307–309`).
  2. `BE/src/be/services/ml_service.py` (`extract_and_project`, `L167–173`): wywołuje `extract_image_feature()` (`L109–124` → leniwie ładuje `ClipFeatureExtractor` i uruchamia `extract_pil([image])[0]`), a następnie `project_features()` (`L126–165` → `self.reducer.transform(arr)` w `L151–153` / `L158–160`).
  3. `BE/src/be/api/routes.py` (`L326–351`) → `BE/src/be/infrastructure/database.py`: zapisuje rekord `(x, y, z)` do `user_samples.db` (`L81–93`) oraz wektor 512D do `user_features.parquet` (`L191–232`).
* **Ścieżka 2 — `POST /api/features` (wektory 512D → PCA 3D → SQLite + Parquet):**
  1. `BE/src/be/api/routes.py` (`ingest_features`, `L370–468`): waliduje batch 1–1000 wektorów (każdy dokładnie 512 skończonych liczb `float32`, brak `NaN`/`Inf`).
  2. `BE/src/be/api/routes.py` (`L393`) → `MLService.project_features()` (`ml_service.py:L126–165`): rzutuje macierz `(N, 512)` przez `self.reducer.transform(arr)` do `(N, 3)` bez ładowania CLIP.
  3. Zapis batchowy do `user_samples.db` (`database.py:L96–141`) i `user_features.parquet` (`database.py:L191–232`).

> [!NOTE]
> Nowe próbki użytkownika z `/api/infer` oraz `/api/features` otrzymują współrzędne `(x, y, z)`, ale **nie mają przypisywanego klastra (`cluster`)** — model `MiniBatchKMeans` nie jest serializowany ani ładowany w API.

---

## 3. Proces przetwarzania krok po kroku

Wszystkie etapy korzystają z centralnej konfiguracji w `BE/src/be/config.py`, która automatycznie ładuje plik `.env` z katalogu głównego projektu (za pomocą `os.environ.setdefault`, nie nadpisując zmiennych środowiskowych) niezależnie od bieżącego `cwd`. Konfiguracja wspiera m.in. tryb chmurowy (`IS_CLOUD = "SPACE_ID" in os.environ`), `VIZ_DATA_DIR`, `BATCH_SIZE` (dom. `512`), `NUM_WORKERS` (dom. `6`), `N_CLUSTERS` (dom. `40`), `PCA_COMPONENTS` (dom. `3`), `EMBEDDING_NORM` (dom. `auto`), `CORS_ORIGINS` oraz `MOCK_ML`.

Projekt obsługuje dwa tryby danych:
* **Pełny zbiór (`DRY_RUN=false`)** — zbiór treningowy `conversations.json` + wieloczęściowe archiwum obrazów (**185 259** unikalnych kadrów).
* **Tryb testowy (`DRY_RUN=true`)** — lekki podzbiór ewaluacyjny `eval.jsonl` + `eval_images.zip` (domyślnie ograniczony do `DRY_RUN_LIMIT=2048` kadrów), zapisujący artefakty ML i indeksy z dopiskiem `_dry_run` (natomiast `user_samples.db` i `uploads/` pozostają wspólne).

---

### Etap 0: Pobranie i rozpakowanie surowych danych

* **Źródło:** repozytorium `VideoGameBunny/Dataset` na Hugging Face Hub.
* **Skrypty:** `BE/data/raw_data/pobierz.py` (pobranie snapshotu przez `snapshot_download` z `local_dir="."` — wymaga uruchomienia z wnętrza `BE/data/raw_data/`) lub automatyczne pobieranie brakujących plików w `BE/src/be/pipeline/extract_features.py` przez `hf_hub_download`.
* **Co się dzieje:**
  1. Do `data/raw_data/` trafiają metadane `conversations.json` (~3,4 GB w formacie LLaVA/VideoGameBunny) oraz 6-częściowe archiwum obrazów `images.z01`–`images.z05` + `images.zip` (~61,8 GB). Jeśli lokalnie istnieje już pojedyncze `images_full.zip`, skrypt używa go z priorytetem nad `images.zip`.
  2. Archiwum obrazów jest jednorazowo rozpakowywane narzędziem `7z` (z fallbackiem na `7za`): `7z x ... -odata/raw_data/train_images -y` do `data/raw_data/train_images/`. W trybie `DRY_RUN=true` rozpakowywany jest plik `eval_images.zip` do `data/raw_data/eval_images/` przez `zipfile`.
* **Stan po etapie:** katalog `data/raw_data/` zajmuje łącznie ok. **179 GB** (archiwa + rozpakowane klatki JPG/PNG + pliki JSON/JSONL).

---

### Etap 1: Ekstrakcja cech wizualnych CLIP (`BE/src/be/pipeline/extract_features.py`)

Celem etapu jest zamiana każdego unikalnego kadru gry wideo w 512-wymiarowy wektor semantyczny CLIP za pomocą wspólnego `ClipFeatureExtractor` (`BE/src/be/services/feature_extractor.py`).

* **Wejście:** `data/raw_data/conversations.json` oraz obrazy w `data/raw_data/train_images/`.
* **Co po kolei się dzieje:**
  1. **Parsowanie i pre-deduplikacja metadanych:** skrypt wczytuje `conversations.json` i deduplikuje rekordy po względnej ścieżce obrazu (`record["image"]`, strategia *first-seen wins*), redukując wieloturowe konwersacje do 185 259 unikalnych kadrów.
  2. **Ekstrakcja opisów (`extract_caption`):** wybierany jest pierwszy dostępny opis w kolejności: `short_caption` → `text` → pierwsza wypowiedź roli `gpt`/`assistant` → pierwsza dowolna wypowiedź (w gałęzi fallbackowej usuwany jest tag `<image>`).
  3. **Indeksowanie plików (`BE/src/be/infrastructure/image_index.py`):** jednorazowy skan `os.scandir` buduje w pamięci case-insensitive `suffix_index` (pełna ścieżka i ostatnie 2 segmenty) oraz `basename_index` (sama nazwa pliku) do wyszukiwania w $O(1)$. `VideoGameBunnyDataset` dodatkowo wykonuje fail-fast sprawdzenie pierwszego rekordu przed startem ekstrakcji.
  4. **Równoległe dekodowanie i ekstrakcja:** `DataLoader` (`batch_size=512`, `num_workers=6`, `pin_memory` na CUDA) otwiera obrazy z podpowiedzią `img.draft("RGB", (512, 512))`, zmniejsza przez `thumbnail((512, 512), BILINEAR)` (bez `exif_transpose`; brakujące lub uszkodzone obrazy są pomijane jako `None` w `ClipCollator`), a `CLIPProcessor` przygotowuje tensory `(B, 3, 224, 224)`. Następnie `ClipFeatureExtractor` uruchamia `get_image_features()` na **CUDA** (FP16 + `autocast`), **Apple MPS** lub **CPU** (FP32) z obsługą offline przez `HF_HOME`.
  5. **Brak nadmiarowej normalizacji w kodzie:** `ClipFeatureExtractor` zwraca surowe wektory 512D (normalizacja została przeniesiona do Etapu 2). *(Uwaga: obecny na dysku pełny plik `data/raw_embeddings.parquet` pochodzi z wcześniejszego uruchomienia i ma wektory L2, co Etap 2 automatycznie wykrywa w trybie `EMBEDDING_NORM=auto`.)*
  6. **Atomowy zapis wyniku:** ramka jest sprawdzana pod kątem pustych komórek (`df["embedding"].isna().any()`) i zapisywana atomowo (`.parquet.tmp` + `os.replace`) do `data/raw_embeddings.parquet`.
* **Wyjście:** `data/raw_embeddings.parquet` (**380 MB**, **185 259** unikalnych wierszy).
* **Schemat pliku:** `sample_idx`, `image_path`, `category`, `caption`, `embedding` (lista 512 liczb zapisywana przez PyArrow jako `list<element: double>` / `float64` z powodu `feats.tolist()`, rzutowana z powrotem na `float32` w Etapie 2).

---

### Etap 2: Normalizacja, PCA 3D, klasteryzacja 512D i bazy (`BE/src/be/pipeline/train_reducer.py`)

* **Wejście:** `data/raw_embeddings.parquet`.
* **Co po kolei się dzieje:**
  1. **Wczytanie macierzy wektorów:** kolumna `embedding` jest konwertowana bezpośrednio do ciągłej macierzy `np.float32` o kształcie `(185259, 512)`.
  2. **Normalizacja (`EMBEDDING_NORM=auto|none|l2|standard`) i bezpośrednie `PCA(n_components=3)`:**
     * Wybrana normalizacja i `PCA(n_components=PCA_COMPONENTS, random_state=42)` tworzą jeden `sklearn.pipeline.Pipeline`, zapisywany atomowo do `data/models/pca_reducer.pkl` (**9,2 KB**).
     * Metryki i metadane redukcji (10 pól, m.in. `effective_norm`, `input_median_norm`, `explained_variance_ratio`, `total_explained_variance`, `silhouette_3d`) trafiają do `data/models/pca_meta.json` (**383 B**).
  3. **Klasteryzacja w 512D (`MiniBatchKMeans`):**
     * Na pełnych wektorach **512D** (po kroku normalizacji z `Pipeline`, jeśli aktywny) uruchamiany jest `MiniBatchKMeans(n_clusters=N_CLUSTERS, batch_size=4096, n_init=3, random_state=42)` (domyślnie 40 klastrów).
     * Dla każdego klastra generowany jest kolor HSV (`H = i/40, S = 0.75, V = 0.95` → HEX) i liczebność; wynik zapisywany jest atomowo do `data/clusters.json` (**1,6 KB**).
  4. **Budowa bazy metadanych SQLite + FTS5 (`data/metadata.db`, ~782 MB) oraz `data/viz_data.arrow` (3,1 MB):**
     * Tabela `samples` zawiera: `idx`, `sample_idx`, `image_path`, `video_id` (wyodrębniane regexem `^(.+?)_+frame`), `category`, `caption`, `x`, `y`, `z`, `cluster`, `atlas_id`, `tile_index` oraz indeksy `idx_samples_cluster` i `idx_samples_video_id`.
     * Tabela wirtualna `samples_fts` (`FTS5`, external content `content='samples'`, tokenizer `unicode61`, kolumny `caption, category, video_id, image_path`) obsługuje wyszukiwanie pełnotekstowe z rankingiem **BM25**.
     * Lekki plik `viz_data.arrow` (format Feather/Arrow IPC) zawiera 6 kolumn: `x, y, z` (`float32`), `cluster` (`uint16`), `atlas_id`, `tile_index` (`int32`).
     * **Zachowanie mapowań atlasów:** przy ponownym uruchomieniu `train_reducer.py` istniejące mapowania `atlas_id` i `tile_index` są odzyskiwane z `metadata.db` po `image_path`, o ile pliki `atlas_*.webp` istnieją na dysku.

---

### Etap 3: Generowanie atlasów tekstur WebP (`BE/src/be/pipeline/generate_atlases.py`)

Aby frontend 3D (WebGL/Three.js) wyświetlał miniatury dziesiątek tysięcy kadrów przy minimalnej liczbie zapytań HTTP i przełączeń tekstur, klatki są pakowane w arkusze tekstur (texture atlases).

* **Wejście:** `data/viz_data.arrow`, `data/metadata.db` oraz obrazy w `data/raw_data/train_images/`.
* **Co po kolei się dzieje:**
  1. Wczytanie ścieżek `image_path` (z `viz_data.arrow`, a gdy brak kolumny — z `metadata.db` posortowanych po `idx`) i zbudowanie indeksu plików (`image_index.py`).
  2. Usunięcie starych plików `atlas_*.webp`.
  3. **Optymalizacja kolejności pakowania (`pack_order`):** jeśli w `viz_data.arrow` istnieje kolumna `cluster`, kafelki są sortowane według klucza `(cluster, video_id, image_path, x)`, aby kadry z tych samych klastrów i gier trafiały na te same arkusze tekstur.
  4. **Wieloprocesowe renderowanie kafelków (`ProcessPoolExecutor`, konfigurowalne `NUM_WORKERS`, dom. `6`, `chunksize=64`):** każdy obraz jest otwierany z `img.draft("RGB", (128, 128))`, korygowany o EXIF (`exif_transpose`) i kadrowany przez `ImageOps.fit(..., (64, 64), LANCZOS)` do kwadratu **64×64 px**.
  5. **Pakowanie na płótna 32×32:** co **1 024** miniatury (`32 × 32`) wypełniają płótno **2048×2048 px**. Gotowe płótna są zapisywane w tle (`ThreadPoolExecutor(max_workers=2)`) atomowo jako `atlas_0000.webp` … `atlas_0180.webp` (`quality=80`, `method=4`).
  6. **Synchronizacja mapowań:** docelowe `atlas_id` i `tile_index` (`0..1023`; `-1` przy błędzie odczytu) zapisywane są atomowo do `data/viz_data.arrow` (Feather/Arrow IPC) oraz w transakcji in-place do `data/metadata.db`.
* **Wyjście:** **181 plików** w `data/atlases/` (~**142 MB**) oraz zaktualizowane `viz_data.arrow` i `metadata.db`.

---

### Etap 4: Gotowy serwer API FastAPI (`BE/src/be/`)

Architektura aplikacji webowej składa się z pięciu modułów/warstw:
* `src/be/config.py` — centralna konfiguracja i automatyczne ładowanie `.env`.
* `src/be/main.py` — aplikacja ASGI, cykl życia (`lifespan` wywołuje `ml_service.initialize(load_clip=False)`), middleware (`GZipMiddleware` od 1 KB, `CORSMiddleware`) oraz montowanie statycznych zasobów `CachedStaticFiles` (`Cache-Control: public, max-age=86400, immutable`).
* `src/be/api/routes.py` — endpointy REST pod `/api`, walidacja wejścia, ochrona przed path traversal w `/api/image` (`_validate_safe_rel_path`, `candidate.is_relative_to(base_dir)`, blokada `\x00` i `..`) oraz delegowanie operacji blokujących do puli wątków (`run_in_threadpool`).
* `src/be/domain/schemas.py` — kontrakty żądań i odpowiedzi w Pydantic v2.
* `src/be/services/` & `src/be/infrastructure/`:
  * `ClipFeatureExtractor` (`services/feature_extractor.py`): wspólny ekstraktor CLIP 512D (CUDA/MPS/CPU, offline `HF_HOME`).
  * `MLService` (`services/ml_service.py`): ładuje `models/pca_reducer.pkl` (bez fallbacku na `umap_reducer.pkl`) oraz leniwie `ClipFeatureExtractor` przy pierwszym `POST /api/infer`. W trybie `MOCK_ML=true` generuje deterministyczny wektor 512D z SHA-256 miniatury 32×32 i nadal korzysta z `pca_reducer.pkl`, jeśli ten istnieje (fallback `(arr[:, :3] * 5.0)` tylko przy jego braku).
  * `ImageStorageService` (`services/storage_service.py`): generuje UUID, koryguje EXIF i zapisuje w `data/uploads/` podgląd WebP (max `1280×1280 px`, quality 85) oraz miniaturę WebP (`128×128 px`, quality 80).
  * `database.py` (`infrastructure/database.py`): obsługuje jednocześnie `data/user_samples.db` (SQLite `WAL`) oraz atomowy zapis cech 512D do `data/user_features.parquet` (PyArrow, `threading.Lock`, deduplikacja po `id`, kompresja `snappy`).
  * `metadata_db.py` (`infrastructure/metadata_db.py`): odczyt `data/metadata.db` w trybie `?mode=ro`, zakresy 3D (`bounds`) i wyszukiwanie FTS5 (do 12 tokenów prefiksowych).
  * `image_index.py` (`infrastructure/image_index.py`): budowa i odpytywanie indeksu plików (`os.scandir`, `resolve_image_path`).

---

## 4. Zestawienie wszystkich endpointów API

Bazowy adres lokalny: `http://localhost:8000`.

| Metoda | Endpoint | Za co odpowiada | Źródło danych / Działanie pod spodem |
|---|---|---|---|
| `GET` | `/api/health` | Diagnostyka gotowości serwera i artefaktów | Sprawdza obecność `viz_data.arrow`, `metadata.db`, `clusters.json`, `pca_reducer.pkl`, `atlases/`, `user_features.parquet` oraz stan ML (`status="ok"` wymaga `viz_data`, `metadata_db`, `clusters` oraz reduktora lub `MOCK_ML=true`). |
| `GET` | `/api/meta` | Konfiguracja sceny 3D, kamery i metryki PCA | Zwraca `total_points` (185 259), `atlas_grid_size` (32), `atlas_tile_size` (64), `atlas_count` (181), `clusters_count` (40), `bounds` (`min`/`max` dla `x, y, z` z `metadata.db`) oraz `reducer_type`, `pca_explained_variance` i `silhouette_3d` z `pca_meta.json`. |
| `GET` | `/api/viz-data` | Pobranie całej chmury punktów 3D | Serwuje binarny plik `data/viz_data.arrow` (**3,1 MB**, `Content-Type: application/vnd.apache.arrow.file`, `Cache-Control: public, max-age=3600`). Indeks wiersza `i` jest identyfikatorem `{idx}`. |
| `GET` | `/api/clusters` | Legenda i kolory klastrów KMeans | Wczytuje `data/clusters.json` i zwraca listę 40 obiektów `{id, color, count}` (lub `[]` gdy plik nie istnieje). |
| `GET` | `/api/samples/{idx}` | Szczegóły pojedynczego punktu (lazy loading) | Pobiera z `metadata.db` rekord dla punktu `idx` (≥ 0): `sample_idx`, `image_path`, `image_url`, `video_id`, `category`, `caption`, `x, y, z`, `cluster`, `atlas_id`, `tile_index`. |
| `GET` | `/api/search` | Wyszukiwanie pełnotekstowe po zbiorze | Parametry: `q` (1–200 znaków, maks. 12 tokenów prefiksowych), `limit` (1–200, dom. 50), `offset` (≥ 0), `cluster` (opcjonalny). Przeszukuje indeks SQLite **FTS5** (`caption`, `category`, `video_id`, `image_path`) z rankingiem **BM25**. |
| `GET` | `/api/image` | Podgląd pojedynczego kadru ze zbioru bazowego | Parametr `path` (1–512 znaków). Chroniony przed path traversal w `routes.py`; skaluje plik z `train_images/` do max `800×800 px` (WebP, q=85), a przy braku surowych klatek wycina kafelek z `atlases/atlas_*.webp` (q=90). Nagłówek `Cache-Control: public, max-age=86400, immutable`. |
| `GET` | `/api/atlases/{filename}` | Statyczne arkusze tekstur z miniaturami | Serwuje `data/atlases/atlas_XXXX.webp` (siatka 32×32 po 64×64 px) z `Cache-Control: public, max-age=86400, immutable`. |
| `GET` | `/api/user-samples` | Lista próbek dodanych przez użytkowników | Zwraca wszystkie rekordy z `data/user_samples.db` (`ORDER BY created_at DESC`; dla próbek z `/api/features` `image_url` i `thumb_url` są puste). |
| `POST` | `/api/features` | Przepływ `cechy -> serwer -> plik` (bez CLIP/GPU) | Kod `201 Created`. Przyjmuje 1–1000 próbek (`samples: [{sample_id?, embedding (512 skończonych floatów), category ≤ 100, caption ≤ 500}]`), rzutuje przez `PCA 3D` (`pca_reducer.pkl`) i zapisuje w `user_samples.db` + `user_features.parquet`. |
| `GET` | `/api/features/export` | Eksport wektorów cech użytkowników | Zwraca plik Parquet `data/user_features.parquet` (`application/vnd.apache.parquet`, `404` gdy brak pliku). |
| `POST` | `/api/infer` | Upload obrazu, ekstrakcja CLIP i projekcja PCA 3D | Kod `201 Created`. Przyjmuje `multipart/form-data` (`file` `image/*` ≤ 10 MB, `category` ≤ 100, `caption` ≤ 500). Zapisuje podgląd i miniaturę WebP w `data/uploads/`, uruchamia `ClipFeatureExtractor` na podglądzie WebP, rzutuje przez `PCA 3D`, zapisuje w `user_samples.db` i `user_features.parquet`. |
| `GET` | `/api/uploads/{filename}` | Statyczne obrazy i miniatury użytkowników | Serwuje `{id}.webp` (max `1280×1280 px`) i `{id}_thumb.webp` (`128×128 px`) z `data/uploads/` z cache 24 h `immutable`. |
| `GET` | `/docs`, `/redoc`, `/openapi.json` | Dokumentacja Swagger UI / ReDoc / OpenAPI 3.x | Generowane automatycznie przez FastAPI na podstawie schematów Pydantic. |

---

## 5. Podsumowanie artefaktów w katalogu `BE/data/`

| Plik / Katalog | Etap powstania | Rozmiar (pełny zbiór) | Rola w systemie |
|---|---|---|---|
| `data/raw_data/` | Etap 0 | ~179 GB | Surowe archiwa, rozpakowane kadry (`train_images/`) i `conversations.json` (opcjonalne przy działającym API dzięki fallbackowi `/api/image` do atlasów). |
| `data/huggingface_cache/` | Etap 0 / 1 | 4,3 GB | Lokalny cache wag modelu CLIP (`openai/clip-vit-base-patch32`) i zasobów HF (umożliwia tryb offline). |
| `data/raw_embeddings.parquet` | Etap 1 | 380 MB | Macierz 185 259 wektorów 512D + metadane. |
| `data/models/pca_reducer.pkl` | Etap 2 | **9,2 KB** | Zserializowany `sklearn.pipeline.Pipeline` (`Normalizer(l2)` + `PCA(n_components=3)`) używany przez `/api/infer` i `/api/features`. |
| `data/models/pca_meta.json` | Etap 2 | **383 B** | Metadane i metryki redukcji PCA 3D (`explained_variance_ratio`, `total_explained_variance`, `silhouette_3d`, `effective_norm`, itp.) dla `/api/meta`. |
| `data/metadata.db` | Etap 2 (+ akt. Etap 3) | 782 MB | Baza SQLite + FTS5 dla `/api/meta`, `/api/samples/{idx}`, `/api/search` oraz fallbacku `/api/image`. |
| `data/clusters.json` | Etap 2 | **1,6 KB** | Definicje 40 klastrów `MiniBatchKMeans` (ID, kolor HEX, liczebność) dla `/api/clusters`. |
| `data/viz_data.arrow` | Etap 2 (+ akt. Etap 3) | **3,1 MB** | Lekka chmura punktów 3D (Feather/Arrow IPC) dla `/api/viz-data`. |
| `data/atlases/` | Etap 3 | 142 MB | 181 atlasów tekstur `atlas_0000..0180.webp` dla `/api/atlases/{filename}` oraz fallbacku `/api/image`. |
| `data/user_samples.db` | Etap 4 (runtime) | 16 KB (rośnie) | Baza SQLite (`WAL`) z punktami `(x, y, z)` i metadanymi próbek dodanych przez `/api/infer` i `/api/features`. |
| `data/user_features.parquet` | Etap 4 (runtime) | 7,8 KB (rośnie) | Plik Parquet (Snappy) z wektorami cech 512D użytkowników (eksportowany przez `/api/features/export`). |
| `data/uploads/` | Etap 4 (runtime) | 132 KB (rośnie) | Podglądy i miniatury WebP przesłane przez `POST /api/infer`. |

*(Na dysku mogą dodatkowo znajdować się artefakty testowe `*_dry_run*` oraz starsze, nieużywane już przez kod pliki archiwalne: `data/models/umap_reducer.pkl` — 249 MB oraz `data/metadata_cache.parquet` — 210 MB.)*

---

## 6. Kolejność uruchamiania od zera

Wszystkie komendy `uv` należy uruchamiać z katalogu `BE/` (gdzie znajdują się `pyproject.toml` i `uv.lock`, Python `>=3.13,<3.14`):

```bash
cd BE

# 1. Instalacja zależności
uv sync

# 2. Potok ML (kolejno)
uv run python -m be.pipeline.extract_features   # Etap 1: pobranie + ekstrakcja CLIP -> raw_embeddings.parquet
uv run python -m be.pipeline.train_reducer      # Etap 2: normalizacja + PCA 3D, KMeans 512D, metadata.db, viz_data.arrow
uv run python -m be.pipeline.generate_atlases   # Etap 3: atlasy WebP + aktualizacja indeksów

# 3. Uruchomienie serwera API
uv run uvicorn be.main:app --host 127.0.0.1 --port 8000 --reload
```

Przydatne tryby uruchomienia podczas prezentacji / testów:
* **Szybki przebieg testowy:** `DRY_RUN=true` (pracuje na `eval.jsonl` + `eval_images.zip` i osobnych plikach `*_dry_run*`).
* **Demo API bez ładowania wag CLIP / GPU:** `MOCK_ML=true uv run uvicorn be.main:app --host 127.0.0.1 --port 8000` (nadal używa prawdziwego `pca_reducer.pkl`).
