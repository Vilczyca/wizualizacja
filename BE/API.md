# Dokumentacja API Backend (`BE`)

Bazowy URL lokalnie: `http://localhost:8000`
Interaktywny Swagger UI (OpenAPI): `http://localhost:8000/docs`

Wszystkie odpowiedzi JSON i Arrow obsługują kompresję `gzip` (`GZipMiddleware`).

---

## Przegląd endpointów

| Metoda | Ścieżka | Opis |
|---|---|---|
| `GET` | `/api/health` | Diagnostyka dostępności artefaktów oraz stanu serwisu ML |
| `GET` | `/api/meta` | Konfiguracja sceny 3D, atlasów i zakresy współrzędnych |
| `GET` | `/api/viz-data` | Lekki plik Apache Arrow (~2,4 MB) z punktami 3D chmury |
| `GET` | `/api/clusters` | Lista klastrów KMeans z kolorami HEX i liczebnością |
| `GET` | `/api/samples/{idx}` | Pełne metadane pojedynczego punktu (leniwe ładowanie po kliknięciu) |
| `GET` | `/api/search` | Wyszukiwanie pełnotekstowe (SQLite FTS5) po opisach, kategoriach i nazwach plików |
| `GET` | `/api/image` | Podgląd pojedynczego kadru ze zbioru bazowego (WebP do 800 px lub wycinek z atlasu) |
| `GET` | `/api/atlases/{filename}` | Statyczne atlasy tekstur WebP (np. `atlas_0000.webp`) |
| `GET` | `/api/user-samples` | Lista próbek dodanych przez użytkowników |
| `POST` | `/api/features` | Przyjęcie wektorów cech CLIP 512D, projekcja PCA 3D i zapis do `user_samples.db` oraz `user_features.parquet` |
| `GET` | `/api/features/export` | Pobranie pliku Parquet `user_features.parquet` z wektorami cech próbek użytkowników |
| `POST` | `/api/infer` | Upload nowego obrazu, ekstrakcja CLIP 512D, projekcja PCA 3D oraz zapis w `user_samples.db` i `user_features.parquet` |
| `GET` | `/api/uploads/{filename}` | Statyczne pliki podglądu i miniatur próbek użytkowników |

---

## Szczegóły endpointów

### 1. `GET /api/health`
Lekki endpoint diagnostyczny (wykorzystywany również przez `HEALTHCHECK` w `BE/Dockerfile`) sprawdzający dostępność wymaganych artefaktów na dysku (`viz_data.arrow`, `metadata.db`, `clusters.json`, `models/pca_reducer.pkl`, katalog `atlases/`) oraz gotowość warstwy ML (w tym tryb `MOCK_ML`).

---

### 2. `GET /api/meta`
Zwraca globalne metadane zbioru, parametry siatki atlasów i zakres współrzędnych 3D (`bounds`) do ustawienia kamery.

**Odpowiedź `200 OK`:**
```json
{
  "total_points": 185259,
  "atlas_grid_size": 32,
  "atlas_tile_size": 64,
  "atlas_count": 181,
  "clusters_count": 40,
  "bounds": {
    "min": [-4.804, -14.696, -12.808],
    "max": [27.080, 16.541, 23.184]
  }
}
```
- `404 Not Found` — brak wygenerowanej bazy `metadata.db`.

---

### 3. `GET /api/viz-data`
Zwraca lekki binarny plik **Apache Arrow / Feather** (~2,4 MB dla 185k punktów) do bezpośredniego wczytania np. przez `apache-arrow` w JS.

**Nagłówki odpowiedzi:**
- `Content-Type: application/vnd.apache.arrow.file`
- `Cache-Control: public, max-age=3600`

**Schemat kolumn:**
| Kolumna | Typ Arrow | Opis |
|---|---|---|
| `x` | `float32` | Współrzędna X w przestrzeni PCA 3D |
| `y` | `float32` | Współrzędna Y w przestrzeni PCA 3D |
| `z` | `float32` | Współrzędna Z w przestrzeni PCA 3D |
| `cluster` | `uint16` | ID klastra (odpowiada `id` z `/api/clusters`) |
| `atlas_id` | `int32` | Numer atlasu (`0..atlas_count-1`, `-1` gdy brak) |
| `tile_index` | `int32` | Pozycja kafelka w atlasie (`0..1023`, `-1` gdy brak) |

Indeks wiersza `i` w pliku Arrow odpowiada dokładnie parametrowi `{idx}` w `GET /api/samples/{idx}`.

---

### 4. `GET /api/clusters`
Zwraca listę klastrów KMeans do kolorowania chmury punktów i legendy.

**Odpowiedź `200 OK`:**
```json
[
  { "id": 0, "color": "#f23c3c", "count": 2538 },
  { "id": 1, "color": "#f2583c", "count": 4120 }
]
```

---

### 5. `GET /api/samples/{idx}`
Zwraca pełne metadane wybranego punktu z bazy SQLite (do wywołania dopiero po kliknięciu lub najechaniu punktu na scenie 3D).

**Parametry ścieżki:**
- `idx` (`int`, `>= 0`) — indeks wiersza z `viz_data.arrow`.

**Odpowiedź `200 OK`:**
```json
{
  "idx": 0,
  "sample_idx": "1e8aa6a6-18b5-43ed-a364-252c38bedc3f",
  "image_path": "./images/p0I7ccItmv8_frame_393482.jpg",
  "image_url": "/api/image?path=./images/p0I7ccItmv8_frame_393482.jpg",
  "video_id": "p0I7ccItmv8",
  "category": "",
  "caption": "The image shows a first-person perspective scene...",
  "x": 6.4137425,
  "y": 7.9083877,
  "z": 8.324497,
  "cluster": 25,
  "atlas_id": 0,
  "tile_index": 0
}
```
- `404 Not Found` — punkt o podanym `idx` nie istnieje lub brak `metadata.db`.

---

### 6. `GET /api/search`
Wyszukiwanie pełnotekstowe (SQLite **FTS5**, ranking **BM25**) po opisach (`caption`), kategoriach (`category`), `video_id` oraz nazwach plików (`image_path`).

**Parametry query:**
- `q` (`string`, wymagany, 1–200 znaków) — fraza wyszukiwania (np. `snowy cave`)
- `limit` (`int`, domyślnie `50`, zakres `1..200`) — liczba wyników
- `offset` (`int`, domyślnie `0`, `>= 0`) — paginacja
- `cluster` (`int`, opcjonalny, `>= 0`) — zawężenie wyników do jednego klastra

**Przykład:**
```http
GET /api/search?q=snowy+cave&limit=20&offset=0
```

**Odpowiedź `200 OK`:** tablica obiektów o tej samej strukturze co `GET /api/samples/{idx}` (każdy wynik zawiera `idx`, `x`, `y`, `z`, `image_url`, `caption` itd.).

---

### 7. `GET /api/image`
Zwraca pojedynczy zrzut ekranu ze zbioru bazowego przeskalowany do maksymalnie 800 px w formacie WebP.

Jeśli na serwerze nie ma pełnego katalogu surowych klatek (`raw_data/train_images/`), endpoint automatycznie korzysta z mechanizmu **fallback** i wycina odpowiedni kafelek z `atlases/atlas_*.webp` na podstawie `atlas_id` oraz `tile_index` zapisanych w `metadata.db`.

**Parametry query:**
- `path` (`string`, wymagany) — wartość `image_path` zwrócona przez `/api/samples/{idx}` lub `/api/search`.

**Odpowiedź `200 OK`:**
- `Content-Type: image/webp`
- `Cache-Control: public, max-age=86400, immutable`
- `400` / `403` / `404` — błędna, niedozwolona lub nieistniejąca ścieżka (oraz brak obrazu w surowych plikach i atlasach).

---

### 8. `GET /api/atlases/{filename}`
Statyczne pliki tekstur z miniaturami kadrów (`atlas_0000.webp`, `atlas_0001.webp`, …).

- `Content-Type: image/webp`
- `Cache-Control: public, max-age=86400, immutable`
- Nazwa pliku dla punktu: `` `atlas_${String(atlas_id).padStart(4, "0")}.webp` ``
- Współrzędne kafelka w siatce `G = atlas_grid_size` (domyślnie `32`, rozmiar kafelka `64×64` px):
  - `col = tile_index % G`
  - `row = Math.floor(tile_index / G)`
  - `u0 = col / G`, `v0 = row / G`, rozmiar kafelka UV = `1 / G`

---

### 9. `GET /api/user-samples`
Zwraca listę wszystkich próbek dodanych przez użytkowników (zarówno przez `POST /api/infer`, jak i `POST /api/features`), posortowaną od najnowszych.

**Odpowiedź `200 OK`:**
```json
[
  {
    "id": "a1b2c3d4e5f678901234567890abcdef",
    "x": 4.12,
    "y": -1.34,
    "z": 8.01,
    "category": "RPG",
    "caption": "Zrzut ekranu z walki z bossem",
    "image_url": "/api/uploads/a1b2c3d4e5f678901234567890abcdef.webp",
    "thumb_url": "/api/uploads/a1b2c3d4e5f678901234567890abcdef_thumb.webp",
    "created_at": "2026-11-18T18:30:00+00:00"
  }
]
```

---

### 10. `POST /api/features`
Realizuje przepływ `cechy -> serwer -> plik` bez konieczności ładowania modelu CLIP ani użycia GPU po stronie serwera. Przyjmuje gotowe wektory cech CLIP 512D, rzutuje je na serwerze za pomocą wytrenowanego potoku `PCA 3D` (`models/pca_reducer.pkl`) oraz zapisuje zarówno rekordy w `user_samples.db`, jak i wektory cech w pliku Parquet `user_features.parquet`.

**Body (`application/json`):**
```json
{
  "samples": [
    {
      "sample_id": "optional-custom-id",
      "embedding": [0.012, -0.045, "... (512 wartości float)"],
      "category": "RPG",
      "caption": "Opis próbki"
    }
  ]
}
```
- `sample_id` (`string`, opcjonalny) — własny identyfikator próbki (jeśli pominięty, generowany jest automatycznie).
- `embedding` (`list[float]`, wymagany) — wyekstrahowany 512-wymiarowy wektor cech CLIP.
- `category` (`string`, opcjonalny) — kategoria próbki.
- `caption` (`string`, opcjonalny) — opis próbki.

**Odpowiedź `201 Created`:** zrzutowane współrzędne 3D oraz zapisane rekordy próbek.
- `400` / `422` — nieprawidłowy wymiar wektora lub błędny format danych wejściowych.
- `500` — błąd projekcji PCA 3D lub zapisu do bazy / Parquet.

---

### 11. `GET /api/features/export`
Pozwala pobrać plik Parquet `user_features.parquet` zawierający wektory cech CLIP 512D oraz powiązane metadane próbek dodanych przez użytkowników.

- `200 OK` — binarny plik `user_features.parquet`.
- `404 Not Found` — plik `user_features.parquet` nie został jeszcze utworzony.

---

### 12. `POST /api/infer`
Przyjmuje obraz w `multipart/form-data`, uruchamia wspólną ekstrakcję cech CLIP 512D (`ClipFeatureExtractor`) i projekcję `PCA 3D`, zapisuje podgląd oraz miniaturę WebP w `/api/uploads/`, rekord w `user_samples.db` oraz wektor cech w `user_features.parquet`.

**Body (`multipart/form-data`):**
- `file` (wymagany, `image/*`, max 10 MB) — plik graficzny
- `caption` (`string`, opcjonalny, max 500 znaków) — opis obrazu
- `category` (`string`, opcjonalny, max 100 znaków) — kategoria obrazu

**Odpowiedź `201 Created`:** pojedynczy obiekt w formacie jak w `GET /api/user-samples`.
- `400 Bad Request` — plik nie jest obrazem lub jest uszkodzony
- `413 Payload Too Large` — plik przekracza 10 MB
- `500 Internal Server Error` — błąd inferencji AI lub zapisu do bazy / Parquet

---

### 13. `GET /api/uploads/{filename}`
Statyczne pliki podglądów (`{id}.webp`) oraz miniatur (`{id}_thumb.webp`) dodanych przez użytkowników.
- `Cache-Control: public, max-age=86400, immutable`

---

## Zalecany przepływ integracji na frontendzie

1. **Weryfikacja gotowości i inicjalizacja**: sprawdź `GET /api/health`, następnie pobierz `GET /api/meta`, `GET /api/clusters`, `GET /api/viz-data` (~2,4 MB) i `GET /api/user-samples`.
2. **Render 3D**: narysuj chmurę punktów z `viz_data.arrow`, kolorując punkty po `cluster` (kolory z `/api/clusters`), a przy zbliżeniu doładowuj atlasy z `/api/atlases/atlas_XXXX.webp`.
3. **Interakcja (kliknięcie punktu `i`)**: wywołaj `GET /api/samples/{i}` po opis/metadane oraz załaduj duży podgląd z zwróconego `image_url`.
4. **Wyszukiwanie**: wywołaj `GET /api/search?q=...` i podświetl na chmurze 3D zwrócone indeksy `idx`.
5. **Dodanie obrazu lub gotowych cech**:
   - wyślij formularz na `POST /api/infer` i dodaj zwrócony punkt (`x, y, z`, `thumb_url`, `image_url`) do sceny, lub
   - wyślij gotowe wektory 512D na `POST /api/features` (a zebrane wektory użytkowników możesz pobrać przez `GET /api/features/export`).
