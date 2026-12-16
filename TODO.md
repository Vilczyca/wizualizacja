# TODO — Uwagi i plan prac

## Architektura i uproszczenie pipeline'u
- [x] **Zastosować PCA zamiast UMAP** — na ten etap projektu PCA będzie lepszym i prostszym wyborem.
- [x] **Zredukować wymiary PCA do 3D** i oprzeć dalsze działanie na tej technice.
- [x] **Uprościć pipeline (nie przekombinowywać)** — zrezygnować ze zbędnych, nadmiarowych kroków (np. dokładania UMAP, wielokrotnej normalizacji przed i po PCA).
- [x] **Ustalić i ujednolicić miejsce ekstrakcji cech** — jasno określić przepływ: `cechy -> serwer -> plik`.

## Backend
- [x] **Przejrzeć kwestię normalizacji** — obecna normalizacja nie jest idealna dla tego projektu i potrafi zniekształcać wyniki; rozważyć jej zmianę lub usunięcie.
- [x] **Sprawdzić miejsce ewentualnej normalizacji** — jeśli normalizacja ma zostać, rozważyć przeniesienie jej w miejsce `train_reducer`.
- [x] **Zaimplementować/utrzymać redukcję PCA do 3 wymiarów** zamiast UMAP.
- [x] **Uporządkować zapis/przepływ danych** (`cechy -> serwer -> plik`).
- [x] **Hosting lokalny** — można hostować projekt lokalnie (zwracać uwagę na poprawność działania i wyników).

## Frontend
- [ ] **Pokolorować kropki na wizualizacji** (np. rozważyć grupowanie i kolorowanie po nazwie gry).
- [ ] **Dodać / zastosować metrykę** pozwalającą zweryfikować, czy wizualizacja i grupowanie faktycznie mają sens i działają poprawnie.

## Harmonogram i integracja
- [ ] **Przed świętami:** połączyć całość (BE + FE) w działający, spójny system (dopuszczalne drobne niedociągnięcia, ważne żeby działało end-to-end).
- [ ] **Etap końcowy:** weryfikacja wyników (na podstawie metryk i obserwacji) oraz wprowadzenie poprawek.
