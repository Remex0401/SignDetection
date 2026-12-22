# SignDetection — traffic sign detection

A computer vision project comparing two single-class YOLO26n detectors: **realne** (trained on manually annotated road footage) and **czyste** (trained on sign graphics composited onto synthetic backgrounds). Both use the same starting weights, training settings, and real validation and test sets. The detector locates signs; it does not classify sign types.

## Quick start

Python 3.13 (local environment: 3.13.5). In Windows PowerShell, from the cloned repository:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe znaki.py --video "C:/Videos/my road.mp4" --models both --device cpu
```

On Linux/macOS, use `python3 -m venv .venv` and `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`. Replace the example path with your own video. The output MP4 (no audio) is saved in `wyniki/`, with **REALNE on the left** and **CZYSTE on the right**. Use `--models realne` or `--models czyste` for a single model. The current local experiment is `20261222_181409`; its saved weights must be available to run inference. No dataset, reference images, or training is needed for inference.

![Actual YOLO predictions on a synthetic comparison frame](docs/comparison-preview.jpg)

*Historical example generated on CPU using the original model pair (20261205_153208) on a synthetic training image (0025.jpg). It illustrates the output format, not independent evaluation or results on real road footage. Run the command above with your own publishable clip to generate a road-footage preview using the current weights.*

## Results

| Model | mAP@50 | mAP@50–95 |
| --- | ---: | ---: |
| Realne (real footage) | 0.468 | 0.150 |
| Czyste (original synthetic images, historical) | 0.003 | 0.001 |
| Czyste (synthetic images with road markings, current) | 0.025 | 0.006 |

Sources: [original experiment](eksperymenty/20261205_153208/porownanie.txt) and [current experiment](eksperymenty/20261222_181409/porownanie.txt). Held-out test: **14 annotated frames from one video** (24 signs); this small sample is not evidence of general performance. A [separate diagnostic](eksperymenty/20261222_181409/diagnostyka_tla.txt) on 55 validation background frames found detections in 6/55 frames for `realne`, 41/55 for the original `czyste` and 54/55 for the current `czyste` (confidence threshold 0.25). The current synthetic variant has more false detections on background frames despite its higher test mAP. This is not a test-set result.

---

# Dokumentacja projektu (PL)

Program wykrywa **położenie pionowych znaków drogowych na filmie**. Każda tarcza powinna dostać własną ramkę. Detektor ma jedną klasę `znak` (numer `0`), więc ramka oznacza „tu może być znak”. Program porównuje dwa detektory YOLO: `realne`, uczony na oznaczonych klatkach z filmów, i `czyste`, uczony na grafikach wklejonych na sztuczne tła.

## 1. Szybki start

Zainstaluj zależności w środowisku wirtualnym według instrukcji Quick start powyżej. Wersje w `requirements.txt` odpowiadają lokalnemu środowisku z Pythonem 3.13.5. Analiza działa bez GPU (`--device cpu`). Bez tego argumentu Ultralytics wybiera urządzenie automatycznie.

```bash
python znaki.py --video "ścieżka do filmu.mp4" --models both --device cpu
```

Polecenia w dalszej części zakładają aktywne środowisko wirtualne. `python znaki.py --help` opisuje dostępne argumenty. `--experiment` przyjmuje identyfikator w `eksperymenty/` lub ścieżkę do katalogu eksperymentu. Analiza wymaga tylko filmu, zainstalowanych zależności i wag `best.pt` wybranych modeli.

Dotychczasowe menu jest nadal dostępne przez `python znaki.py`:

1. Wybierz numer filmu albo wklej jego pełną ścieżkę. Lista automatyczna jest opcjonalna i korzysta z folderów `filmy` i `filmy_nowe` obok katalogu repozytorium.
2. Wybierz **1. Trenuj**, jeśli chcesz dodać oznaczenia i ponownie nauczyć oba detektory. Wybierz **2. Analizuj**, jeśli chcesz użyć zapisanych wag i dostać MP4 z ramkami.
3. W analizie naciśnij **1** dla `realne`, **2** dla `czyste` lub **Enter** dla obu. Po zapisie konsola poda ścieżkę do filmu w `wyniki/`.

### Konfiguracja treningu

Skopiuj wcześniejszy zbiór YOLO i grafiki wzorcowe do lokalnych katalogów `dataset_v2/` i `wzorce/` w repozytorium albo wskaż ich lokalizację, uruchamiając menu:

```bash
python znaki.py --dataset "ścieżka do dataset_v2" --patterns "ścieżka do wzorców"
```

Zachowaj układ `dataset_v2/images/train/*.jpg`, `dataset_v2/labels/train/*.txt` oraz analogiczny podział `test`. W `dane/` są nowsze klatki treningowe i wspólna walidacja w podfolderach nazw filmów. Trening wymaga oznaczonego zbioru train (z `dane/` i/lub starszego zbioru), val (z `dane/`), test (z `dataset_v2/`), grafik wzorcowych oraz `yolo26n.pt`. Brakujący podział jest zgłaszany z jego konkretną ścieżką. Ewaluacja odbywa się automatycznie po nowym treningu; nie ma osobnego trybu ponownej ewaluacji historycznych wag.

Aby wytrenować od nowa wyłącznie `czyste` i porównać go z niezmienionym `realne`:

```bash
python znaki.py --retrain-clean --experiment 20261205_153208 --dataset "ścieżka do dataset_v2" --patterns "ścieżka do wzorców" --device cpu
```

Polecenie tworzy nowy eksperyment, sprawdza zgodność list klatek ze wskazanym przebiegiem, kopiuje `realne/weights/best.pt` i trenuje `czyste` od wspólnych wag startowych. Nie nadpisuje starszych eksperymentów. Taki przebieg ma znacznik `niepromowany.txt` i można wybrać go jawnie przez `--experiment`, bez zmiany modelu domyślnego. Opcja `--road-markings` włącza eksperymentalne syntetyczne oznakowanie jezdni jako tło.

## 2. Gdzie co jest

Główny katalog to sklonowane repozytorium `SignDetection`:

```text
SignDetection/
├── znaki.py                 menu, trening, porównanie i zapis MP4
├── klatki.py                wyciąganie zdjęć i ręczne rysowanie ramek
├── requirements.txt        wersje zależności
├── dane.py                  wybór danych i generator sztucznych zdjęć
├── yolo26n.pt               wspólne wagi startowe
├── dane/
│   ├── images/train/<film>/ zdjęcia do oznaczania
│   ├── labels/train/<film>/ zapisane ramki lub puste etykiety tła
│   ├── images/val/<film>/   zdjęcia walidacyjne
│   └── labels/val/<film>/   etykiety walidacyjne
├── eksperymenty/<data_godzina>/
│   ├── train_realne.txt     ścieżki do klatek użytych przez model realne
│   ├── train_czyste.txt     ścieżki do wygenerowanych JPG
│   ├── val.txt, test.txt    wspólne listy do walidacji i testu
│   ├── realne.yaml         konfiguracja YOLO dla modelu realne
│   ├── czyste.yaml         konfiguracja YOLO dla modelu czyste
│   ├── sztuczne/           wygenerowane JPG i ich etykiety TXT
│   ├── realne/weights/     best.pt i last.pt modelu realne
│   ├── czyste/weights/     best.pt i last.pt modelu czyste
│   └── porownanie.txt      metryki obu modeli na wspólnym teście
└── wyniki/                  MP4 z ramkami; mogą tu też być starsze podglądy JPG
```

| Ścieżka / konfiguracja | Jak program z niej korzysta |
| --- | --- |
| `../filmy`, `../filmy_nowe` | Opcjonalne foldery na potrzeby listy w menu. Można podać dowolną ścieżkę do własnego filmu. |
| `dataset_v2/` lub `--dataset` | Wcześniejsze etykiety i zdjęcia z treningu oraz odłożony test. |
| `wzorce/` lub `--patterns` | Grafiki JPG, JPEG, PNG i WebP do modelu `czyste`. Kody zaczynające się od `A-`, `B-`, `C-` lub `D-` w nazwie pliku albo podfolderu. Źródła grafik zachowaj wraz ze zbiorem wzorców. |

Folder `trening` pochodzi ze starszego przebiegu. Obecne menu wybiera modele z `eksperymenty`. Historyczne YAML, manifesty i raporty pozostają niezmienionym zapisem przebiegów, nawet gdy wskazują ścieżki z innego komputera. Analiza ich nie odczytuje. Nowe treningi generują manifesty i YAML z aktualnych ścieżek bez modyfikowania wcześniejszych eksperymentów.

### Rozmiar repozytorium

Najwięcej miejsca zajmuje `dane/` (około 337 MiB lokalnie). Przed rozbudową zbioru warto przechowywać pełne nagrania, klatki i etykiety train/val/test oraz wzorce poza Git (np. na NAS lub w wersjonowanym archiwum danych), zachowując podział według filmów. W repozytorium można zostawić dokumentację formatu, niewielką licencjonowaną próbkę, raporty i obie wagi `best.pt` potrzebne do demonstracji. Starsze `last.pt` i wygenerowane zbiory syntetyczne warto archiwizować razem z eksperymentami. Obecne śledzone pliki nie są usuwane; przed migracją danych trzeba zaplanować ich kopię i dostęp przez konfigurację treningu.

## 3. Jak oznaczyć nowy film

1. Wybierz nagranie, którego chcesz użyć do **treningu**, i wejdź w **1. Trenuj**.
2. Program zapisze około jednej pełnej klatki na sekundę. Dla filmu 25 FPS zapisze klatki o numerach `0`, `25`, `50`, `75` itd. Jeśli zdjęcia są już na dysku, zachowa je.
3. Kliknij okno z obrazem i przeciągnij lewym przyciskiem myszy prostokąt wokół każdej widocznej tarczy. Na jednym ujęciu można narysować kilka ramek. Dwa znaki na jednym słupku to **dwie osobne ramki**.
4. Zapisuj tylko ujęcia, które przejrzałeś. Gdy niczego nie zaznaczyłeś i na klatce faktycznie nie ma żadnego znaku z przyjętego zakresu, zapisz ją jako tło.

| Klawisz w oknie obrazu | Co robi |
| --- | --- |
| **S** | Zapisuje wszystkie narysowane ramki i przechodzi do następnej klatki. Wymaga przynajmniej jednej ramki. |
| **T** | Zapisuje pustą etykietę tła i przechodzi dalej. Działa tylko przy pustej liście ramek. |
| **N** | Pomija klatkę bez zapisu. |
| **U** | Cofa ostatnią ramkę na bieżącej klatce. |
| **F** | Kończy przegląd i zaczyna trening z zapisanych danych. Bieżące ramki najpierw zatwierdź przez **S**. |
| **Q** lub **Esc** | Kończy oznaczanie i wraca do wyboru filmu bez treningu. Wcześniej zapisane etykiety zostają. |

Po przejrzeniu wszystkich klatek program też przechodzi do treningu, jeśli wybrany film ma zapisane etykiety. Przy kolejnym otwarciu tego samego filmu aplikacja pomija klatki z istniejącym TXT. Gdy trzeba poprawić błędną zapisaną etykietę, przenieś jej TXT do folderu kopii poza `dane\labels` i otwórz film ponownie, żeby oznaczyć tę klatkę od nowa.

### Co zapisać jako ramkę, a co jako tło

- Ramka ma obejmować tarczę znaku możliwie ciasno. Słupek, asfalt i malowanie na jezdni pozostają częścią tła.
- Na klatce ze znakiem i pasami wymalowanymi na asfalcie zaznacz tarczę. Pasy pozostają bez ramki.
- Klatkę z liniami, strzałkami, odbiciami lub oknami i bez pionowych znaków zapisz jako **T**. To przykład pokazujący, że podobny kształt może być tłem.
- Gdy na klatce jest znak, ale nie możesz go pewnie oznaczyć, możesz pominąć całą klatkę przez **N**. Na używanej klatce zaznacz wszystkie znaki, które mają należeć do tej klasy. Pominięta tarcza w użytym obrazie może zostać potraktowana jako tło.
- Zostaw do sprawdzenia inne nagranie. Dwie kolejne sekundy z jednego filmu zwykle są zbyt podobne, żeby jedna była w treningu, a druga w niezależnym teście.

### Co oznacza plik TXT

Dla przykładowego zdjęcia `dane/images/train/film_X/00000025.jpg` odpowiadający plik to `dane/labels/train/film_X/00000025.txt`.

```text
0 0.650000 0.300000 0.080000 0.100000
0 0.650000 0.430000 0.075000 0.110000
```

Każdy wiersz to jedna tarcza. Kolejne pola to **klasa, środek X, środek Y, szerokość i wysokość**. Ostatnie cztery wartości są względne wobec rozmiaru zdjęcia. Klasa `0` oznacza znak. **Pusty TXT** oznacza świadomie zapisane tło. **Brak TXT** oznacza klatkę pominiętą w treningu.

## 4. Jak powstają dwa modele

```text
Klatki z filmów + ręczne ramki ────────────→ model realne ┐
Czyste grafiki + sztuczne tła + ramki z kodu → model czyste ├→ ten sam test na prawdziwym filmie
                                                        ┘
```

| Etap | Model realne | Model czyste |
| --- | --- | --- |
| Obrazy w treningu | Oznaczone klatki z `SignDetection\dane` oraz starsze z `dataset_v2` dla pozostałych nagrań. | Pliki JPG 640×360. Program wkleja na losowane tła od jednego do trzech wzorców. Czasem umieszcza je blisko siebie. |
| Ramki | Z plików TXT zapisanych po ręcznym oznaczaniu. | Powstają automatycznie ze współrzędnych i rozmiarów wklejonych znaków. |
| Przykłady tła | Prawdziwe zdjęcia, dla których zapisano pusty TXT. | Sztuczne faktury bez wklejonych znaków. Ich liczba odpowiada liczbie obrazów tła w zestawie `realne`. |
| Ustawienia | `yolo26n.pt`, 12 epok, rozmiar wejścia 640, partia po 8 obrazów. | Te same wagi startowe i ustawienia oraz tyle samo obrazów treningowych. |

Jeśli film ponownie oznaczono w `SignDetection\dane`, nowsze oznaczenia zastępują wcześniejszy zestaw tego filmu z `dataset_v2`. Skrypt buduje wspólne listy **walidacji** (`val`) i **testu** (`test`) z osobnych nagrań. Identyfikatory filmów są porównywane bez uwzględniania wielkości liter. Starsze klatki train z filmów obecnych w nowych danych, walidacji lub teście są pomijane. Sprawdzanie po nazwach nie wykrywa kopii tego samego nagrania pod inną nazwą ani pokrywających się fragmentów — trzeba samemu dopilnować podziału.

- **Trening (`train`)** — dane, na których aktualizują się wagi.
- **Walidacja (`val`)** — prawdziwe klatki używane po epokach do wyboru najlepszego zapisu każdego z modeli. Plik `best.pt` jest wybierany na podstawie walidacji, również dla modelu `czyste`.
- **Test (`test`)** — odłożone klatki z innego filmu, na których po treningu liczy się porównanie.

**„Trenuj” zaczyna oba modele od wspólnych wag startowych.** Każde uruchomienie tworzy nowy folder w `eksperymenty`. Nawet bez nowych ramek program może odtworzyć trening z wcześniej zapisanych etykiet. `last.pt` to stan po ostatniej epoce. Do analizy używany jest `best.pt`.

## 5. Co dokładnie robi analiza filmu

1. Domyślnie program znajduje najnowszy katalog eksperymentu zawierający raport `porownanie.txt` i **oba** pliki `best.pt`, bez znacznika `niepromowany.txt`. Można wskazać inny przez `--experiment`; wtedy wymagane są jedynie wagi wybranych modeli.
2. Wczytuje wybrane wagi i przekazuje każdą odczytaną klatkę wybranemu detektorowi lub obu detektorom. Ustawia próg pewności wykrycia na **0,25**.
3. Rysuje ramki zwrócone przez YOLO. W trybie **oba** dokleja wyniki do siebie: **REALNE po lewej, CZYSTE po prawej**. Każdy model podejmuje decyzję niezależnie.
4. Zapisuje MP4 w `wyniki` z częstotliwością klatek z filmu wejściowego. Dla 25 FPS odtwarzanie ma 25 FPS, nawet jeśli samo przetwarzanie trwa dłużej. Zapis obejmuje obraz bez dźwięku.

Liczba widoczna przy ramce, np. `0.63`, to ocena pewności YOLO dla tej propozycji. Wysoka wartość wciąż może dotyczyć błędnego wykrycia. Analiza korzysta z gotowych wag. Zmiany w obrazach lub etykietach wpływają na wynik dopiero po nowym treningu. Analiza filmu, na którym uczono model, jest podglądem działania. Niezależne porównanie znajduje się w raporcie ze zbioru testowego.

## 6. Jak czytać raport

`porownanie.txt` podaje dwie miary jakości **wykrywania**:

- **mAP50** — uwzględnia trafienia, pominięte znaki i błędne ramki przy różnych progach pewności. Ramkę dopasowuje się do ręcznej etykiety od `IoU = 0,50`. IoU to wspólny obszar dwóch ramek podzielony przez ich łączny obszar. Ramka daleko od znaku albo jedna wielka ramka na kilka tarcz może mieć zbyt małe dopasowanie.
- **mAP50–95** — uśrednia tę ocenę dla progów IoU od 0,50 do 0,95 co 0,05. Wyższe progi wymagają ciaśniejszych ramek wokół tarcz.

W obu miarach większa wartość jest lepsza. Wynik `0,468` to wartość mAP. Jeżeli chcesz wiedzieć, **ile** znaków znaleziono, trzeba wybrać konkretny próg pewności (np. 0,25) i zliczyć dopasowania przewidzianych ramek do ręcznych. Przy parze znaków sprawdzasz, czy każda tarcza ma osobną poprawną ramkę.

### Stan sprawdzony 5 grudnia 2026

Historyczny eksperyment [`20261205_153208`](eksperymenty/20261205_153208/porownanie.txt): model `realne` dostał **174 klatki z 7 filmów** i 340 ramek. Model `czyste` dostał **174 sztuczne obrazy** i 322 ramki. W obu zbiorach 23 obrazy służyły jako tło. Wspólny zbiór walidacyjny miał 74 klatki z jednego filmu, a test — 14 klatek z innego filmu i 24 oznaczone znaki.

| Model | mAP50 na teście | mAP50–95 na teście |
| --- | ---: | ---: |
| Realne | 0,468 | 0,150 |
| Czyste | 0,003 | 0,001 |

Na tym teście `realne` wypadł wyraźnie lepiej. Wynik dotyczy niewielkiej próbki z jednego filmu. Wyższy ogólny wynik nadal dopuszcza pomyłki na pojedynczych ujęciach.

## 7. Dlaczego model zaznacza linie na jezdni

### Obserwacje z eksperymentu 20261205_153208

1. Generator wybierał wzorce **A, B, C i D**. Pliki poziomych znaków oznaczone `P-…` w nazwie, umieszczone poza podfolderami zakwalifikowanymi jako A–D, były pomijane. W nowszej wersji generator jawnie odrzuca oznakowanie `P-*` także wewnątrz podfolderów A–D. Filtr rozpoznaje pliki po kodzie, a nie po zawartości obrazu.
2. Ostatni trening się odbył. Porównanie plików wykazało, że wszystkie **174 sztuczne obrazy i ich etykiety** są identyczne z poprzednim przebiegiem. Lista treningowych klatek `realne` też była taka sama. Trening z tak przygotowanymi danymi dał identyczne wartości w raporcie.
3. Sprawdziłem tę parę na **55 klatkach walidacyjnych zapisanych jako tło**. Użyłem tych samych ustawień co w analizie: próg 0,25 i rozmiar wejścia 640.

| Model | Klatki tła z co najmniej jedną ramką | Łączna liczba ramek na tych klatkach |
| --- | ---: | ---: |
| Realne | 6 z 55 | 6 |
| Czyste | 41 z 55 | 75 |

To osobna próba diagnostyczna na walidacji. Pokazuje, jak często detektory rysowały ramki na zdjęciach oznaczonych jako tło. Zlicza wszystkie takie ramki, także na obiektach innych niż linie. Zbiór testowy z tabeli mAP nie miał pustych etykiet, dlatego warto mierzyć alarmy na tle osobno.

### Co z tego wynika

Pierwotny model `czyste` uczył się w otoczeniu z losowych faktur. Na prawdziwej jezdni widział dużo nowych kształtów i kontrastowych krawędzi. To prawdopodobne wyjaśnienie części fałszywych alarmów. Usunięcie plików o kodach pomijanych przez generator nie pokazuje mu, jak wyglądają prawdziwe pasy na asfalcie. Podniesienie progu może ograniczyć liczbę ramek kosztem pomijania prawdziwych znaków. Jak mocny jest ten efekt, trzeba sprawdzić na oznaczonych klatkach.

### Syntetyczne oznakowanie poziome (22 grudnia 2026)

W eksperymencie `20261222_181409` generator dodał do 116 z 174 syntetycznych obrazów fragment jezdni z liniami, pasami lub strzałką. Oznakowanie poziome stanowiło tło, nie było objęte etykietą YOLO. Grafiki znaków pionowych, ich losowanie, liczba obrazów i etykiety pozostały niezmienione. Nie używano zdjęć drogowych do treningu `czyste`. Wagi modelu `realne` skopiowano bez zmian.

| Model | mAP50 (test, 14 klatek) | mAP50-95 | Klatki tła z ramką (val, 55 klatek) | Liczba ramek na tle |
| --- | ---: | ---: | ---: | ---: |
| Czyste, poprzedni | 0,003 | 0,001 | 41 | 75 |
| Czyste, z oznakowaniem syntetycznym | 0,025 | 0,006 | 54 | 346 |

Pomimo wzrostu mAP nowy wariant generował więcej fałszywych detekcji na walidacji. Próba tła obejmuje wszystkie błędne ramki przy progu 0,25, a nie tylko oznakowanie poziome. Na decyzję użytkownika starsze wagi `czyste` zostały usunięte, a nowy wariant jest domyślny lokalnie. Historyczne raporty i wagi `realne` pozostają bez zmian. Aby powtórzyć wariant, użyj `--retrain-clean --road-markings`.

### Jak sprawdzić następną poprawkę

1. **Dla modelu realne** dodaj z innych filmów klatki z pasami, strzałkami, witrynami i odbiciami, na których detektor się myli. Puste sceny zapisz klawiszem **T**. Jeśli na obrazie są także tarcze, zaznacz je przez **S**, pozostawiając asfalt bez ramek.
2. **Dla modelu czyste** można w osobnym eksperymencie wprowadzić bardziej realistyczne przykłady, używając zweryfikowanych zdjęć ulicy **bez pionowych znaków** z grupy treningowej. Część zostawić jako tło, a na części wkleić grafiki. Taką wersję opisuje się jako „czyste grafiki na realnym tle” i porównuje z wariantem całkowicie syntetycznym.
3. **Zachowaj osobne nagranie do oceny**. Oznacz na nim tarcze, które model ma znaleźć, oraz puste sceny z malowaniem na jezdni. Przed zmianą i po niej użyj tej samej próbki i tego samego progu. Zapisz: liczbę wykrytych tarcz, liczbę klatek tła z fałszywą ramką oraz liczbę ujęć, gdzie obie sąsiednie tarcze dostały osobne ramki.

W obecnej wersji **logika rozmyta** nie uczestniczy w treningu ani w analizie. Możliwy późniejszy dodatek to ocena wiarygodności po wykryciu na podstawie pewności YOLO i zgodności ramek między klatkami. Pomaga sprawdzić, czy pojedynczy alarm się utrzymuje. Sama powtarzalność nie rozstrzyga problemu linii, bo ta sama linia może pojawiać się na wielu kolejnych klatkach.

## 8. Mapa funkcji w kodzie

### `znaki.py` — od menu do wyniku

| Funkcja | Wejście, działanie i wynik |
| --- | --- |
| `main()` / `menu(args)` | Parsuje argumenty CLI lub obsługuje ekran wyboru filmu i opcje `Trenuj` oraz `Analizuj`. Sprawdza nazwę filmu testowego przed dodaniem go do treningu. |
| `wybierz_film()` | Listuje obsługiwane pliki z dwóch katalogów. Zamienia numer lub wpisaną ścieżkę w obiekt `Path`. |
| `trenuj(stare_dane, wzorce)` | Tworzy folder eksperymentu, woła `przygotuj()` i uczy dwa modele jednym ustawieniem YOLO. Zwraca ścieżkę do eksperymentu. |
| `porownaj(folder)` | Wczytuje oba `best.pt`, ocenia je na tym samym zbiorze testowym i zapisuje `porownanie.txt`. |
| `ostatni_eksperyment()` | Szuka od najnowszego katalogu, wymaga raportu i dwóch plików `best.pt`. Zwraca katalog do analizy. |
| `analizuj(film, folder, nazwy, device)` | Wczytuje film i wagi jednego lub dwóch modeli, przewiduje ramki, składa klatkę wynikową i zapisuje MP4. Zwraca ścieżkę pliku. |

### `klatki.py` — zdjęcia i ręczne etykiety

| Funkcja | Wejście, działanie i wynik |
| --- | --- |
| `klatki(film, co=1)` | Czyta film. Mnoży FPS przez odstęp w sekundach, wyznacza krok i zwraca kolejne pary „numer klatki, obraz”. |
| `odczytaj(plik, tryb)` | Czyta bajty pliku i dekoduje obraz OpenCV. Może zachować przezroczystość PNG/WebP. |
| `zapisz(plik, obraz)` | Zamienia obraz na JPG i zapisuje go pod podaną ścieżką. |
| `etykieta(obraz, dane)` | Zamienia ścieżkę wewnątrz `images` na odpowiadającą ścieżkę TXT wewnątrz `labels`. |
| `probki(film, zbior)` | Sprawdza, czy film jest w drugim zbiorze. Zapisuje próbki dla wybranej roli i zwraca katalog zdjęć. |
| `oznacz(folder)` | Otwiera kolejno klatki bez TXT, rysuje podgląd, obsługuje klawisze i zapisuje etykiety. Zwraca, czy przejść do treningu. |
| `mysz(...)` wewnątrz `oznacz()` | Zapamiętuje początek przeciągania, aktualizuje podgląd i po zwolnieniu przycisku dopisuje gotowy prostokąt do bieżącej klatki. |

### `dane.py` — składanie zbiorów

| Funkcja | Wejście, działanie i wynik |
| --- | --- |
| `stare_klatki(zbior, stare_dane)` | Zwraca listę JPG z `dataset_v2`, dla których istnieją odpowiadające pliki TXT. |
| `nowe_klatki(zbior)` | Robi to samo dla podfolderów nagrań w `SignDetection/dane`. |
| `wczytaj_wzorce(wzorce)` | Filtruje nazwy i rozszerzenia w katalogu wzorców, dekoduje obrazy i zwraca listę grafik. |
| `sztuczne_klatki(folder, liczba, ile_tla, wzorce)` | Losuje tło, wkleja i skaluje znaki, wylicza etykiety i zapisuje pary JPG/TXT. Generator liczb losowych startuje z ziarnem 42, co pomaga odtworzyć wynik. |
| `konfiguracja(folder, nazwa, train, val, test)` | Zapisuje listy obrazów i plik YAML, z którego YOLO czyta ścieżki i nazwę klasy. Zwraca ścieżkę YAML. |
| `przygotuj(folder, stare_dane, wzorce)` | Łączy nowe i stare dane, sprawdza rozdzielenie filmów, tworzy zestaw sztuczny o tej samej liczebności i oddaje dwa pliki konfiguracji. |

## 9. Gdy coś nie działa

| Objaw | Co sprawdzić |
| --- | --- |
| Film nie pojawia się na liście | Wklej pełną ścieżkę. Lista automatyczna pokazuje MP4, MOV, AVI i MKV z dwóch katalogów. Sprawdź, czy film daje się otworzyć. |
| Okno oczekuje, ale klawisze nic nie robią | Kliknij obraz, żeby okno oznaczania miało fokus. Do zapisania narysowanych ramek naciśnij **S**, a do zapisania pustego tła **T**. |
| W konsoli nadal widzisz `Select a ROI` | Zamknij wcześniejszą sesję i uruchom `znaki.py` z katalogu repozytorium. Aktualne okno opisuje klawisze pod obrazem. |
| Pojawia się „Brak nowych klatek do oznaczenia” | Sprawdź odpowiadający folder w `dane\labels\train`. Przy wznowieniu zapisane TXT są pomijane. |
| Program odrzuca film przy treningu | To może być przypisany już film z walidacji albo testu. Wybierz inne nagranie. |
| „Brak kompletnego eksperymentu” | Do automatycznego wyboru w `eksperymenty` potrzebny jest przynajmniej jeden folder z raportem i oboma plikami `best.pt`. Przerwany trening może nie utworzyć kompletu. |
| Nie można zapisać MP4 | Sprawdź uprawnienia do `wyniki/`, wolne miejsce i dostępność kodeka `mp4v` w OpenCV. |
| Po usunięciu grafik analiza wygląda tak samo | Odczytaj najnowszy raport, daty `best.pt` i sprawdź pliki w `sztuczne`. Tryb analizy używa zapisanych wag. |
| Zaznacza jezdnię lub gubi drugi znak | Zapisz nazwę filmu, czas i nazwę modelu. Poprawę sprawdzaj na tych samych ręcznie oznaczonych przykładach i na osobnych klatkach tła. |
