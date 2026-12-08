# Znaki v2 — dokumentacja projektu

Program wykrywa **położenie pionowych znaków drogowych na filmie**. Każda tarcza powinna dostać własną ramkę. Detektor ma jedną klasę `znak` (numer `0`), więc ramka oznacza „tu może być znak”. Program porównuje dwa detektory YOLO: `realne`, uczony na oznaczonych klatkach z filmów, i `czyste`, uczony na grafikach wklejonych na sztuczne tła.

## 1. Szybki start

W **CMD** wykonaj:

```cmd
cd /d "E:\Magisterka\Znaki_v2"
"C:\Python313\python.exe" znaki.py
```

W razie komunikatu o brakującej bibliotece użyj tego samego Pythona do instalacji: `"C:\Python313\python.exe" -m pip install ultralytics opencv-python numpy`.

1. Wybierz numer filmu albo wklej jego pełną ścieżkę. Lista pokazuje filmy z `E:\Magisterka\filmy` i `E:\Magisterka\filmy_nowe`.
2. Wybierz **1. Trenuj**, jeśli chcesz dodać oznaczenia i ponownie nauczyć oba detektory. Wybierz **2. Analizuj**, jeśli chcesz użyć zapisanych wag i dostać MP4 z ramkami.
3. W analizie naciśnij **1** dla `realne`, **2** dla `czyste` lub **Enter** dla obu. Po zapisie konsola poda ścieżkę do filmu w `wyniki`.

**Najkrótsza ścieżka do podglądu:** wybierz film → **2. Analizuj** → **1. realne**. Główny tryb porównawczy to **2. Analizuj → Enter**, który pokazuje oba modele obok siebie.

## 2. Gdzie co jest

Główny katalog to `E:\Magisterka\Znaki_v2`:

```text
Znaki_v2/
├── znaki.py                 menu, trening, porównanie i zapis MP4
├── klatki.py                wyciąganie zdjęć i ręczne rysowanie ramek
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

| Ścieżka poza projektem | Jak program z niej korzysta |
| --- | --- |
| `E:\Magisterka\filmy`, `E:\Magisterka\filmy_nowe` | Z tych folderów wypełnia listę w menu. Można także podać ścieżkę do filmu w innym miejscu. |
| `E:\Magisterka\dataset_v2` | Czyta wcześniejsze ręczne etykiety i zdjęcia z treningu oraz odłożony test. |
| `E:\Magisterka\trim\wzorce` | Czyta grafiki do modelu `czyste`. Przyjmuje JPG, JPEG, PNG i WebP. Wybiera kody zaczynające się od `A-`, `B-`, `C-` lub `D-` w nazwie pliku albo podfolderu. Źródła grafik są w `ZRODLO.txt` w katalogu wzorców. |

Folder `trening` pochodzi ze starszego przebiegu. Obecne menu wybiera modele z `eksperymenty`. Starszy folder eksperymentu może zawierać raport i dane po usunięciu jego wag. Listy `train_realne.txt`, `val.txt` i `test.txt` wskazują istniejące pliki na E:, więc przenosząc projekt, trzeba uwzględnić także te dane i ścieżki.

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
| Obrazy w treningu | Oznaczone klatki z `Znaki_v2\dane` oraz starsze z `dataset_v2` dla pozostałych nagrań. | Pliki JPG 640×360. Program wkleja na losowane tła od jednego do trzech wzorców. Czasem umieszcza je blisko siebie. |
| Ramki | Z plików TXT zapisanych po ręcznym oznaczaniu. | Powstają automatycznie ze współrzędnych i rozmiarów wklejonych znaków. |
| Przykłady tła | Prawdziwe zdjęcia, dla których zapisano pusty TXT. | Sztuczne faktury bez wklejonych znaków. Ich liczba odpowiada liczbie obrazów tła w zestawie `realne`. |
| Ustawienia | `yolo26n.pt`, 12 epok, rozmiar wejścia 640, partia po 8 obrazów. | Te same wagi startowe i ustawienia oraz tyle samo obrazów treningowych. |

Jeśli film ponownie oznaczono w `Znaki_v2\dane`, nowsze oznaczenia zastępują wcześniejszy zestaw tego filmu z `dataset_v2`. Skrypt buduje wspólne listy **walidacji** (`val`) i **testu** (`test`) z osobnych nagrań. Sprawdza rozdzielenie filmów po nazwach, więc przy zmianie nazwy kopii tego samego materiału trzeba samemu dopilnować podziału.

- **Trening (`train`)** — dane, na których aktualizują się wagi.
- **Walidacja (`val`)** — prawdziwe klatki używane po epokach do wyboru najlepszego zapisu każdego z modeli. Plik `best.pt` jest wybierany na podstawie walidacji, również dla modelu `czyste`.
- **Test (`test`)** — odłożone klatki z innego filmu, na których po treningu liczy się porównanie.

**„Trenuj” zaczyna oba modele od wspólnych wag startowych.** Każde uruchomienie tworzy nowy folder w `eksperymenty`. Nawet bez nowych ramek program może odtworzyć trening z wcześniej zapisanych etykiet. `last.pt` to stan po ostatniej epoce. Do analizy używany jest `best.pt`.

## 5. Co dokładnie robi analiza filmu

1. Program znajduje najnowszy katalog eksperymentu zawierający raport `porownanie.txt` i **oba** pliki `best.pt`.
2. Wczytuje wybrane wagi i przekazuje każdą odczytaną klatkę wybranemu detektorowi lub obu detektorom. Ustawia próg pewności wykrycia na **0,25**.
3. Rysuje ramki zwrócone przez YOLO. W trybie **oba** dokleja wyniki do siebie: **REALNE po lewej, CZYSTE po prawej**. Każdy model podejmuje decyzję niezależnie.
4. Zapisuje MP4 w `wyniki` z częstotliwością klatek z filmu wejściowego. Dla 25 FPS odtwarzanie ma 25 FPS, nawet jeśli samo przetwarzanie trwa dłużej. Zapis obejmuje obraz bez dźwięku.

Liczba widoczna przy ramce, np. `0.63`, to ocena YOLO dla tej propozycji. Wysoka wartość wciąż może dotyczyć błędnego wykrycia. Analiza korzysta z gotowych wag. Zmiany w obrazach lub etykietach wpływają na wynik dopiero po nowym treningu. Analiza filmu, na którym uczono model, jest podglądem działania. Niezależne porównanie znajduje się w raporcie ze zbioru testowego.

## 6. Jak czytać raport

`porownanie.txt` podaje dwie miary jakości **wykrywania**:

- **mAP50** — uwzględnia trafienia, pominięte znaki i błędne ramki przy różnych progach pewności. Ramkę dopasowuje się do ręcznej etykiety od `IoU = 0,50`. IoU to wspólny obszar dwóch ramek podzielony przez ich łączny obszar. Ramka daleko od znaku albo jedna wielka ramka na kilka tarcz może mieć zbyt małe dopasowanie.
- **mAP50–95** — uśrednia tę ocenę dla progów IoU od 0,50 do 0,95 co 0,05. Wyższe progi wymagają ciaśniejszych ramek wokół tarcz.

W obu miarach większa wartość jest lepsza. Wynik `0,468` to wartość mAP. Jeżeli chcesz wiedzieć, **ile** znaków znaleziono, trzeba wybrać konkretny próg pewności (np. 0,25) i zliczyć dopasowania przewidzianych ramek do ręcznych. Przy parze znaków sprawdzasz, czy każda tarcza ma osobną poprawną ramkę.

### Stan sprawdzony 5 grudnia 2026

Najnowszy ukończony eksperyment to [`20261205_153208`](eksperymenty/20261205_153208/porownanie.txt). Model `realne` dostał **174 klatki z 7 filmów** i 340 ramek. Model `czyste` dostał **174 sztuczne obrazy** i 322 ramki. W obu zbiorach 23 obrazy służyły jako tło. Wspólny zbiór walidacyjny miał 74 klatki z jednego filmu, a test — 14 klatek z innego filmu i 24 oznaczone znaki.

| Model | mAP50 na teście | mAP50–95 na teście |
| --- | ---: | ---: |
| Realne | 0,468 | 0,150 |
| Czyste | 0,003 | 0,001 |

Na tym teście `realne` wypadł wyraźnie lepiej. Wynik dotyczy niewielkiej próbki z jednego filmu. Wyższy ogólny wynik nadal dopuszcza pomyłki na pojedynczych ujęciach.

## 7. Dlaczego model zaznacza linie na jezdni

### Co sprawdziłem

1. Generator wybiera wzorce **A, B, C i D**. Pliki poziomych znaków oznaczone `P-…` w nazwie, umieszczone poza podfolderami zakwalifikowanymi jako A–D, są pomijane. Warto trzymać się tego nazewnictwa, bo generator rozpoznaje pliki po kodzie, a nie po zawartości obrazu.
2. Ostatni trening się odbył. Porównanie plików wykazało, że wszystkie **174 sztuczne obrazy i ich etykiety** są identyczne z poprzednim przebiegiem. Lista treningowych klatek `realne` też była taka sama. Trening z tak przygotowanymi danymi dał identyczne wartości w raporcie.
3. Sprawdziłem najnowszą parę na **55 klatkach walidacyjnych zapisanych jako tło**. Użyłem tych samych ustawień co w analizie: próg 0,25 i rozmiar wejścia 640.

| Model | Klatki tła z co najmniej jedną ramką | Łączna liczba ramek na tych klatkach |
| --- | ---: | ---: |
| Realne | 6 z 55 | 6 |
| Czyste | 41 z 55 | 75 |

To osobna próba diagnostyczna na walidacji. Pokazuje, jak często detektory rysowały ramki na zdjęciach oznaczonych jako tło. Zlicza wszystkie takie ramki, także na obiektach innych niż linie. Zbiór testowy z tabeli mAP nie miał pustych etykiet, dlatego warto mierzyć alarmy na tle osobno.

### Co z tego wynika

Model `czyste` uczy się w otoczeniu z losowych faktur. Na prawdziwej jezdni widzi dużo nowych kształtów i kontrastowych krawędzi. To prawdopodobne wyjaśnienie części fałszywych alarmów. Usunięcie plików o kodach pomijanych przez generator nie pokazuje mu, jak wyglądają prawdziwe pasy na asfalcie. Podniesienie progu może ograniczyć liczbę ramek kosztem pomijania prawdziwych znaków. Jak mocny jest ten efekt, trzeba sprawdzić na oznaczonych klatkach.

### Jak sprawdzić następną poprawkę

1. **Dla modelu realne** dodaj z innych filmów klatki z pasami, strzałkami, witrynami i odbiciami, na których detektor się myli. Puste sceny zapisz klawiszem **T**. Jeśli na obrazie są także tarcze, zaznacz je przez **S**, pozostawiając asfalt bez ramek.
2. **Dla modelu czyste** potrzebna jest zmiana w `sztuczne_klatki()`. Obecnie klawisz **T** zmienia tylko liczbę generowanych sztucznych teł. Żeby wprowadzić realistyczne przykłady, można użyć zweryfikowanych zdjęć ulicy **bez pionowych znaków** z grupy treningowej. Część zostawić jako tło, a na części wkleić grafiki. Taką wersję opisuje się jako „czyste grafiki na realnym tle” i porównuje z obecnym wariantem.
3. **Zachowaj osobne nagranie do oceny**. Oznacz na nim tarcze, które model ma znaleźć, oraz puste sceny z malowaniem na jezdni. Przed zmianą i po niej użyj tej samej próbki i tego samego progu. Zapisz: liczbę wykrytych tarcz, liczbę klatek tła z fałszywą ramką oraz liczbę ujęć, gdzie obie sąsiednie tarcze dostały osobne ramki.

W obecnej wersji **logika rozmyta** nie uczestniczy w treningu ani w analizie. Możliwy późniejszy dodatek to ocena wiarygodności po wykryciu na podstawie pewności YOLO i zgodności ramek między klatkami. Pomaga sprawdzić, czy pojedynczy alarm się utrzymuje. Sama powtarzalność nie rozstrzyga problemu linii, bo ta sama linia może pojawiać się na wielu kolejnych klatkach.

## 8. Mapa funkcji w kodzie

### `znaki.py` — od menu do wyniku

| Funkcja | Wejście, działanie i wynik |
| --- | --- |
| `main()` | Obsługuje ekran wyboru filmu i opcje `Trenuj` oraz `Analizuj`. Sprawdza nazwę filmu testowego przed dodaniem go do treningu. |
| `wybierz_film()` | Listuje obsługiwane pliki z dwóch katalogów. Zamienia numer lub wpisaną ścieżkę w obiekt `Path`. |
| `trenuj()` | Tworzy folder eksperymentu, woła `przygotuj()` i uczy dwa modele jednym ustawieniem YOLO. Zwraca ścieżkę do eksperymentu. |
| `porownaj(folder)` | Wczytuje oba `best.pt`, ocenia je na tym samym zbiorze testowym i zapisuje `porownanie.txt`. |
| `ostatni_eksperyment()` | Szuka od najnowszego katalogu, wymaga raportu i dwóch plików `best.pt`. Zwraca katalog do analizy. |
| `analizuj(film, folder, nazwy)` | Wczytuje film i wagi jednego lub dwóch modeli, przewiduje ramki, składa klatkę wynikową i zapisuje MP4. Zwraca ścieżkę pliku. |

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
| `stare_klatki(zbior)` | Zwraca listę JPG z `dataset_v2`, dla których istnieją odpowiadające pliki TXT. |
| `nowe_klatki(zbior)` | Robi to samo dla podfolderów nagrań w `Znaki_v2/dane`. |
| `wczytaj_wzorce()` | Filtruje nazwy i rozszerzenia w katalogu wzorców, dekoduje obrazy i zwraca listę grafik. |
| `sztuczne_klatki(folder, liczba, ile_tla)` | Losuje tło, wkleja i skaluje znaki, wylicza etykiety i zapisuje pary JPG/TXT. Generator liczb losowych startuje z ziarnem 42, co pomaga odtworzyć wynik. |
| `konfiguracja(folder, nazwa, train, val, test)` | Zapisuje listy obrazów i plik YAML, z którego YOLO czyta ścieżki i nazwę klasy. Zwraca ścieżkę YAML. |
| `przygotuj(folder)` | Łączy nowe i stare dane, sprawdza rozdzielenie filmów, tworzy zestaw sztuczny o tej samej liczebności i oddaje dwa pliki konfiguracji. |

## 9. Gdy coś nie działa

| Objaw | Co sprawdzić |
| --- | --- |
| Film nie pojawia się na liście | Wklej pełną ścieżkę. Lista automatyczna pokazuje MP4, MOV, AVI i MKV z dwóch katalogów. Sprawdź, czy film daje się otworzyć. |
| Okno oczekuje, ale klawisze nic nie robią | Kliknij obraz, żeby okno oznaczania miało fokus. Do zapisania narysowanych ramek naciśnij **S**, a do zapisania pustego tła **T**. |
| W konsoli nadal widzisz `Select a ROI` | Zamknij wcześniejszą sesję i uruchom `znaki.py` z folderu `E:\Magisterka\Znaki_v2`. Aktualne okno opisuje klawisze pod obrazem. |
| Pojawia się „Brak nowych klatek do oznaczenia” | Sprawdź odpowiadający folder w `dane\labels\train`. Przy wznowieniu zapisane TXT są pomijane. |
| Program odrzuca film przy treningu | To może być przypisany już film z walidacji albo testu. Wybierz inne nagranie. |
| „Najpierw ukończ trening obu modeli” | W `eksperymenty` potrzebny jest przynajmniej jeden folder z raportem i oboma plikami `best.pt`. Przerwany trening może nie utworzyć kompletu. |
| Po usunięciu grafik analiza wygląda tak samo | Odczytaj najnowszy raport, daty `best.pt` i sprawdź pliki w `sztuczne`. Tryb analizy używa zapisanych wag. |
| Zaznacza jezdnię lub gubi drugi znak | Zapisz nazwę filmu, czas i nazwę modelu. Poprawę sprawdzaj na tych samych ręcznie oznaczonych przykładach i na osobnych klatkach tła. |
