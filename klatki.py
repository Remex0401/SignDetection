from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
DANE = ROOT / "dane"


def klatki(film, co=1):
    kamera = cv2.VideoCapture(str(film))
    try:
        if not kamera.isOpened():
            raise ValueError(f"Nie można otworzyć filmu: {film}")
        fps = kamera.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise ValueError("Nie udało się odczytać liczby klatek na sekundę.")
        krok = max(1, round(fps * co))
        numer = 0
        while kamera.grab():
            if numer % krok == 0:
                ok, obraz = kamera.retrieve()
                if ok:
                    yield numer, obraz
            numer += 1
    finally:
        kamera.release()


def odczytaj(plik, tryb=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.frombuffer(plik.read_bytes(), np.uint8), tryb)


def zapisz(plik, obraz):
    ok, jpg = cv2.imencode(".jpg", obraz)
    if not ok:
        raise ValueError(f"Nie można zapisać obrazu: {plik}")
    plik.write_bytes(jpg.tobytes())


def etykieta(obraz, dane=DANE):
    względna = obraz.relative_to(dane / "images")
    return (dane / "labels" / względna).with_suffix(".txt")


def probki(film, zbior):
    inny = "val" if zbior == "train" else "train"
    if any(p.is_dir() and p.name.casefold() == film.stem.casefold()
           for p in (DANE / "images" / inny).glob("*")):
        raise ValueError(f"Ten film jest już przypisany do {inny}.")
    folder = DANE / "images" / zbior / film.stem
    folder.mkdir(parents=True, exist_ok=True)
    for numer, obraz in klatki(film):
        plik = folder / f"{numer:08d}.jpg"
        if not plik.exists():
            zapisz(plik, obraz)
    print(f"Klatki do oznaczenia: {folder}")
    return folder


def oznacz(folder):
    """Zwróć True po przejrzeniu zdjęć lub wybraniu treningu."""
    obrazy = [p for p in sorted(folder.glob("*.jpg")) if not etykieta(p).exists()]
    if not obrazy:
        print("Brak nowych klatek do oznaczenia.")
        return True

    ramki = []
    start = koniec = None
    w, h = 1, 1

    def mysz(event, x, y, flags, param):
        nonlocal start, koniec
        punkt = (max(0, min(w - 1, x)), max(0, min(h - 1, y)))
        if event == cv2.EVENT_LBUTTONDOWN and y < h:
            start = koniec = punkt
        elif start is not None and event == cv2.EVENT_MOUSEMOVE:
            koniec = punkt
        elif start is not None and event == cv2.EVENT_LBUTTONUP:
            x1, x2 = sorted((start[0], punkt[0]))
            y1, y2 = sorted((start[1], punkt[1]))
            if x2 - x1 >= 3 and y2 - y1 >= 3:
                ramki.append((x1, y1, x2, y2))
            start = koniec = None

    okno = "Oznaczanie znakow"
    cv2.namedWindow(okno, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(okno, mysz)
    try:
        for numer, plik in enumerate(obrazy, 1):
            obraz = odczytaj(plik)
            if obraz is None:
                raise ValueError(f"Nie można odczytać obrazu: {plik}")
            h, w = obraz.shape[:2]
            skala = min(1, 1200 / w, 680 / h)
            w, h = max(1, round(w * skala)), max(1, round(h * skala))
            obraz = cv2.resize(obraz, (w, h))
            ramki.clear()
            start = koniec = None
            while True:
                ekran = cv2.copyMakeBorder(obraz, 0, 46, 0, 0, cv2.BORDER_CONSTANT)
                for x1, y1, x2, y2 in ramki:
                    cv2.rectangle(ekran, (x1, y1), (x2, y2), (0, 255, 0), 2)
                if start is not None:
                    cv2.rectangle(ekran, start, koniec, (0, 180, 255), 2)
                linie = (f"Klatka {numer}/{len(obrazy)}  Ramki: {len(ramki)}  |  S zapisz, T tlo, N pomin",
                         "U cofnij ramke, F trenuj z zapisanych, Q wyjdz")
                for y, linia in zip((h + 17, h + 36), linie):
                    cv2.putText(ekran, linia, (8, y), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                cv2.imshow(okno, ekran)
                klawisz = chr(cv2.waitKey(40) & 255).lower()
                try:
                    otwarte = cv2.getWindowProperty(okno, cv2.WND_PROP_VISIBLE) >= 1
                except cv2.error:
                    otwarte = False
                if not otwarte or klawisz in ("q", "\x1b"):
                    return False
                if klawisz == "f":
                    return True
                if klawisz == "n":
                    break
                if klawisz == "u" and ramki:
                    ramki.pop()
                if (klawisz == "s" and ramki) or (klawisz == "t" and not ramki):
                    txt = etykieta(plik)
                    txt.parent.mkdir(parents=True, exist_ok=True)
                    wiersze = [f"0 {(x1+x2)/(2*w):.6f} {(y1+y2)/(2*h):.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n"
                               for x1, y1, x2, y2 in ramki]
                    txt.write_text("".join(wiersze), encoding="utf-8")
                    break
    finally:
        cv2.destroyAllWindows()
    return True
